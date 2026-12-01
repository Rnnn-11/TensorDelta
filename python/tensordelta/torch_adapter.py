"""torch.nn.Module and optimizer glue for TensorDelta Store."""

import json
import numpy as np

from ._native import TensorDeltaError


def _populate_state_dict(store, state_dict, checkpoint):
    cid = store._resolve_checkpoint_id(checkpoint)
    tensors = store.load_tensors(cid)
    metas = {m["name"]: m for m in store.restore_info(cid)}

    import torch

    out = {}
    for name, arr in tensors.items():
        meta = metas[name]
        if not arr.dtype.isnative:
            arr = arr.astype(arr.dtype.newbyteorder("="))
        t = torch.from_numpy(arr)
        if meta["dtype"] == "bfloat16":
            t = t.view(torch.bfloat16).reshape(meta["shape"])
        elif tuple(t.shape) != tuple(meta["shape"]):
            t = t.reshape(meta["shape"])
        out[name] = t
    return out


class PinnedHostPool:
    """Reusable pinned host buffer pool for fast non-blocking GPU -> CPU staging."""

    def __init__(self):
        self._bufs = {}

    def stage_to_host(self, named_tensors, copy_stream=None):
        """Copy CUDA tensors into reusable pinned CPU buffers; return dict[name, cpu_tensor]."""
        import torch

        cuda_items = []
        host_tensors = {}
        for name, tensor in named_tensors:
            t = tensor.detach()
            if t.device.type == "cuda":
                cuda_items.append((name, t))
            else:
                host_tensors[name] = t.contiguous()

        if cuda_items:
            use_stream = copy_stream is not None
            if use_stream:
                evt = torch.cuda.Event()
                evt.record(torch.cuda.current_stream())
                copy_stream.wait_event(evt)
                ctx = torch.cuda.stream(copy_stream)
            else:
                ctx = None

            def _do_copies():
                for name, t in cuda_items:
                    key = (name, tuple(t.shape), t.dtype)
                    buf = self._bufs.get(key)
                    if buf is None:
                        buf = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
                        self._bufs[key] = buf
                    buf.copy_(t.contiguous(), non_blocking=True)
                    host_tensors[name] = buf

            if ctx is not None:
                with ctx:
                    _do_copies()
                copy_stream.synchronize()
            else:
                _do_copies()
                torch.cuda.synchronize()
        return host_tensors


def _host_tensor_to_np(t):
    import torch

    if t.dtype == torch.bfloat16:
        arr = t.contiguous().view(torch.uint16).numpy()
        return arr, "bfloat16", tuple(t.shape)
    arr = t.contiguous().numpy()
    return arr, str(arr.dtype), tuple(arr.shape)


def save_training_state(
    store,
    model,
    optimizer,
    name,
    *,
    async_mode=False,
    pinned_pool=None,
    copy_stream=None,
    timeout_ms=0,
):
    """Save model.state_dict() + optimizer.state_dict() atomically in one checkpoint.

    When async_mode=True, returns (job_seq, stage_ms); otherwise returns checkpoint_id.
    """
    import torch

    named_tensors = []
    for k, v in model.state_dict().items():
        if torch.is_tensor(v):
            named_tensors.append((f"model::{k}", v))

    opt_meta = None
    if optimizer is not None:
        osd = optimizer.state_dict()
        state_desc = {}
        for pid, pstate in osd["state"].items():
            p_entries = {}
            for skey, sval in pstate.items():
                if torch.is_tensor(sval):
                    tname = f"opt::{pid}::{skey}"
                    named_tensors.append((tname, sval))
                    p_entries[skey] = {"is_tensor": True, "device": str(sval.device)}
                else:
                    p_entries[skey] = {"is_tensor": False, "value": sval}
            state_desc[str(pid)] = p_entries
        opt_meta = {
            "param_groups": osd["param_groups"],
            "state_desc": state_desc,
        }

    if pinned_pool is not None:
        host_map = pinned_pool.stage_to_host(named_tensors, copy_stream=copy_stream)
    else:
        host_map = {k: (v.detach().cpu() if v.device.type != "cpu" else v.detach()) for k, v in named_tensors}

    arrays, dtypes, shapes = {}, {}, {}
    for k, _ in named_tensors:
        arr, dt, sh = _host_tensor_to_np(host_map[k])
        arrays[k] = arr
        dtypes[k] = dt
        shapes[k] = sh

    if opt_meta is not None:
        blob = np.frombuffer(json.dumps(opt_meta).encode("utf-8"), dtype=np.uint8).copy()
        arrays["__meta__::optimizer_json"] = blob
        dtypes["__meta__::optimizer_json"] = "uint8"
        shapes["__meta__::optimizer_json"] = tuple(blob.shape)

    if async_mode:
        return store.save_tensors_async(
            arrays, name, dtypes=dtypes, shapes=shapes, timeout_ms=timeout_ms
        )
    return store.save_tensors(arrays, name, dtypes=dtypes, shapes=shapes)


def load_training_state(store, model, optimizer, checkpoint):
    """Restore model + optimizer state_dict in-place from a training-state checkpoint."""
    import torch

    restored = _populate_state_dict(store, None, checkpoint)

    target = model.state_dict()
    new_model_state = {}
    for key, val in target.items():
        mkey = f"model::{key}"
        if torch.is_tensor(val):
            if mkey not in restored:
                raise TensorDeltaError(f"checkpoint misses model tensor '{key}'")
            t = restored[mkey].to(dtype=val.dtype, device=val.device)
            if t.shape != val.shape:
                if t.numel() == val.numel():
                    t = t.reshape(val.shape)
                else:
                    raise TensorDeltaError(
                        f"shape mismatch for '{key}': {tuple(t.shape)} vs {tuple(val.shape)}"
                    )
            new_model_state[key] = t
        else:
            new_model_state[key] = val
    model.load_state_dict(new_model_state)

    if optimizer is not None and "__meta__::optimizer_json" in restored:
        raw_bytes = bytes(restored["__meta__::optimizer_json"].numpy().tolist())
        opt_meta = json.loads(raw_bytes.decode("utf-8"))
        param_groups = []
        for g in opt_meta["param_groups"]:
            g2 = dict(g)
            if "betas" in g2 and isinstance(g2["betas"], list):
                g2["betas"] = tuple(g2["betas"])
            param_groups.append(g2)
        state = {}
        for pid_str, p_entries in opt_meta["state_desc"].items():
            pid = int(pid_str)
            pstate = {}
            for skey, info in p_entries.items():
                if info["is_tensor"]:
                    tkey = f"opt::{pid}::{skey}"
                    if tkey not in restored:
                        raise TensorDeltaError(f"checkpoint misses optimizer tensor '{tkey}'")
                    t = restored[tkey]
                    if info.get("device", "").startswith("cuda") and torch.cuda.is_available():
                        t = t.to(info["device"])
                    pstate[skey] = t
                else:
                    pstate[skey] = info["value"]
            state[pid] = pstate
        optimizer.load_state_dict({"state": state, "param_groups": param_groups})
    return new_model_state


def save_model(store, model, name):
    """Save model.state_dict() as a checkpoint. Returns checkpoint id."""
    return store.save_checkpoint(model, name)


def load_into_model(store, model, checkpoint):
    """Restore a checkpoint into the model in-place. Returns the state dict.

    Accepts an integer checkpoint id or a name (latest checkpoint saved under
    that name). Non-tensor entries in the original state_dict are preserved.
    """
    import torch

    target = model.state_dict()
    restored = _populate_state_dict(store, target, checkpoint)

    new_state = {}
    for key, val in target.items():
        if torch.is_tensor(val):
            if key not in restored:
                raise TensorDeltaError(f"checkpoint misses tensor '{key}'")
            t = restored[key].to(dtype=val.dtype, device=val.device)
            if t.shape != val.shape:
                # 0-dim tensors are stored as (1,) by the SDK; accept any
                # numel-consistent shape difference and reshape back.
                if t.numel() == val.numel():
                    t = t.reshape(val.shape)
                else:
                    raise TensorDeltaError(
                        f"shape mismatch for '{key}': checkpoint "
                        f"{tuple(t.shape)} vs model {tuple(val.shape)}"
                    )
            new_state[key] = t
        else:
            new_state[key] = val
    model.load_state_dict(new_state)
    return new_state
