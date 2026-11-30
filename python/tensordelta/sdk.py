"""TensorDelta SDK: tensor-aware incremental checkpoint store.

save_checkpoint / load_checkpoint accept:
  - a torch.nn.Module (uses state_dict, via torch_adapter),
  - a dict of torch tensors,
  - a dict of numpy arrays.
"""

import atexit
from pathlib import Path

import numpy as np

from ._native import (
    TensorDeltaError,
    build_meta,
    check_call,
    dtype_str_from_np,
    load_library,
    np_dtype_from_str,
    parse_meta,
)

_open_engines = []

__version__ = "0.3.0"


class Store:
    def __init__(self, root, block_size=1 << 20, enable_delta=True,
                 zstd_level=3, max_chain_depth=10):
        lib = load_library()
        self.lib = lib
        self.root = str(Path(root))
        Path(self.root).mkdir(parents=True, exist_ok=True)
        self._handle = lib.td_engine_open(
            self.root.encode(), int(block_size), 1 if enable_delta else 0,
            int(zstd_level), int(max_chain_depth),
        )
        if not self._handle:
            msg = lib.td_last_error()
            raise TensorDeltaError(
                f"open store '{root}' failed: "
                f"{msg.decode() if msg else 'unknown'}"
            )
        _open_engines.append(self._handle)
        atexit.register(self._cleanup)

    def _cleanup(self):
        if self._handle:
            self.lib.td_engine_close(self._handle)
            self._handle = None

    def close(self):
        self._cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---------- save ----------
    def save_checkpoint(self, obj, name):
        """obj: nn.Module | dict[str, torch.Tensor] | dict[str, np.ndarray]."""
        tensors = _to_tensor_dicts(obj)
        return self.save_tensors(
            {t["name"]: t["array"] for t in tensors}, name,
            dtypes={t["name"]: t["dtype"] for t in tensors},
            shapes={t["name"]: t["shape"] for t in tensors},
        )

    def save_tensors(self, arrays, name, dtypes=None, shapes=None):
        """arrays: dict[str, np.ndarray]; dtypes/shapes default from arrays.

        Arrays must be C-contiguous; payloads are deep-copied inside the
        engine, so callers may reuse/modify them immediately after return.
        """
        lib = self.lib
        names = list(arrays.keys())
        metas = []
        datas = (ctypes_void_p * len(names))()
        nbytes_arr = (ctypes_uint64 * len(names))()
        for i, n in enumerate(names):
            arr = np.ascontiguousarray(arrays[n])
            if arr.ndim == 0:
                arr = arr.reshape(1)
            dtype = (dtypes or {}).get(n) or dtype_str_from_np(arr.dtype)
            shape = (shapes or {}).get(n) or tuple(arr.shape)
            metas.append({"name": n, "dtype": dtype, "shape": tuple(shape),
                          "nbytes": arr.nbytes})
            ptr = arr.ctypes.data_as(ctypes_void_p)
            datas[i] = ptr
            nbytes_arr[i] = arr.nbytes
        rc = lib.td_save(
            self._handle, name.encode(),
            build_meta(metas),
            datas if names else None,
            nbytes_arr if names else None,
        )
        check_call(lib, rc if rc < 0 else 0, "td_save")
        return int(rc)

    # ---------- restore ----------
    def list_checkpoints(self):
        s = self.lib.td_list_checkpoints(self._handle)
        out = []
        for line in (s or b"").decode().split("\n"):
            if not line:
                continue
            cid, name, created, ntensors = line.split("\t")
            out.append({"id": int(cid), "name": name, "created": int(created),
                        "n_tensors": int(ntensors)})
        return out

    def restore_info(self, checkpoint):
        """checkpoint: int id or str name. Returns list of tensor metas."""
        lib = self.lib
        if isinstance(checkpoint, int):
            s = lib.td_restore_info(self._handle, int(checkpoint))
            check_call(lib, -1 if not s else 0, "td_restore_info")
        else:
            s = lib.td_restore_info_by_name(self._handle, str(checkpoint).encode())
            check_call(lib, -1 if not s else 0, "td_restore_info_by_name")
        return parse_meta(s)

    def load_tensors(self, checkpoint):
        """checkpoint: id or name. Returns dict[name, np.ndarray]."""
        metas = self.restore_info(checkpoint)
        lib = self.lib
        bufs = (ctypes_void_p * len(metas))()
        nbytes = (ctypes_uint64 * len(metas))()
        arrays = []
        meta_lines = []
        for i, m in enumerate(metas):
            dt = np_dtype_from_str(m["dtype"])
            arr = np.empty(m["shape"], dtype=dt) if m["shape"] else np.empty(1, dtype=dt)
            arrays.append(arr)
            bufs[i] = arr.ctypes.data_as(ctypes_void_p)
            nbytes[i] = arr.nbytes
            meta_lines.append(m)
        meta_blob = build_meta(meta_lines)
        if isinstance(checkpoint, int):
            rc = lib.td_restore(self._handle, int(checkpoint), meta_blob,
                                bufs if metas else None, nbytes if metas else None)
        else:
            rc = lib.td_restore_by_name(self._handle, str(checkpoint).encode(),
                                        meta_blob, bufs if metas else None,
                                        nbytes if metas else None)
        check_call(lib, rc, "td_restore")
        return {m["name"]: a for m, a in zip(metas, arrays)}

    # ---------- torch glue ----------
    def load_checkpoint(self, model, checkpoint):
        """Restore a checkpoint into a torch model in-place (by id or name)."""
        from .torch_adapter import load_into_model
        return load_into_model(self, model, checkpoint)


# --- ctypes type aliases (late import handling) ---
import ctypes  # noqa: E402

ctypes_void_p = ctypes.c_void_p
ctypes_uint64 = ctypes.c_uint64


def _to_tensor_dicts(obj):
    """Normalize module/state_dict/numpy-dict into [{name, dtype, shape, array}]."""
    import torch

    if isinstance(obj, dict):
        state = obj
    else:
        state = obj.state_dict()

    out = []
    for name, tensor in state.items():
        if not torch.is_tensor(tensor):
            # plain python/numpy values: keep as-is
            if isinstance(tensor, np.ndarray):
                out.append({"name": name, "dtype": dtype_str_from_np(tensor.dtype),
                            "shape": tuple(tensor.shape), "array": tensor})
            continue
        t = tensor.detach()
        if t.device.type != "cpu":
            t = t.cpu()  # engine consumes host memory
        if t.dtype == torch.bfloat16:
            # numpy has no bfloat16: persist as raw uint16 with dtype hint
            arr = t.view(torch.uint16).numpy()
            out.append({"name": name, "dtype": "bfloat16",
                        "shape": tuple(t.shape), "array": arr})
            continue
        arr = t.contiguous().numpy()
        out.append({"name": name, "dtype": str(arr.dtype),
                    "shape": tuple(arr.shape), "array": arr})
    return out
