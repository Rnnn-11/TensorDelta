"""torch.nn.Module glue for TensorDelta Store."""

import numpy as np

from ._native import TensorDeltaError


def _populate_state_dict(store, state_dict, checkpoint):
    tensors = store.load_tensors(checkpoint)
    metas = {m["name"]: m for m in store.restore_info(checkpoint)}

    import torch

    out = {}
    for name, arr in tensors.items():
        meta = metas[name]
        t = torch.from_numpy(arr)
        if meta["dtype"] == "bfloat16":
            t = t.view(torch.bfloat16).reshape(meta["shape"])
        elif tuple(t.shape) != tuple(meta["shape"]):
            t = t.reshape(meta["shape"])
        out[name] = t
    return out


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
