"""Multi-version checkpoint helpers on top of Store."""

from .sdk import Store


def versions(store: Store, name=None):
    """All checkpoints, oldest first. Filter by name if given."""
    cps = store.list_checkpoints()
    if name is not None:
        cps = [c for c in cps if c["name"] == name]
    return cps


def latest_id(store: Store, name=None):
    cps = versions(store, name)
    if not cps:
        raise KeyError(f"no checkpoint{' named ' + name if name else ''}")
    return cps[-1]["id"]


def load_version(store: Store, name, step=-1):
    """Load the `step`-th save of `name` (default latest) as numpy tensors."""
    cps = versions(store, name)
    if not cps:
        raise KeyError(f"no checkpoint named {name}")
    return store.load_tensors(cps[step]["id"])


def save_training_step(store: Store, model, step: int):
    """save_checkpoint with a conventional name; returns checkpoint id."""
    return store.save_checkpoint(model, f"step_{int(step):08d}")
