"""TensorDelta Python SDK.

Usage:
    from tensordelta import Store
    store = Store("/path/to/store")            # creates or opens
    cid = store.save_checkpoint(model, "step_100")
    store.load_checkpoint(model, "step_100")   # restores in-place
"""

from .sdk import Store, TensorDeltaError, __version__

__all__ = ["Store", "TensorDeltaError", "__version__"]
__version__ = "0.3.0"
