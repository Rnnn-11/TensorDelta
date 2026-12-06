"""TensorDelta Python SDK.

Usage:
    from tensordelta import Store
    store = Store("/path/to/store")            # creates or opens
    cid = store.save_checkpoint(model, "step_100")
    store.load_checkpoint(model, "step_100")   # restores in-place
"""

from .dcp_adapter import (
    DistributedRankStore,
    TensorDeltaStorageReader,
    TensorDeltaStorageWriter,
)
from .sdk import Store, TensorDeltaError, __version__

__all__ = [
    "Store",
    "TensorDeltaError",
    "DistributedRankStore",
    "TensorDeltaStorageWriter",
    "TensorDeltaStorageReader",
    "__version__",
]
