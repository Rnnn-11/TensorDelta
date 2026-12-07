"""Distributed / PyTorch DCP adapters for TensorDelta v3.

Provides two integration layers for multi-rank DDP / FSDP / sharded training:

1. `DistributedRankStore`:
   Per-rank sharded TensorDelta store (`<root>/rank_<r>/`) with cross-rank
   synchronized commits (`torch.distributed.barrier()` + atomic rank-0 commit
   marker) and coordinated rolling-window compaction (`retain_last` / `compact`).
   Works both under real `torch.distributed` (NCCL/Gloo) and standalone for
   single-rank or offline unit tests.

2. `TensorDeltaStorageWriter` & `TensorDeltaStorageReader`:
   PyTorch Distributed Checkpoint (`torch.distributed.checkpoint`) storage
   backend that writes each rank's DCP shards into a persistent TensorDelta
   store (inheriting block-level deduplication, byte-plane shuffled XOR deltas,
   and lossless Full-block compression across training steps).
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .sdk import Store, TensorDeltaError, _to_tensor_dicts


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
        dir_fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _dist_barrier(process_group=None) -> None:
    try:
        import torch.distributed as dist
    except ImportError:
        return
    if dist.is_available() and dist.is_initialized():
        dist.barrier(group=process_group)


class DistributedRankStore:
    """Coordinated per-rank sharded TensorDelta store for DDP / FSDP training.

    Layout:
        <root>/
          rank_0000/   (TensorDelta Store owned exclusively by rank 0)
          rank_0001/   (TensorDelta Store owned exclusively by rank 1)
          ...
          commits/
            <checkpoint_name>.json   (atomically published by rank 0 AFTER all
                                      ranks finish durable persistence & barrier)
    """

    def __init__(
        self,
        root: str | Path,
        rank: int = 0,
        world_size: int = 1,
        *,
        process_group=None,
        **store_kwargs,
    ):
        self.root = Path(root)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.process_group = process_group
        self.rank_dir = self.root / f"rank_{self.rank:04d}"
        self.commits_dir = self.root / "commits"
        self.commits_dir.mkdir(parents=True, exist_ok=True)
        self.store = Store(str(self.rank_dir), **store_kwargs)

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "DistributedRankStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def save_state(self, state: dict, name: str, *, async_stage: bool = False) -> int:
        """Persist this rank's shard, synchronize all ranks, and commit globally."""
        if async_stage:
            seq, _ = self.store.save_checkpoint_async(state, name)
            cid = self.store.await_checkpoint(seq)
        else:
            cid = self.store.save_checkpoint(state, name)

        _dist_barrier(self.process_group)
        if self.rank == 0:
            marker = {
                "checkpoint_name": name,
                "world_size": self.world_size,
                "committed_unix_sec": time.time(),
            }
            _atomic_write_json(self.commits_dir / f"{name}.json", marker)
        _dist_barrier(self.process_group)
        return cid

    def load_state(self, name: str) -> Dict[str, np.ndarray]:
        """Load this rank's shard for a globally committed checkpoint name."""
        marker_path = self.commits_dir / f"{name}.json"
        if not marker_path.exists():
            raise TensorDeltaError(
                f"checkpoint '{name}' has no global commit marker at {marker_path}"
            )
        return self.store.load_tensors(name)

    def list_committed(self) -> List[str]:
        """Return globally committed checkpoint names ordered by commit timestamp."""
        entries = []
        for p in sorted(self.commits_dir.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                entries.append((float(data.get("committed_unix_sec", 0.0)), p.stem))
            except Exception:
                continue
        entries.sort(key=lambda x: (x[0], x[1]))
        return [name for _, name in entries]

    def retain_last(self, keep_count: int) -> dict:
        """Synchronously retain only the latest `keep_count` checkpoints across all ranks."""
        stats = self.store.retain_last(keep_count)
        _dist_barrier(self.process_group)
        if self.rank == 0:
            committed = self.list_committed()
            if len(committed) > keep_count:
                for old_name in committed[: len(committed) - keep_count]:
                    p = self.commits_dir / f"{old_name}.json"
                    if p.exists():
                        p.unlink()
        _dist_barrier(self.process_group)
        return stats

    def compact(self) -> dict:
        """Synchronously compact every rank's local TensorDelta store."""
        stats = self.store.compact()
        _dist_barrier(self.process_group)
        return stats


# ---------------------------------------------------------------------------
# Optional PyTorch Distributed Checkpoint (DCP) StorageWriter / StorageReader
# ---------------------------------------------------------------------------
try:
    import io as _io
    import pickle as _pickle
    import torch as _torch
    from torch.distributed.checkpoint.metadata import (
        Metadata as _DcpMetadata,
        StorageMeta as _DcpStorageMeta,
    )
    from torch.distributed.checkpoint.planner import (
        LoadPlan as _DcpLoadPlan,
        LoadPlanner as _DcpLoadPlanner,
        SavePlan as _DcpSavePlan,
        SavePlanner as _DcpSavePlanner,
        WriteItemType as _DcpWriteItemType,
    )
    from torch.distributed.checkpoint.storage import (
        StorageReader as _DcpStorageReader,
        StorageWriter as _DcpStorageWriter,
        WriteResult as _DcpWriteResult,
    )
    from torch.futures import Future as _TorchFuture

    _HAS_TORCH_DCP = True
except Exception:
    _HAS_TORCH_DCP = False
    _DcpStorageWriter = object  # type: ignore[assignment,misc]
    _DcpStorageReader = object  # type: ignore[assignment,misc]


def _dcp_item_key(item) -> str:
    idx = item.index
    offsets = ",".join(str(x) for x in (idx.offsets or ()))
    return f"{idx.fqn}@{offsets}" if offsets else str(idx.fqn)


class TensorDeltaStorageWriter(_DcpStorageWriter):
    """PyTorch DCP StorageWriter backed by per-rank TensorDelta incremental stores.

    Example (PyTorch >= 2.2)::

        import torch.distributed.checkpoint as dcp
        from tensordelta.dcp_adapter import TensorDeltaStorageWriter

        writer = TensorDeltaStorageWriter(
            "/path/to/store",
            checkpoint_name="step_100",
            compress_full=True,
            encode_threads=8,
        )
        dcp.save(state_dict, storage_writer=writer)
    """

    def __init__(
        self,
        root: str | Path,
        checkpoint_name: str = "latest",
        *,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
        **store_kwargs,
    ):
        if not _HAS_TORCH_DCP:
            raise ImportError(
                "PyTorch torch.distributed.checkpoint is required for TensorDeltaStorageWriter"
            )
        super().__init__()
        self.root = Path(root)
        self.checkpoint_name = str(checkpoint_name)
        self._rank = rank
        self._world_size = world_size
        self._store_kwargs = dict(store_kwargs)
        self._store_kwargs.setdefault("enable_delta", True)
        self._store_kwargs.setdefault("compress_full", True)
        self.meta_dir = self.root / "dcp_metadata"
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self._resolved_rank = 0

    def reset(self, checkpoint_id: Any = None) -> None:
        if checkpoint_id is not None:
            self.checkpoint_name = str(checkpoint_id)

    def set_up_storage_writer(self, is_coordinator: bool) -> None:
        import torch.distributed as dist

        if self._rank is not None:
            self._resolved_rank = int(self._rank)
        elif dist.is_available() and dist.is_initialized():
            self._resolved_rank = dist.get_rank()
        else:
            self._resolved_rank = 0

    def prepare_local_plan(self, plan: "_DcpSavePlan") -> "_DcpSavePlan":
        return plan

    def prepare_global_plan(self, plans: List["_DcpSavePlan"]) -> List["_DcpSavePlan"]:
        return plans

    def write_data(
        self, plan: "_DcpSavePlan", planner: "_DcpSavePlanner"
    ) -> "_TorchFuture[List[_DcpWriteResult]]":
        rank_dir = self.root / f"rank_{self._resolved_rank:04d}"
        arrays: Dict[str, np.ndarray] = {}
        dtypes: Dict[str, str] = {}
        shapes: Dict[str, tuple] = {}
        results: List[_DcpWriteResult] = []

        for item in plan.items:
            key = _dcp_item_key(item)
            data = planner.resolve_data(item)
            if item.type == _DcpWriteItemType.BYTE_IO:
                raw_bytes = data.getvalue()
                arr = np.frombuffer(raw_bytes, dtype=np.uint8).copy()
                arrays[key] = arr
                dtypes[key] = "uint8"
                shapes[key] = tuple(arr.shape)
                nbytes = arr.nbytes
            else:
                t = data.detach()
                if t.device.type != "cpu":
                    t = t.cpu()
                if t.dtype == _torch.bfloat16:
                    arr = t.contiguous().view(_torch.uint16).numpy()
                    dtypes[key] = "bfloat16"
                else:
                    arr = t.contiguous().numpy()
                    dtypes[key] = str(arr.dtype)
                arrays[key] = arr
                shapes[key] = tuple(t.shape)
                nbytes = arr.nbytes

            results.append(
                _DcpWriteResult(
                    index=item.index,
                    size_in_bytes=nbytes,
                    storage_data={
                        "rank": self._resolved_rank,
                        "key": key,
                        "checkpoint_name": self.checkpoint_name,
                    },
                )
            )

        with Store(str(rank_dir), **self._store_kwargs) as store:
            store.save_tensors(arrays, self.checkpoint_name, dtypes=dtypes, shapes=shapes)

        fut: _TorchFuture[List[_DcpWriteResult]] = _TorchFuture()
        fut.set_result(results)
        return fut

    def finish(self, metadata: "_DcpMetadata", results: List[List["_DcpWriteResult"]]) -> None:
        storage_md = {}
        for rank_results in results:
            for wr in rank_results:
                storage_md[wr.index] = wr.storage_data
        metadata.storage_data = storage_md
        metadata.storage_meta = _DcpStorageMeta(
            checkpoint_id=self.checkpoint_name, save_id=self.checkpoint_name
        )
        meta_path = self.meta_dir / f"{self.checkpoint_name}.pkl"
        tmp = meta_path.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as f:
            _pickle.dump(metadata, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, meta_path)

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id: Any) -> bool:
        return bool(checkpoint_id)


class TensorDeltaStorageReader(_DcpStorageReader):
    """PyTorch DCP StorageReader reading shards from TensorDelta stores."""

    def __init__(
        self,
        root: str | Path,
        checkpoint_name: str = "latest",
        *,
        restore_threads: int = 8,
    ):
        if not _HAS_TORCH_DCP:
            raise ImportError(
                "PyTorch torch.distributed.checkpoint is required for TensorDeltaStorageReader"
            )
        super().__init__()
        self.root = Path(root)
        self.checkpoint_name = str(checkpoint_name)
        self.restore_threads = int(restore_threads)
        self.meta_dir = self.root / "dcp_metadata"
        self._storage_data: Dict[Any, dict] = {}

    def reset(self, checkpoint_id: Any = None) -> None:
        if checkpoint_id is not None:
            self.checkpoint_name = str(checkpoint_id)

    def read_metadata(self) -> "_DcpMetadata":
        meta_path = self.meta_dir / f"{self.checkpoint_name}.pkl"
        with open(meta_path, "rb") as f:
            md = _pickle.load(f)
        self._storage_data = md.storage_data or {}
        return md

    def set_up_storage_reader(self, metadata: "_DcpMetadata", is_coordinator: bool) -> None:
        self._storage_data = metadata.storage_data or {}

    def prepare_local_plan(self, plan: "_DcpLoadPlan") -> "_DcpLoadPlan":
        return plan

    def prepare_global_plan(self, plans: List["_DcpLoadPlan"]) -> List["_DcpLoadPlan"]:
        return plans

    def read_data(
        self, plan: "_DcpLoadPlan", planner: "_DcpLoadPlanner"
    ) -> "_TorchFuture[None]":
        # Group reads by source rank store to minimize store opens.
        by_rank: Dict[int, List[tuple]] = {}
        for req in plan.items:
            info = self._storage_data[req.storage_index]
            by_rank.setdefault(int(info["rank"]), []).append((req, info))

        for src_rank, items in by_rank.items():
            rank_dir = self.root / f"rank_{src_rank:04d}"
            with Store(str(rank_dir), restore_threads=self.restore_threads) as store:
                ckpt_name = items[0][1]["checkpoint_name"]
                tensors = store.load_tensors(ckpt_name)
                metas = {m["name"]: m for m in store.restore_info(ckpt_name)}
            for req, info in items:
                key = info["key"]
                arr = tensors[key]
                meta = metas[key]
                if req.type.name == "BYTE_IO":
                    planner.load_bytes(_io.BytesIO(arr.tobytes()), req)
                else:
                    t = _torch.from_numpy(arr)
                    if meta["dtype"] == "bfloat16":
                        t = t.view(_torch.bfloat16).reshape(meta["shape"])
                    elif tuple(t.shape) != tuple(meta["shape"]):
                        t = t.reshape(meta["shape"])
                    # Narrow to requested slice if partial shard read.
                    for dim, (off, length) in enumerate(zip(req.storage_offsets, req.lengths)):
                        t = t.narrow(dim, off, length)
                    target = planner.resolve_tensor(req).detach()
                    target.copy_(t.to(device=target.device, dtype=target.dtype))
                    planner.commit_tensor(req, target)

        fut: _TorchFuture[None] = _TorchFuture()
        fut.set_result(None)
        return fut

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id: Any) -> bool:
        return bool(checkpoint_id)
