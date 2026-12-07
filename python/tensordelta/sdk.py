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
    TdEngineConfig,
    TensorDeltaError,
    build_meta,
    check_call,
    dtype_str_from_np,
    load_library,
    np_dtype_from_str,
    parse_meta,
    take_c_str,
)

_open_engines = []

__version__ = "0.7.0"


class Store:
    def __init__(
        self,
        root,
        block_size=1 << 20,
        enable_delta=True,
        zstd_level=3,
        max_chain_depth=10,
        *,
        disable_dedup=False,
        enable_shuffle=True,
        predict_mode=False,
        verify_dedup_bytes=True,
        encode_threads=1,
        restore_threads=0,
        base_cache_bytes=2 << 30,
        force_strategy=-1,
        compress_full=False,
        async_queue_depth=2,
    ):
        lib = load_library()
        self.lib = lib
        self.root = str(Path(root))
        self._async_queue_depth = int(async_queue_depth)
        self._async_handle = None
        cfg = TdEngineConfig(
            block_size=int(block_size),
            enable_delta=1 if enable_delta else 0,
            disable_dedup=1 if disable_dedup else 0,
            enable_shuffle=1 if enable_shuffle else 0,
            predict_mode=1 if predict_mode else 0,
            verify_dedup_bytes=1 if verify_dedup_bytes else 0,
            zstd_level=int(zstd_level),
            max_chain_depth=int(max_chain_depth),
            encode_threads=int(encode_threads),
            restore_threads=int(restore_threads),
            base_cache_bytes=int(base_cache_bytes),
            force_strategy=int(force_strategy),
            compress_full=1 if compress_full else 0,
        )
        self._handle = lib.td_engine_open_ex(self.root.encode(), ctypes.byref(cfg))
        if not self._handle:
            msg = lib.td_last_error()
            raise TensorDeltaError(
                f"open store '{root}' failed: "
                f"{msg.decode() if msg else 'unknown'}"
            )
        _open_engines.append(self._handle)
        atexit.register(self._cleanup)

    def _cleanup(self):
        # Always close AsyncWriter (joining background worker) BEFORE Engine.
        if self._async_handle:
            self.lib.td_async_close(self._async_handle)
            self._async_handle = None
        if self._handle:
            self.lib.td_engine_close(self._handle)
            self._handle = None

    def _ensure_async(self):
        if self._async_handle is None:
            ah = self.lib.td_async_open(self._handle, int(self._async_queue_depth))
            if not ah:
                msg = self.lib.td_last_error()
                raise TensorDeltaError(
                    f"td_async_open failed: {msg.decode() if msg else 'unknown'}"
                )
            self._async_handle = ah
        return self._async_handle

    def close(self):
        self._cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---------- save ----------
    def _pack_arrays(self, arrays, dtypes=None, shapes=None):
        names = list(arrays.keys())
        metas = []
        keepalive = []
        datas = (ctypes_void_p * len(names))()
        nbytes_arr = (ctypes_uint64 * len(names))()
        for i, n in enumerate(names):
            src = arrays[n]
            # Capture the TRUE shape via np.asarray FIRST: it accepts anything
            # array-like (lists, scalars, ndarrays) and reports the real shape,
            # while np.ascontiguousarray alone would promote 0-dim input to
            # ndim >= 1 and plain lists have no .shape attribute at all.
            # Explicit caller-supplied shapes still take precedence.
            shape = shapes[n] if (shapes and n in shapes) else tuple(np.asarray(src).shape)
            arr = np.ascontiguousarray(src)
            if arr.ndim == 0:
                arr = arr.reshape(1)
            keepalive.append(arr)
            dtype = (dtypes or {}).get(n) or dtype_str_from_np(arr.dtype)
            metas.append({"name": n, "dtype": dtype, "shape": tuple(shape),
                          "nbytes": arr.nbytes})
            datas[i] = arr.ctypes.data_as(ctypes_void_p)
            nbytes_arr[i] = arr.nbytes
        return names, metas, datas, nbytes_arr, keepalive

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
        names, metas, datas, nbytes_arr, _keepalive = self._pack_arrays(
            arrays, dtypes=dtypes, shapes=shapes
        )
        rc = lib.td_save(
            self._handle, name.encode(),
            build_meta(metas),
            datas if names else None,
            nbytes_arr if names else None,
        )
        check_call(lib, rc if rc < 0 else 0, "td_save")
        return int(rc)

    def save_tensors_stats(self, arrays, name, dtypes=None, shapes=None):
        """save_tensors + per-phase engine stats (algorithm-effectiveness
        benches). Returns (checkpoint_id, dict of timings/counters)."""
        lib = self.lib
        from ._native import TdSaveStats
        names, metas, datas, nbytes_arr, _keepalive = self._pack_arrays(
            arrays, dtypes=dtypes, shapes=shapes
        )
        st = TdSaveStats()
        rc = lib.td_save_ex(
            self._handle, name.encode(),
            build_meta(metas),
            datas if names else None,
            nbytes_arr if names else None,
            ctypes.byref(st),
        )
        check_call(lib, rc if rc < 0 else 0, "td_save_ex")
        stats = {f: getattr(st, f) for f, _ in TdSaveStats._fields_}
        return int(rc), stats

    # ---------- async save ----------
    def save_tensors_async(self, arrays, name, dtypes=None, shapes=None, timeout_ms=0):
        """Stage tensors into the C++ AsyncWriter. Returns (job_seq, stage_ms)."""
        lib = self.lib
        ah = self._ensure_async()
        names, metas, datas, nbytes_arr, _keepalive = self._pack_arrays(
            arrays, dtypes=dtypes, shapes=shapes
        )
        stage_ms = ctypes.c_double(0.0)
        seq = lib.td_async_stage(
            ah, name.encode(), build_meta(metas),
            datas if names else None,
            nbytes_arr if names else None,
            int(timeout_ms), ctypes.byref(stage_ms),
        )
        check_call(lib, seq if seq < 0 else 0, "td_async_stage")
        return int(seq), float(stage_ms.value)

    def save_checkpoint_async(self, obj, name, timeout_ms=0):
        """Stage a torch Module/state_dict/numpy dict asynchronously."""
        tensors = _to_tensor_dicts(obj)
        return self.save_tensors_async(
            {t["name"]: t["array"] for t in tensors}, name,
            dtypes={t["name"]: t["dtype"] for t in tensors},
            shapes={t["name"]: t["shape"] for t in tensors},
            timeout_ms=timeout_ms,
        )

    def await_checkpoint(self, job_seq):
        """Block until staged job `job_seq` is durable; returns checkpoint_id."""
        ah = self._ensure_async()
        cid = self.lib.td_async_await(ah, int(job_seq))
        check_call(self.lib, cid if cid < 0 else 0, "td_async_await")
        return int(cid)

    def is_durable(self, job_seq):
        ah = self._ensure_async()
        rc = self.lib.td_async_durable(ah, int(job_seq))
        check_call(self.lib, rc if rc < 0 else 0, "td_async_durable")
        return rc == 1

    def drain(self):
        if self._async_handle is not None:
            rc = self.lib.td_async_drain(self._async_handle)
            check_call(self.lib, rc, "td_async_drain")

    def in_flight(self):
        if self._async_handle is None:
            return 0
        rc = self.lib.td_async_in_flight(self._async_handle)
        check_call(self.lib, rc if rc < 0 else 0, "td_async_in_flight")
        return int(rc)

    # ---------- restore ----------
    def list_checkpoints(self):
        raw = take_c_str(self.lib, self.lib.td_list_checkpoints(self._handle))
        out = []
        for line in (raw or b"").decode().split("\n"):
            if not line:
                continue
            cid, name, created, ntensors = line.split("\t")
            out.append({"id": int(cid), "name": name, "created": int(created),
                        "n_tensors": int(ntensors)})
        return out

    def _resolve_checkpoint_id(self, checkpoint):
        if isinstance(checkpoint, int):
            return checkpoint
        cid = self.lib.td_checkpoint_id_by_name(self._handle, str(checkpoint).encode())
        check_call(self.lib, cid if cid < 0 else 0, "td_checkpoint_id_by_name")
        return int(cid)

    def restore_info(self, checkpoint):
        """checkpoint: int id or str name. Returns list of tensor metas."""
        lib = self.lib
        cid = self._resolve_checkpoint_id(checkpoint)
        s = take_c_str(lib, lib.td_restore_info(self._handle, cid))
        check_call(lib, -1 if s is None else 0, "td_restore_info")
        return parse_meta(s)

    def load_tensors(self, checkpoint):
        """checkpoint: id or name. Returns dict[name, np.ndarray]."""
        cid = self._resolve_checkpoint_id(checkpoint)
        metas = self.restore_info(cid)
        lib = self.lib
        bufs = (ctypes_void_p * len(metas))()
        nbytes = (ctypes_uint64 * len(metas))()
        arrays = []
        meta_lines = []
        for i, m in enumerate(metas):
            dt = np_dtype_from_str(m["dtype"])
            # np.empty handles the 0-dim shape () natively (nbytes is set by
            # dtype); the old `if shape else np.empty(1)` workaround turned
            # every 0-dim tensor into shape (1,).
            arr = np.empty(m["shape"], dtype=dt)
            arrays.append(arr)
            bufs[i] = arr.ctypes.data_as(ctypes_void_p)
            nbytes[i] = arr.nbytes
            meta_lines.append(m)
        meta_blob = build_meta(meta_lines)
        rc = lib.td_restore(self._handle, cid, meta_blob,
                            bufs if metas else None, nbytes if metas else None)
        check_call(lib, rc, "td_restore")
        return {m["name"]: a for m, a in zip(metas, arrays)}

    # ---------- lifecycle / compaction ----------
    def delete_checkpoints(self, checkpoints):
        """Delete one or more checkpoints (int id or str name) and compact.

        Returns compaction stats dict (checkpoints_deleted, blocks_rebased,
        bytes_before, bytes_after, bytes_reclaimed, elapsed_ms, ...).
        """
        from ._native import TdCompactStats
        if isinstance(checkpoints, (int, str)):
            checkpoints = [checkpoints]
        cids = [self._resolve_checkpoint_id(c) for c in checkpoints]
        arr = (ctypes_uint64 * len(cids))(*cids) if cids else None
        st = TdCompactStats()
        rc = self.lib.td_delete_checkpoints(
            self._handle, arr, len(cids), ctypes.byref(st)
        )
        check_call(self.lib, rc, "td_delete_checkpoints")
        return {f: getattr(st, f) for f, _ in TdCompactStats._fields_}

    def retain_last(self, keep_count):
        """Keep only the latest `keep_count` checkpoints and compact dead segments."""
        from ._native import TdCompactStats
        st = TdCompactStats()
        rc = self.lib.td_retain_last(
            self._handle, int(keep_count), ctypes.byref(st)
        )
        check_call(self.lib, rc, "td_retain_last")
        return {f: getattr(st, f) for f, _ in TdCompactStats._fields_}

    def compact(self):
        """Compact all retained checkpoints into fresh segments and reclaim space."""
        from ._native import TdCompactStats
        st = TdCompactStats()
        rc = self.lib.td_compact(self._handle, ctypes.byref(st))
        check_call(self.lib, rc, "td_compact")
        return {f: getattr(st, f) for f, _ in TdCompactStats._fields_}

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
    try:
        import torch
    except ImportError:
        torch = None

    if isinstance(obj, dict):
        state = obj
    else:
        state = obj.state_dict()

    out = []
    for name, tensor in state.items():
        if torch is None or not torch.is_tensor(tensor):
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
            arr = t.contiguous().view(torch.uint16).numpy()
            out.append({"name": name, "dtype": "bfloat16",
                        "shape": tuple(t.shape), "array": arr})
            continue
        arr = t.contiguous().numpy()
        out.append({"name": name, "dtype": str(arr.dtype),
                    "shape": tuple(arr.shape), "array": arr})
    return out
