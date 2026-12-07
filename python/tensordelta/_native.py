"""ctypes binding for libtensordelta.so (C ABI, see cpp/include/c_api.hpp)."""

import ctypes
import os
from pathlib import Path

import numpy as np


class TensorDeltaError(RuntimeError):
    pass


class TdSaveStats(ctypes.Structure):
    _fields_ = [
        ("encode_ms", ctypes.c_double),
        ("encode_wall_ms", ctypes.c_double),
        ("probe_ms", ctypes.c_double),
        ("base_ms", ctypes.c_double),
        ("batch_put_ms", ctypes.c_double),
        ("manifest_ms", ctypes.c_double),
        ("logical_bytes", ctypes.c_uint64),
        ("content_bytes", ctypes.c_uint64),
        ("delta_bytes", ctypes.c_uint64),
        ("blocks_ref", ctypes.c_uint64),
        ("blocks_delta", ctypes.c_uint64),
        ("blocks_full", ctypes.c_uint64),
    ]


class TdCompactStats(ctypes.Structure):
    _fields_ = [
        ("checkpoints_before", ctypes.c_uint64),
        ("checkpoints_after", ctypes.c_uint64),
        ("checkpoints_deleted", ctypes.c_uint64),
        ("blocks_rebased", ctypes.c_uint64),
        ("blocks_copied_full", ctypes.c_uint64),
        ("blocks_dedup_ref", ctypes.c_uint64),
        ("blocks_copied_delta", ctypes.c_uint64),
        ("bytes_before", ctypes.c_uint64),
        ("bytes_after", ctypes.c_uint64),
        ("bytes_reclaimed", ctypes.c_uint64),
        ("elapsed_ms", ctypes.c_double),
    ]


class TdEngineConfig(ctypes.Structure):
    _fields_ = [
        ("block_size", ctypes.c_uint64),
        ("enable_delta", ctypes.c_int),
        ("disable_dedup", ctypes.c_int),
        ("enable_shuffle", ctypes.c_int),
        ("predict_mode", ctypes.c_int),
        ("verify_dedup_bytes", ctypes.c_int),
        ("zstd_level", ctypes.c_int),
        ("max_chain_depth", ctypes.c_uint64),
        ("encode_threads", ctypes.c_int),
        ("restore_threads", ctypes.c_int),
        ("base_cache_bytes", ctypes.c_uint64),
        ("force_strategy", ctypes.c_int),
        ("compress_full", ctypes.c_int),
    ]


def _find_library():
    """Locate libtensordelta.so: env override, repo build dir, or system."""
    env = os.environ.get("TENSORDELTA_LIB")
    if env and Path(env).exists():
        return env
    candidates = [
        Path(__file__).resolve().parent.parent.parent / "build" / "libtensordelta.so",
        Path("/usr/local/lib/libtensordelta.so"),
        Path("/usr/lib/libtensordelta.so"),
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    raise TensorDeltaError(
        "libtensordelta.so not found; build the project or set TENSORDELTA_LIB"
    )


_lib = None
_lock_paths = {}


def load_library():
    global _lib
    if _lib is not None:
        return _lib
    lib = ctypes.CDLL(_find_library())

    lib.td_engine_open.restype = ctypes.c_void_p
    lib.td_engine_open.argtypes = [
        ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.td_engine_open_ex.restype = ctypes.c_void_p
    lib.td_engine_open_ex.argtypes = [ctypes.c_char_p, ctypes.POINTER(TdEngineConfig)]
    lib.td_engine_close.restype = None
    lib.td_engine_close.argtypes = [ctypes.c_void_p]

    lib.td_async_open.restype = ctypes.c_void_p
    lib.td_async_open.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.td_async_close.restype = None
    lib.td_async_close.argtypes = [ctypes.c_void_p]
    lib.td_async_stage.restype = ctypes.c_int64
    lib.td_async_stage.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]
    lib.td_async_await.restype = ctypes.c_int64
    lib.td_async_await.argtypes = [ctypes.c_void_p, ctypes.c_int64]
    lib.td_async_durable.restype = ctypes.c_int
    lib.td_async_durable.argtypes = [ctypes.c_void_p, ctypes.c_int64]
    lib.td_async_drain.restype = ctypes.c_int
    lib.td_async_drain.argtypes = [ctypes.c_void_p]
    lib.td_async_in_flight.restype = ctypes.c_int64
    lib.td_async_in_flight.argtypes = [ctypes.c_void_p]

    lib.td_save.restype = ctypes.c_int64
    lib.td_save_ex.restype = ctypes.c_int64
    lib.td_save_ex.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(TdSaveStats),
    ]
    lib.td_save.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
    ]
    # Return raw void* so we can explicitly release heap strings with td_free_str.
    lib.td_checkpoint_id_by_name.restype = ctypes.c_int64
    lib.td_checkpoint_id_by_name.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.td_restore_info.restype = ctypes.c_void_p
    lib.td_restore_info.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.td_restore_info_by_name.restype = ctypes.c_void_p
    lib.td_restore_info_by_name.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.td_restore.restype = ctypes.c_int
    lib.td_restore.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.td_restore_by_name.restype = ctypes.c_int
    lib.td_restore_by_name.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.td_list_checkpoints.restype = ctypes.c_void_p
    lib.td_list_checkpoints.argtypes = [ctypes.c_void_p]
    lib.td_delete_checkpoints.restype = ctypes.c_int
    lib.td_delete_checkpoints.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint64,
        ctypes.POINTER(TdCompactStats),
    ]
    lib.td_retain_last.restype = ctypes.c_int
    lib.td_retain_last.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(TdCompactStats),
    ]
    lib.td_compact.restype = ctypes.c_int
    lib.td_compact.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(TdCompactStats),
    ]
    lib.td_last_error.restype = ctypes.c_char_p
    lib.td_free_str.restype = None
    lib.td_free_str.argtypes = [ctypes.c_void_p]
    lib.td_version.restype = ctypes.c_char_p

    _lib = lib
    return lib


def take_c_str(lib, ptr):
    """Copy a heap-allocated C string into Python bytes and free the C pointer."""
    if not ptr:
        return None
    try:
        return ctypes.string_at(ptr)
    finally:
        lib.td_free_str(ctypes.c_void_p(ptr))


def check_call(lib, rc, what):
    if rc < 0:
        msg = lib.td_last_error()
        msg = msg.decode("utf-8", "replace") if msg else "unknown error"
        raise TensorDeltaError(f"{what} failed: {msg}")


def parse_meta(meta_bytes):
    """Wire format: name \\t dtype \\t shape(csv) \\t nbytes per line."""
    tensors = []
    text = meta_bytes.decode("utf-8")
    for line in text.split("\n"):
        if not line:
            continue
        parts = line.split("\t")
        name, dtype, shape_csv, nbytes = parts[0], parts[1], parts[2], parts[3]
        shape = tuple(int(d) for d in shape_csv.split(",")) if shape_csv else ()
        tensors.append(
            {
                "name": name,
                "dtype": dtype,
                "shape": shape,
                "nbytes": int(nbytes),
            }
        )
    return tensors


def build_meta(tensors):
    """tensors: list of dicts with name/dtype/shape (nbytes optional)."""
    lines = []
    for t in tensors:
        shape_csv = ",".join(str(d) for d in t["shape"])
        nbytes = t.get("nbytes", 0)
        lines.append(f"{t['name']}\t{t['dtype']}\t{shape_csv}\t{nbytes}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def np_dtype_from_str(dtype_str):
    m = {
        "float32": np.float32, "float64": np.float64, "float16": np.float16,
        # NumPy has no native bfloat16; carry exact 16-bit payload as uint16
        # (torch_adapter restores via .view(torch.bfloat16)).
        "bfloat16": np.uint16,
        "int8": np.int8, "int16": np.int16, "int32": np.int32, "int64": np.int64,
        "uint8": np.uint8, "uint16": np.uint16, "uint32": np.uint32,
        "uint64": np.uint64, "bool": np.bool_,
    }
    byte_order = dtype_str[:1]
    name = dtype_str[1:] if byte_order in ("<", ">") else dtype_str
    if name not in m:
        raise TensorDeltaError(f"unsupported dtype for numpy round-trip: {dtype_str}")
    dtype = np.dtype(m[name])
    return dtype.newbyteorder(byte_order) if name != dtype_str else dtype


def dtype_str_from_np(np_dtype):
    dtype = np.dtype(np_dtype)
    return dtype.name if dtype.isnative else dtype.byteorder + dtype.name
