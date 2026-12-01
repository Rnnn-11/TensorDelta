"""tests/test_basic.py — Python SDK smoke + correctness (numpy path)."""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import shutil
import tempfile
from threading import Event
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import numpy as np
from tensordelta import Store, TensorDeltaError
from tensordelta._native import build_meta

ROOT = Path(__file__).resolve().parent.parent / "data" / "td_py_basic"


def test_named_restore_during_async_commit():
    metadata_read = Event()
    commit_finished = Event()

    class PausingStore(Store):
        def restore_info(self, checkpoint):
            metadata = super().restore_info(checkpoint)
            if not commit_finished.is_set():
                metadata_read.set()
                assert commit_finished.wait(10)
            return metadata

    with tempfile.TemporaryDirectory() as root, PausingStore(root) as store:
        store.save_tensors({"old": np.array([1.0], dtype=np.float32)}, "latest")
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(store.load_tensors, "latest")
            try:
                assert metadata_read.wait(10)
                seq, _ = store.save_tensors_async(
                    {"new": np.array([0x40000000], dtype=np.uint32)}, "latest"
                )
                store.await_checkpoint(seq)
            finally:
                commit_finished.set()
            result = pending.result(timeout=10)
        assert set(result) == {"old"}
        np.testing.assert_array_equal(result["old"], np.array([1.0], dtype=np.float32))
        assert set(store.load_tensors("latest")) == {"new"}

        # A C ABI caller must not get bytes under stale, same-size metadata.
        out = ctypes.c_uint32(7)
        pointers = (ctypes.c_void_p * 1)(ctypes.addressof(out))
        sizes = (ctypes.c_uint64 * 1)(ctypes.sizeof(out))
        old_meta = build_meta(store.restore_info(1))
        assert store.lib.td_restore_by_name(
            store._handle, b"latest", old_meta, pointers, sizes
        ) == -1
        assert b"metadata mismatch" in store.lib.td_last_error()
        assert out.value == 7


def test_array_like_shape_roundtrip():
    """Regression: plain lists (array-like without .shape) must keep their
    real shape; np.asarray reports it before the contiguous conversion."""
    import tempfile
    with tempfile.TemporaryDirectory() as root:
        with Store(root, block_size=64 * 1024) as store:
            cid = store.save_tensors(
                {"vec": [1, 2, 3], "nested": [[1, 2], [3, 4]], "scalar": np.float32(7.0)},
                "array_like",
            )
            out = store.load_tensors(cid)
            assert out["vec"].shape == (3,), out["vec"].shape
            assert out["vec"].tolist() == [1, 2, 3]
            assert out["nested"].shape == (2, 2)
            assert out["scalar"].shape == ()


def test_numpy_byte_order():
    with tempfile.TemporaryDirectory() as root, Store(root) as store:
        original = np.array([1, 256], dtype=np.dtype("i4").newbyteorder("S"))
        cid = store.save_checkpoint({"array": original}, "other-endian")
        restored = store.load_tensors(cid)["array"]
        assert restored.dtype == original.dtype
        assert restored.tobytes() == original.tobytes()
        np.testing.assert_array_equal(restored, original)


def test_zero_dim_shape_roundtrip():
    """Regression: 0-dim tensors (e.g. AdamW `step`) must restore with shape (),
    not (1,). The old `dict.get(n) or default` treated the empty-tuple shape as
    falsy and silently widened it, breaking torch.equal on optimizer state."""
    import tempfile
    with tempfile.TemporaryDirectory() as root:
        scalar = np.float32(3.0)          # 0-dim
        step_like = np.asarray(5.0, dtype=np.float32)  # 0-dim
        vec = np.arange(4, dtype=np.float32)
        with Store(root, block_size=64 * 1024) as store:
            cid = store.save_tensors(
                {"scalar": scalar, "step": step_like, "vec": vec}, "s"
            )
            out = store.load_tensors(cid)
            assert out["scalar"].shape == (), out["scalar"].shape
            assert out["step"].shape == (), out["step"].shape
            assert float(out["scalar"]) == 3.0
            assert float(out["step"]) == 5.0
            assert out["vec"].shape == (4,)
            assert np.array_equal(out["vec"], vec)
            # meta records the true () shape
            meta = {m["name"]: m for m in store.restore_info(cid)}
            assert meta["scalar"]["shape"] == (), meta["scalar"]["shape"]


def main():
    test_zero_dim_shape_roundtrip()

    shutil.rmtree(ROOT, ignore_errors=True)
    np.random.seed(0)

    w0 = np.random.randn(1024, 256).astype(np.float32)
    b0 = np.random.randn(256).astype(np.float32)
    i64 = np.arange(1000, dtype=np.int64)
    u8 = (np.random.randn(4096) > 0).astype(np.uint8)

    with Store(ROOT, block_size=64 * 1024) as store:
        cid1 = store.save_tensors(
            {"w": w0, "b": b0, "idx": i64, "flags": u8}, "step_0"
        )
        # small update: one element + one full rewire of b
        w1 = w0.copy()
        w1[5, 7] += 1.0
        b1 = np.random.randn(256).astype(np.float32)
        cid2 = store.save_tensors({"w": w1, "b": b1, "idx": i64, "flags": u8}, "step_1")

        cps = store.list_checkpoints()
        assert [c["id"] for c in cps] == [1, 2], cps
        assert [c["name"] for c in cps] == ["step_0", "step_1"], cps

        r0 = store.load_tensors(cid1)
        assert np.array_equal(r0["w"], w0), "v0 weight mismatch"
        assert np.array_equal(r0["b"], b0), "v0 bias mismatch"
        assert np.array_equal(r0["idx"], i64)
        assert np.array_equal(r0["flags"], u8)

        r1 = store.load_tensors(cid2)
        assert np.array_equal(r1["w"], w1), "v1 weight mismatch"
        assert np.array_equal(r1["b"], b1), "v1 bias mismatch"

        # by-name restore (latest match)
        rn = store.load_tensors("step_0")
        assert np.array_equal(rn["w"], w0)

        info = store.restore_info(cid2)
        assert {m["name"] for m in info} == {"w", "b", "idx", "flags"}
        assert info[0]["shape"] == (1024, 256), info

        # async save + mutation-after-stage isolation
        w2 = w1.copy()
        w2[0, 0] += 3.5
        snap_w2 = w2.copy()
        seq, stage_ms = store.save_tensors_async({"w": w2, "b": b1}, "step_async")
        assert stage_ms >= 0.0
        w2[:] = -999.0  # mutate caller array immediately after stage() returns
        store.drain()
        assert store.is_durable(seq) is True
        cid3 = store.await_checkpoint(seq)
        assert cid3 >= 3
        r2 = store.load_tensors(cid3)
        assert np.array_equal(r2["w"], snap_w2), "async snapshot leaked caller mutation"

    # Optional PyTorch bfloat16 + training state round-trip test
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        bf_root = ROOT.parent / "td_py_bf16"
        shutil.rmtree(bf_root, ignore_errors=True)
        with Store(bf_root, block_size=64 * 1024, encode_threads=4) as store:
            t0 = torch.randn(256, 128, dtype=torch.bfloat16)
            cid = store.save_checkpoint({"bf": t0}, "bf16_v0")
            raw = store.load_tensors(cid)
            restored = torch.from_numpy(raw["bf"]).view(torch.bfloat16).reshape(t0.shape)
            assert torch.equal(restored, t0), "bfloat16 round-trip mismatch"
        shutil.rmtree(bf_root, ignore_errors=True)

    test_array_like_shape_roundtrip()
    test_named_restore_during_async_commit()
    test_numpy_byte_order()
    print("test_basic.py PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
