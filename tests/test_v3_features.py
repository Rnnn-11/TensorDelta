"""tests/test_v3_features.py — Python SDK integration tests for TensorDelta v3:
  1. compress_full=True lossless Full/Rebase block compression + v2 interop
  2. delete_checkpoints (by id & by name), retain_last, and compact() via C ABI
  3. DistributedRankStore multi-rank sharded atomic commit & rolling compaction
"""
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import numpy as np
from tensordelta import DistributedRankStore, Store, TensorDeltaError


def test_compress_full_python_sdk():
    rng = np.random.default_rng(2026)
    w0 = rng.normal(0.0, 0.02, size=(512, 512)).astype(np.float32)  # 1 MiB
    m0 = rng.normal(0.0, 1e-4, size=(512, 512)).astype(np.float32)  # 1 MiB
    frozen = rng.normal(0.0, 0.02, size=(256, 512)).astype(np.float32)  # 512 KiB

    with tempfile.TemporaryDirectory() as d_raw, tempfile.TemporaryDirectory() as d_cmp:
        with Store(d_raw, block_size=256 * 1024, compress_full=False, encode_threads=4) as s_raw:
            _, st_raw = s_raw.save_tensors_stats({"w": w0, "m": m0, "f": frozen}, "v0")
        with Store(d_cmp, block_size=256 * 1024, compress_full=True, encode_threads=4) as s_cmp:
            cid, st_cmp = s_cmp.save_tensors_stats({"w": w0, "m": m0, "f": frozen}, "v0")
            # Pure Gaussian FP32 has 3 high-entropy mantissa bytes (~86-88% lossless bound).
            assert st_cmp["content_bytes"] < st_raw["content_bytes"] * 0.90, (st_cmp, st_raw)
        # Reopen with default v2 settings (compress_full=False) -> bit-exact restore!
        with Store(d_cmp, block_size=256 * 1024, compress_full=False) as s_reopen:
            got = s_reopen.load_tensors(cid)
            assert got["w"].tobytes() == w0.tobytes()
            assert got["m"].tobytes() == m0.tobytes()
            assert got["f"].tobytes() == frozen.tobytes()


def test_lifecycle_delete_retain_compact_python():
    rng = np.random.default_rng(77)
    cur = rng.normal(0.0, 0.02, size=(256, 256)).astype(np.float32)  # 256 KiB
    frozen = rng.normal(0.0, 0.02, size=(256, 256)).astype(np.float32)
    snaps = []

    with tempfile.TemporaryDirectory() as root:
        with Store(root, block_size=128 * 1024, compress_full=True, encode_threads=4) as store:
            for i in range(12):
                if i > 0:
                    cur = (cur + rng.normal(0.0, 1e-3, cur.shape)).astype(np.float32)
                snaps.append(cur.copy())
                store.save_tensors({"w": cur, "f": frozen}, f"step_{i:02d}")

            # Delete by name AND by int id.
            st_del = store.delete_checkpoints(["step_00", 3])  # deletes step_00 (id=1) & step_02 (id=3)
            assert st_del["checkpoints_before"] == 12
            assert st_del["checkpoints_deleted"] == 2
            assert st_del["checkpoints_after"] == 10
            assert st_del["blocks_rebased"] > 0

            # Deleted checkpoint must raise.
            try:
                store.load_tensors("step_00")
                raise AssertionError("deleted checkpoint should not restore")
            except TensorDeltaError:
                pass

            # Retain only last 3 checkpoints -> big space reclamation!
            st_ret = store.retain_last(3)
            assert st_ret["checkpoints_before"] == 10
            assert st_ret["checkpoints_after"] == 3
            assert st_ret["checkpoints_deleted"] == 7
            assert st_ret["bytes_reclaimed"] > 0
            assert st_ret["bytes_after"] < st_ret["bytes_before"]

            # Explicit compact() succeeds cleanly.
            st_cmp = store.compact()
            assert st_cmp["checkpoints_after"] == 3

        # Reopen and verify all 3 retained checkpoints bit-exact.
        with Store(root, block_size=128 * 1024) as store:
            cps = store.list_checkpoints()
            assert [c["name"] for c in cps] == ["step_09", "step_10", "step_11"]
            for idx, cp in zip([9, 10, 11], cps):
                got = store.load_tensors(cp["id"])
                assert got["w"].tobytes() == snaps[idx].tobytes()
                assert got["f"].tobytes() == frozen.tobytes()


def test_distributed_rank_store_offline():
    rng = np.random.default_rng(99)
    with tempfile.TemporaryDirectory() as root:
        # Simulate 2-rank sharded training stores sharing one root directory.
        r0 = DistributedRankStore(root, rank=0, world_size=2, block_size=64 * 1024, compress_full=True)
        r1 = DistributedRankStore(root, rank=1, world_size=2, block_size=64 * 1024, compress_full=True)
        try:
            snaps0, snaps1 = [], []
            w0 = rng.normal(0.0, 0.02, (128, 128)).astype(np.float32)
            w1 = rng.normal(0.0, 0.02, (128, 128)).astype(np.float32)
            for step in range(6):
                w0 = (w0 + rng.normal(0.0, 1e-3, w0.shape)).astype(np.float32)
                w1 = (w1 + rng.normal(0.0, 1e-3, w1.shape)).astype(np.float32)
                snaps0.append(w0.copy())
                snaps1.append(w1.copy())
                # Non-zero rank saves its shard first; rank 0 publishes commit marker.
                r1.save_state({"shard": w1}, f"step_{step:02d}")
                r0.save_state({"shard": w0}, f"step_{step:02d}")

            assert len(r0.list_committed()) == 6
            r1.retain_last(2)
            r0.retain_last(2)
            assert r0.list_committed() == ["step_04", "step_05"]

            got0 = r0.load_state("step_05")["shard"]
            got1 = r1.load_state("step_05")["shard"]
            assert got0.tobytes() == snaps0[5].tobytes()
            assert got1.tobytes() == snaps1[5].tobytes()
        finally:
            r0.close()
            r1.close()


def test_v4_ordsub_and_flat_bucket_packing():
    """Verify v4 force_strategy=6 (OrdSub+ZigZag) + 64MiB flat-bucket pack/unpack
    including 0-D scalar tensors and empty arrays."""
    rng = np.random.default_rng(2027)
    w0 = rng.normal(0.0, 0.02, size=(512, 512)).astype(np.float32)
    w1 = (w0 + rng.normal(0.0, 5e-4, size=w0.shape)).astype(np.float32)
    step0 = np.asarray(1.0, dtype=np.float32)  # 0-D scalar!
    step1 = np.asarray(2.0, dtype=np.float32)
    empty = np.empty((0, 4), dtype=np.float32)

    with tempfile.TemporaryDirectory() as d_xor, tempfile.TemporaryDirectory() as d_sub:
        with Store(d_xor, block_size=256 * 1024, force_strategy=5, encode_threads=4) as s_xor:
            s_xor.save_tensors({"w": w0, "step": step0}, "v0")
            _, st_xor = s_xor.save_tensors_stats({"w": w1, "step": step1}, "v1")
        with Store(d_sub, block_size=256 * 1024, force_strategy=6, compress_full=True, encode_threads=4) as s_sub:
            s_sub.save_tensors({"w": w0, "step": step0}, "v0")
            cid, st_sub = s_sub.save_tensors_stats({"w": w1, "step": step1}, "v1")
            assert st_sub["delta_bytes"] < st_xor["delta_bytes"], (st_sub, st_xor)
            got = s_sub.load_tensors(cid)
            assert got["w"].tobytes() == w1.tobytes()
            assert got["step"].shape == () and float(got["step"]) == 2.0

    # Round-trip test for Exp 11 flat-bucket uint8 pack/unpack logic (small 512 KiB bucket).
    sample = {
        "w": w1,
        "step": step1,
        "bf": rng.integers(0, 65536, size=(256, 256), dtype=np.uint16),
        "empty": empty,
    }
    bucket_bytes = 512 * 1024
    meta = [(k, tuple(np.asarray(v, order="C").shape), str(np.asarray(v, order="C").dtype),
             int(np.asarray(v, order="C").nbytes)) for k, v in sorted(sample.items())]
    buckets, cur, cur_sz = [], [], 0
    for item in meta:
        if cur and cur_sz + item[3] > bucket_bytes:
            buckets.append((cur, cur_sz))
            cur, cur_sz = [], 0
        cur.append(item)
        cur_sz += item[3]
    if cur:
        buckets.append((cur, cur_sz))

    restored = {}
    for b_items, b_bytes in buckets:
        flat = np.empty(b_bytes, dtype=np.uint8)
        off = 0
        for k, shape, dt_str, nb in b_items:
            if nb > 0:
                flat[off:off + nb] = np.asarray(sample[k], order="C").reshape(-1).view(np.uint8)
                off += nb
        off = 0
        for k, shape, dt_str, nb in b_items:
            dt = np.dtype(dt_str)
            if nb == 0:
                restored[k] = np.empty(shape, dtype=dt)
            else:
                numel = int(np.prod(shape)) if len(shape) > 0 else 1
                restored[k] = np.frombuffer(flat, dtype=dt, count=numel, offset=off).reshape(shape).copy()
                off += nb

    for k, v in sample.items():
        assert restored[k].shape == v.shape and restored[k].dtype == v.dtype
        assert restored[k].tobytes() == v.tobytes()


def main():
    test_compress_full_python_sdk()
    test_lifecycle_delete_retain_compact_python()
    test_distributed_rank_store_offline()
    test_v4_ordsub_and_flat_bucket_packing()
    print("test_v3_features.py PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
