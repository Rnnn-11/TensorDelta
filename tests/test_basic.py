"""tests/test_basic.py — Python SDK smoke + correctness (numpy path)."""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import numpy as np
from tensordelta import Store, TensorDeltaError

ROOT = Path(__file__).resolve().parent.parent / "data" / "td_py_basic"


def main():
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

    print("test_basic.py PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
