"""tests/test_integrity.py — Python-level integrity checks:
restore determinism, wrong-version detection, corrupted-store rejection.
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import numpy as np
from tensordelta import Store, TensorDeltaError

ROOT = Path(__file__).resolve().parent.parent / "data" / "td_py_integrity"


def main():
    shutil.rmtree(ROOT, ignore_errors=True)
    rng = np.random.default_rng(42)
    w0 = rng.standard_normal((512, 512)).astype(np.float32)

    with Store(ROOT, block_size=128 * 1024) as store:
        store.save_tensors({"w": w0}, "v0")
        w1 = w0.copy()
        w1[0, 0] = 123.456
        cid1 = store.save_tensors({"w": w1}, "v1")

        # restore determinism: loading twice yields identical bytes
        a = store.load_tensors(cid1)["w"]
        b = store.load_tensors(cid1)["w"]
        assert np.array_equal(a, b) and a.tobytes() == b.tobytes()

        # the restored version is the version we saved (not the previous one)
        assert float(a[0, 0]) == np.float32(123.456).item()
        assert np.array_equal(a, w1)

        # missing checkpoint must raise, not return garbage
        try:
            store.load_tensors(999)
            raise AssertionError("load_tensors(999) should have raised")
        except TensorDeltaError:
            pass

        # every checkpoint id in the store restores cleanly (full integrity sweep)
        for c in store.list_checkpoints():
            store.load_tensors(c["id"])

    # corrupt the manifest: opening the store must now fail loudly
    manifest = ROOT / "manifest.bin"
    data = bytearray(manifest.read_bytes())
    data[-3] ^= 0xFF
    manifest.write_bytes(bytes(data))
    try:
        Store(ROOT)
        raise AssertionError("corrupted manifest should have failed the store open")
    except TensorDeltaError:
        pass

    print("test_integrity.py PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
