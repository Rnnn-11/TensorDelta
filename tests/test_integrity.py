"""tests/test_integrity.py — Python-level integrity checks:
restore determinism, wrong-version detection, corrupted-store rejection.
"""
import os
import shutil
import tempfile
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import numpy as np
from tensordelta import Store, TensorDeltaError

ROOT = Path(__file__).resolve().parent.parent / "data" / "td_py_integrity"


def test_first_checkpoint_crash_and_retry():
    with tempfile.TemporaryDirectory() as root:
        a = np.arange(128, dtype=np.uint8)
        pid = os.fork()
        if pid == 0:
            os.environ["TD_CRASH_BEFORE_RENAME"] = "1"
            with Store(root) as store:
                store.save_tensors({"a": a}, "interrupted")
            os._exit(0)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 137
        with Store(root) as store:
            assert not store.list_checkpoints()
            cid = store.save_tensors({"a": a}, "retry")
        with Store(root) as store:
            np.testing.assert_array_equal(store.load_tensors(cid)["a"], a)


def test_failed_commit_and_exclusive_lock():
    with tempfile.TemporaryDirectory() as root:
        a = np.arange(128, dtype=np.uint8)
        b = a + 1
        with Store(root) as store:
            try:
                Store(root)
                raise AssertionError("second store must fail")
            except TensorDeltaError as exc:
                assert "exclusive store lock" in str(exc)

            pid = os.fork()
            if pid == 0:
                try:
                    Store(root)
                except TensorDeltaError as exc:
                    os._exit(0 if "exclusive store lock" in str(exc) else 1)
                os._exit(2)
            _, status = os.waitpid(pid, 0)
            assert os.waitstatus_to_exitcode(status) == 0

            assert store.save_tensors({"a": a}, "committed") == 1
            blocked_tmp = Path(root) / "manifest.bin.tmp"
            blocked_tmp.mkdir()
            try:
                store.save_tensors({"a": b}, "failed")
                raise AssertionError("blocked commit must fail")
            except TensorDeltaError as exc:
                assert "cannot create" in str(exc)
            assert [cp["name"] for cp in store.list_checkpoints()] == ["committed"]
            blocked_tmp.rmdir()
            # Retry the exact same bytes to exercise the rollback of dedup state.
            assert store.save_tensors({"a": b}, "retried") == 2
        with Store(root) as store:
            assert [cp["name"] for cp in store.list_checkpoints()] == ["committed", "retried"]
            np.testing.assert_array_equal(store.load_tensors(1)["a"], a)
            np.testing.assert_array_equal(store.load_tensors(2)["a"], b)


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

    test_first_checkpoint_crash_and_retry()
    test_failed_commit_and_exclusive_lock()
    print("test_integrity.py PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
