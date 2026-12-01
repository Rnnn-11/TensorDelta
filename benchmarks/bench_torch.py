"""bench_torch.py - Experiment 6: real PyTorch training checkpoints.

Trains a small conv net (~11M params) on synthetic data with a real optimizer
and saves a checkpoint every K steps via the TensorDelta Python SDK. Reports
per-save latency, stored size on disk, and savings vs a full-copy baseline.
Every version is restored into the model and verified against a snapshot.

Usage: python3 -I benchmarks/bench_torch.py [--quick]
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import numpy as np
import torch
import torch.nn as nn

from tensordelta import Store

ROOT = Path(__file__).resolve().parent.parent
STORE = ROOT / "data" / "td_exp_torch"


class ConvNet(nn.Module):
    """~11.2M params: realistic mixed conv/fc layout with BN."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1, stride=2), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1, stride=2), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 16 * 16, 512), nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (16, 16))
        return self.head(x)


def store_bytes(path: Path) -> int:
    out = subprocess.run(["du", "-sb", str(path)], capture_output=True, text=True)
    return int(out.stdout.split()[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--no-shuffle", action="store_true")
    args = ap.parse_args()

    steps = 8 if args.quick else 20
    every = 2
    batch = 8 if args.quick else 16

    shutil.rmtree(STORE, ignore_errors=True)
    torch.manual_seed(0)
    np.random.seed(0)

    model = ConvNet()
    n_params = sum(p.numel() for p in model.parameters())
    per_ckpt_bytes = sum(
        v.numel() * v.element_size()
        for v in model.state_dict().values()
        if torch.is_tensor(v)
    )
    logical_mib = per_ckpt_bytes / (1024 * 1024)
    print(f"model: {n_params/1e6:.2f}M params ({logical_mib:.2f} MiB state_dict, threads={args.threads}, shuffle={not args.no_shuffle})")
    opt = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss()

    snapshots = {}
    rows = []
    with Store(
        str(STORE),
        block_size=1 << 20,
        enable_shuffle=(not args.no_shuffle),
        encode_threads=args.threads,
        restore_threads=args.threads,
    ) as store:
        t0 = time.perf_counter()
        cid = store.save_checkpoint(model, "init")
        dt_init = time.perf_counter() - t0
        snapshots[cid] = {k: v.clone() for k, v in model.state_dict().items()}
        rows.append(("init", cid, dt_init, 0))

        for step in range(1, steps + 1):
            x = torch.randn(batch, 3, 64, 64)
            y = torch.randint(0, 10, (batch,))
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % every == 0 or step == steps:
                t0 = time.perf_counter()
                cid = store.save_checkpoint(model, f"step_{step:03d}")
                dt = time.perf_counter() - t0
                snapshots[cid] = {k: v.clone() for k, v in model.state_dict().items()}
                rows.append((f"step_{step:03d}", cid, dt, loss.item()))

        stored = store_bytes(STORE)
        print("\nper-checkpoint:")
        print("name,save_s,loss")
        for name, cid, dt, loss in rows:
            print(f"{name},{dt:.4f},{loss:.4f}")

        logical_total_bytes = per_ckpt_bytes * len(rows)
        logical_total_mib = logical_total_bytes / (1024 * 1024)
        print(f"\nspace: {len(rows)} checkpoints x {logical_mib:.2f} MiB = "
              f"{logical_total_mib:.1f} MiB logical; store on disk = {stored/2**20:.1f} MiB "
              f"({100.0*stored/logical_total_bytes:.1f}% of logical)")

        # verify every version byte-exact
        print("\nverify:")
        ok_all = True
        for name, cid, _, _ in rows:
            snap = snapshots[cid]
            store.load_checkpoint(model, cid)
            cur = model.state_dict()
            ok = all(torch.equal(cur[k], snap[k]) for k in snap)
            print(f"  {name}: {'BYTE-EXACT' if ok else 'MISMATCH'}")
            ok_all &= ok
        if not ok_all:
            print("VERIFICATION FAILED")
            return 1
    print("bench_torch PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
