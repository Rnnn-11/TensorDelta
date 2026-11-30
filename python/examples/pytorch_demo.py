"""Phase 4 demo: train a small PyTorch model, save checkpoints to TensorDelta
after every few steps, restore an earlier version, verify parameters.

Run from the project root:
    python3 python/examples/pytorch_demo.py
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import torch
import torch.nn as nn

from tensordelta import Store


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
        )

    def forward(self, x):
        return self.net(x)


def main():
    store_root = ROOT / "data" / "td_pytorch_demo"
    shutil.rmtree(store_root, ignore_errors=True)
    torch.manual_seed(0)

    model = TinyNet()
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    with Store(str(store_root), block_size=64 * 1024) as store:
        # snapshot the initial weights
        snapshot0 = {k: v.clone() for k, v in model.state_dict().items()}
        store.save_checkpoint(model, "step_0")

        print("training (5 steps, checkpoint every 2)...")
        for step in range(1, 6):
            x = torch.randn(32, 128)
            y = torch.randn(32, 64)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 2 == 0:
                cid = store.save_checkpoint(model, f"step_{step}")
                print(f"  step {step}: loss={loss.item():.4f} -> checkpoint id={cid}")

        cps = store.list_checkpoints()
        print("checkpoints:", [(c["id"], c["name"]) for c in cps])

        # restore step_0 into the (now trained) model, verify byte-exact
        store.load_checkpoint(model, "step_0")
        cur = model.state_dict()
        for k, v in snapshot0.items():
            assert torch.equal(cur[k], v), f"restore mismatch for {k}"
        print("restore of step_0: parameters byte-identical to pre-training snapshot ✓")

        # restore latest and continue
        store.load_checkpoint(model, cps[-1]["name"])
        print(f"restored latest checkpoint '{cps[-1]['name']}' — OK")

    print("pytorch_demo PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
