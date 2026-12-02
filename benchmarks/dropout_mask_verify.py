#!/usr/bin/env python3
"""dropout_mask_verify.py — direct evidence that CUDA RNG state restore
reproduces dropout masks bit-for-bit ACROSS processes.

Round-8 review asked for the artifact behind the "dropout masks are
bit-identical after restore" claim (previously only inferred from bit-exact
continuation losses). This script provides it explicitly:

  capture  seed the CUDA default generator, run F.dropout on fixed GPT-2-like
           tensors, save the RNG state + mask digests to disk
  restore  in a NEW process: load the saved state, regenerate masks on the
           same inputs, verify every digest matches (positive control), and
           verify a different seed does NOT match (negative control)
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

OUT = Path(__file__).resolve().parents[1] / "data" / "gpt2_ddp" / "dropout_verify"


def masks(seed_state=None, fresh_seed=None):
    """Deterministic inputs -> dropout masks. Either restore a saved RNG
    state, seed freshly, or (default) seed 1234."""
    if seed_state is not None:
        torch.cuda.set_rng_state(torch.from_numpy(seed_state))
    elif fresh_seed is not None:
        torch.manual_seed(fresh_seed)
        torch.cuda.manual_seed_all(fresh_seed)
    else:
        torch.manual_seed(1234)
        torch.cuda.manual_seed_all(1234)
    dev = torch.device("cuda")
    out = []
    # GPT-2-small-like shapes: attn dropout on (B, heads, seq, seq), residual
    # dropout on (B, seq, d_model), embedding dropout on (B, seq, vocab-row).
    shapes = [(2, 12, 256, 256), (2, 256, 768), (2, 256, 3072)]
    for shp in shapes:
        x = torch.randn(shp, device=dev)
        m = F.dropout(x, p=0.1, training=True)
        out.append(hashlib.sha256(m.detach().cpu().numpy().tobytes()).hexdigest())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["capture", "restore"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.mode == "capture":
        torch.manual_seed(1234)
        torch.cuda.manual_seed_all(1234)
        # Save the PRE-draw state: the masks depend on two RNG consumptions
        # (randn for the input, then dropout). Restoring the post-draw state
        # would replay from an advanced stream and never reproduce them.
        state = torch.cuda.get_rng_state(torch.device("cuda")).numpy()
        digests = masks(seed_state=state)
        np.savez(OUT / "rng_state.npz", state=state)
        (OUT / "capture.json").write_text(json.dumps(
            {"digests": digests}, indent=2))
        print(json.dumps({"event": "captured", "digests": digests}, indent=2))
        return 0

    # restore, in a brand-new process
    state = np.load(OUT / "rng_state.npz")["state"]
    want = json.loads((OUT / "capture.json").read_text())["digests"]
    got = masks(seed_state=state)
    pos = got == want
    # negative control: a different seed must produce different masks
    neg = masks(fresh_seed=999)
    neg_differs = neg != want
    result = {
        "positive_control_masks_bit_identical": pos,
        "negative_control_masks_differ": neg_differs,
        "digests_restored": got,
        "digests_captured": want,
        "verdict": "PASS" if (pos and neg_differs) else "FAIL",
    }
    (OUT / "restore.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
