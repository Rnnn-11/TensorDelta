#!/usr/bin/env python3
"""exp12_trace.py — Exp 12 input generation: fixed checkpoint traces.

Single-GPU deterministic training of GPT-2 Small on wikitext-2 (same pinned
artifacts/config family as bench_gpt2_small_ddp) producing N checkpoint
versions as canonical state dicts:

  traces/<mode>_s<seed>/step{NN:02d}.pt   (model::/opt::/meta:: named arrays)
  traces/<mode>_s<seed>/trace_meta.json   (config + per-file sha256)

Full FT: all parameters + AdamW. LoRA: PEFT adapters + their AdamW (frozen
base recorded once in trace_meta for the base-once baseline).
Storage study only - traces are the INPUT; correctness of continuation is
out of scope here (that is Exp 11's subject).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))
sys.path.insert(0, str(REPO / "python"))

from bench_gpt2_small_ddp import (  # noqa: E402
    LR, build_model, load_blocks, make_optimizer, lr_at,
)

TRACE_ROOT = REPO / "data" / "exp12" / "traces"


def canonical_state(model, opt, mode: str, step0: int) -> dict[str, np.ndarray]:
    state: dict[str, np.ndarray] = {}
    for name, t in model.state_dict().items():
        state[f"model::{name}"] = t.detach().cpu().numpy().copy()
    names = [n for n, _ in model.named_parameters()]
    for pid, pstate in opt.state_dict()["state"].items():
        for k, v in pstate.items():
            if torch.is_tensor(v):
                state[f"opt::{names[pid]}::{k}"] = v.detach().cpu().numpy().copy()
            else:
                state[f"opt::{names[pid]}::{k}"] = np.asarray(v, dtype=np.float64)
    state["meta::step"] = np.asarray([step0], dtype=np.int64)
    state["meta::lr"] = np.asarray([lr_at(step0, mode)], dtype=np.float64)
    state["meta::mode"] = np.frombuffer(mode.encode(), dtype=np.uint8).copy()
    return state


def gen_trace(mode: str, seed: int, updates: int, every: int, device):
    out = TRACE_ROOT / f"{mode}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    import random as _r
    _r.seed(seed)

    model = build_model(mode, device)
    opt = make_optimizer(model, mode)
    train_blocks, _ = load_blocks()

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(train_blocks), generator=g).numpy()
    pos = 0
    files = {}
    n_versions = updates // every
    t0 = time.time()
    for step0 in range(updates):
        lr = lr_at(step0, mode)
        for group in opt.param_groups:
            group["lr"] = lr
        idxs = perm[pos:pos + 16]          # global batch: 16 x 256 tokens
        pos += 16
        # micro-batch 8 x 2 accumulation: halves the fp32 logits spike
        # (16 x 256 x 50257 x 4B ~ 822 MiB) on shared GPUs
        tot_loss = 0.0
        for mb in range(2):
            chunk = idxs[mb * 8:(mb + 1) * 8]
            blk = torch.from_numpy(train_blocks[chunk]).to(device).long()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_ = model(input_ids=blk, labels=blk)
            (out_.loss / 2).backward()
            tot_loss += out_.loss.item() / 2
        out_loss_val = tot_loss
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (step0 + 1) % every == 0:
            st = canonical_state(model, opt, mode, step0 + 1)
            p = out / f"step{(step0 + 1) // every:02d}.pt"
            torch.save({k: torch.from_numpy(v) for k, v in st.items()}, p)
            files[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
            print(f"  step {step0+1}/{updates} loss={out_loss_val:.4f} "
                  f"-> {p.name} ({time.time()-t0:.0f}s)")
    meta = {
        "mode": mode, "seed": seed, "updates": updates, "every": every,
        "versions": n_versions, "files_sha256": files,
        "model_rev": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
        "data_rev": "b08601e04326c79dfdd32d625aee71d232d685c3",
        "batch": "16x256 single-GPU", "precision": "fp32 params+AdamW, bf16 autocast",
    }
    (out / "trace_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"trace done: {out} ({n_versions} versions)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "lora"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--updates", type=int, default=100)
    ap.add_argument("--every", type=int, default=5)
    args = ap.parse_args()
    gen_trace(args.mode, args.seed, args.updates, args.every,
              torch.device("cuda"))


if __name__ == "__main__":
    main()
