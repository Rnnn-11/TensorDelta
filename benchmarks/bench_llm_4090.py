"""bench_llm_4090.py - Real Transformer/LLM training checkpoint benchmark on GPU.

Evaluates TensorDelta v2 against industry baselines (torch.save, safetensors,
torch.save+zstd, dedup-only, XOR+Zstd without shuffle, TensorDelta v2 sync,
and TensorDelta v2 GPU-Pinned Async) on real PyTorch Transformer training:

  Scenario A (full_bf16): BF16 Decoder-Only Transformer full-parameter
                          fine-tuning + AdamW optimizer states.
  Scenario B (lora_bf16): Frozen BF16 Transformer backbone + rank-16 LoRA
                          adapters + AdamW optimizer states.

All capacities are strictly computed in binary MiB (1024^2 bytes).
All temporary artifacts stay under <repo>/data/ (e.g. /data5/...), never '/'.
Every mode's LAST checkpoint is verified by per-tensor torch.equal (exact value and shape match; the all-versions byte-exact sweep lives in the C++ suites).

Usage:
  python3 -I benchmarks/bench_llm_4090.py [--size small|medium] [--scenario all|full_bf16|lora_bf16] [--quick] [--cpu]
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensordelta import Store
from tensordelta.torch_adapter import (
    PinnedHostPool,
    load_training_state,
    save_training_state,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "data" / "td_exp_llm_4090"
RESULTS_CSV = ROOT / "results" / "exp_llm_4090.csv"
MIB = float(1024 * 1024)


class LoRALinear(nn.Module):
    """Linear layer with optional frozen backbone + trainable rank-r LoRA adapter."""

    def __init__(self, in_features, out_features, r=0, alpha=16.0):
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=False)
        self.r = r
        self.scale = alpha / r if r > 0 else 0.0
        if r > 0:
            self.base.weight.requires_grad_(False)
            self.lora_A = nn.Parameter(torch.randn(r, in_features) * 0.02)
            self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        else:
            self.lora_A = None
            self.lora_B = None

    def forward(self, x):
        out = self.base(x)
        if self.r > 0:
            out = out + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        return out


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, lora_r=0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = LoRALinear(d_model, 3 * d_model, r=lora_r)
        self.proj = LoRALinear(d_model, d_model, r=lora_r)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)
        if lora_r > 0:
            for m in (self.ln1, self.ln2, self.fc1, self.fc2):
                for p in m.parameters():
                    p.requires_grad_(False)

    def forward(self, x):
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(attn)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class DecoderLM(nn.Module):
    """Standard Pre-Norm Decoder-Only Transformer (GPT/Llama-style)."""

    def __init__(self, vocab_size, d_model, n_layers, n_heads, d_ff, max_seq=256, lora_r=0):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, lora_r=lora_r) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if lora_r > 0:
            for m in (self.tok_emb, self.pos_emb, self.ln_f, self.lm_head):
                for p in m.parameters():
                    p.requires_grad_(False)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.ln_f(x))


def dir_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            total += os.path.getsize(os.path.join(root, fn))
    return total


def fsync_file(path: Path):
    with open(path, "rb") as f:
        os.fsync(f.fileno())


def state_logical_bytes(model, optimizer) -> int:
    total = 0
    for v in model.state_dict().values():
        if torch.is_tensor(v):
            total += v.numel() * v.element_size()
    if optimizer is not None:
        for pstate in optimizer.state_dict()["state"].values():
            for sval in pstate.values():
                if torch.is_tensor(sval):
                    total += sval.numel() * sval.element_size()
    return total


def clone_state_cpu(model, optimizer):
    m_snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if torch.is_tensor(v)}
    o_snap = {}
    if optimizer is not None:
        for pid, ps in optimizer.state_dict()["state"].items():
            o_snap[pid] = {
                sk: sv.detach().cpu().clone()
                for sk, sv in ps.items()
                if torch.is_tensor(sv)
            }
    return m_snap, o_snap


def verify_state_exact(model, optimizer, snap) -> bool:
    m_snap, o_snap = snap
    cur_m = model.state_dict()
    for k, ref in m_snap.items():
        if not torch.equal(cur_m[k].detach().cpu(), ref):
            return False
    if optimizer is not None:
        cur_o = optimizer.state_dict()["state"]
        for pid, ps in o_snap.items():
            if pid not in cur_o:
                return False
            for sk, ref in ps.items():
                if not torch.equal(cur_o[pid][sk].detach().cpu(), ref):
                    return False
    return True


def build_model_and_opt(size, scenario, device):
    torch.manual_seed(42)
    if size == "quick":
        cfg = dict(vocab_size=4096, d_model=256, n_layers=4, n_heads=4, d_ff=1024)
    elif size == "medium":
        cfg = dict(vocab_size=32000, d_model=1024, n_layers=24, n_heads=16, d_ff=4096)
    else:  # small (134.32M params with untied lm_head, GPT-2 Small scale)
        cfg = dict(vocab_size=32000, d_model=768, n_layers=12, n_heads=12, d_ff=3072)

    lora_r = 16 if scenario == "lora_bf16" else 0
    model = DecoderLM(**cfg, lora_r=lora_r).to(device=device, dtype=torch.bfloat16)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=0.01)
    return model, opt, cfg["vocab_size"]


def run_training_step(model, opt, vocab_size, device, step_idx, batch=4, seq_len=64):
    gen = torch.Generator(device="cpu").manual_seed(1000 + step_idx)
    idx = torch.randint(0, vocab_size, (batch, seq_len), generator=gen).to(device)
    targets = torch.randint(0, vocab_size, (batch, seq_len), generator=gen).to(device)
    opt.zero_grad(set_to_none=True)
    logits = model(idx)
    loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))
    loss.backward()
    opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return float(loss.item())


def run_baseline(mode, scenario, size, device, num_ckpts, steps_per_ckpt, threads):
    work_dir = DATA_ROOT / f"{scenario}_{mode}"
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    has_safetensors = False
    if mode == "safetensors":
        try:
            from safetensors.torch import load_file as st_load, save_file as st_save
            has_safetensors = True
        except ImportError:
            print(f"[SKIP] {scenario}/{mode}: safetensors not installed")
            return None

    has_zstd_cli = shutil.which("zstd") is not None
    if mode == "torch_save_zstd" and not has_zstd_cli:
        print(f"[SKIP] {scenario}/{mode}: zstd CLI not found")
        return None

    model, opt, vocab_size = build_model_and_opt(size, scenario, device)
    # Warm up optimizer state so step 0 already has realistic AdamW buffers
    run_training_step(model, opt, vocab_size, device, 0)

    logical_total_bytes = 0
    save_wall_ms = []
    stall_ms = []
    last_snap = None
    last_name = None
    last_cid = None

    td_kwargs = dict(block_size=1 << 20, encode_threads=threads, restore_threads=threads)
    store = None
    pinned_pool = PinnedHostPool() if mode == "td_v2_async" else None
    copy_stream = torch.cuda.Stream() if (mode == "td_v2_async" and device.type == "cuda") else None
    prev_async_job = None

    if mode == "td_dedup":
        store = Store(work_dir, enable_delta=False, enable_shuffle=False, **td_kwargs)
    elif mode == "td_xor_zstd":
        store = Store(work_dir, enable_delta=True, enable_shuffle=False, predict_mode=False, **td_kwargs)
    elif mode == "td_v2_sync":
        # v2 baseline: forced XOR+Shuffle+Zstd (or adaptive without compress_full)
        store = Store(work_dir, enable_delta=True, enable_shuffle=True, predict_mode=True,
                      force_strategy=5, compress_full=False, **td_kwargs)
    elif mode == "td_v2_async":
        store = Store(work_dir, enable_delta=True, enable_shuffle=True, predict_mode=True,
                      force_strategy=5, compress_full=False, async_queue_depth=2, **td_kwargs)
    elif mode == "td_v4_sync":
        # v4: IEEE-754 OrdSub+ZigZag+Shuffle+Zstd + Full rotl1 compression + 4MiB write coalescing
        store = Store(work_dir, enable_delta=True, enable_shuffle=True, predict_mode=True,
                      compress_full=True, **td_kwargs)

    step_counter = 1
    try:
        for ci in range(num_ckpts):
            if ci > 0:
                for _ in range(steps_per_ckpt):
                    run_training_step(model, opt, vocab_size, device, step_counter)
                    step_counter += 1

            ckpt_name = f"ckpt_{ci:03d}"
            logical_total_bytes += state_logical_bytes(model, opt)
            if ci == num_ckpts - 1:
                last_snap = clone_state_cpu(model, opt)
                last_name = ckpt_name

            t0 = time.perf_counter()
            if mode == "torch_save":
                p = work_dir / f"{ckpt_name}.pt"
                torch.save({"model": model.state_dict(), "optimizer": opt.state_dict()}, p)
                fsync_file(p)
                dt = (time.perf_counter() - t0) * 1000.0
                save_wall_ms.append(dt)
                stall_ms.append(dt)
            elif mode == "torch_save_zstd":
                p = work_dir / f"{ckpt_name}.pt"
                pz = work_dir / f"{ckpt_name}.pt.zst"
                torch.save({"model": model.state_dict(), "optimizer": opt.state_dict()}, p)
                subprocess.run(["zstd", "-3", "-q", "-f", "--rm", str(p), "-o", str(pz)], check=True)
                fsync_file(pz)
                dt = (time.perf_counter() - t0) * 1000.0
                save_wall_ms.append(dt)
                stall_ms.append(dt)
            elif mode == "safetensors":
                p = work_dir / f"{ckpt_name}.safetensors"
                flat = {}
                for k, v in model.state_dict().items():
                    if torch.is_tensor(v):
                        flat[f"m::{k}"] = v.detach().cpu().contiguous()
                for pid, ps in opt.state_dict()["state"].items():
                    for sk, sv in ps.items():
                        if torch.is_tensor(sv):
                            flat[f"o::{pid}::{sk}"] = sv.detach().cpu().contiguous()
                st_save(flat, str(p))
                fsync_file(p)
                dt = (time.perf_counter() - t0) * 1000.0
                save_wall_ms.append(dt)
                stall_ms.append(dt)
            elif mode == "td_v2_async":
                # Wait for previous in-flight checkpoint (if still persisting after
                # overlapping with `steps_per_ckpt` training steps) before staging next.
                wait_prev_ms = 0.0
                if prev_async_job is not None:
                    tw0 = time.perf_counter()
                    last_cid = store.await_checkpoint(prev_async_job[0])
                    wait_prev_ms = (time.perf_counter() - tw0) * 1000.0
                    save_wall_ms.append(prev_async_job[1] + wait_prev_ms)
                    prev_async_job = None
                ts0 = time.perf_counter()
                job_seq, _c_stage_ms = save_training_state(
                    store, model, opt, ckpt_name,
                    async_mode=True, pinned_pool=pinned_pool, copy_stream=copy_stream,
                )
                stage_total_ms = (time.perf_counter() - ts0) * 1000.0
                stall_ms.append(stage_total_ms + wait_prev_ms)
                prev_async_job = (job_seq, stage_total_ms)
            else:
                last_cid = save_training_state(store, model, opt, ckpt_name, async_mode=False)
                dt = (time.perf_counter() - t0) * 1000.0
                save_wall_ms.append(dt)
                stall_ms.append(dt)

        if mode == "td_v2_async" and prev_async_job is not None:
            tw0 = time.perf_counter()
            last_cid = store.await_checkpoint(prev_async_job[0])
            save_wall_ms.append(prev_async_job[1] + (time.perf_counter() - tw0) * 1000.0)
    finally:
        if store is not None:
            store.close()

    stored_bytes = dir_bytes(work_dir)

    # --- Cold restore & per-tensor torch.equal verification (last ckpt) ---
    # Corrupt current model & optimizer in-place to prove cold restore really recovers bytes.
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    t_res0 = time.perf_counter()
    if mode == "torch_save":
        obj = torch.load(work_dir / f"{last_name}.pt", map_location=device, weights_only=False)
        model.load_state_dict(obj["model"])
        opt.load_state_dict(obj["optimizer"])
        verified = verify_state_exact(model, opt, last_snap)
    elif mode == "torch_save_zstd":
        pz = work_dir / f"{last_name}.pt.zst"
        ptmp = work_dir / f"{last_name}.restore.pt"
        subprocess.run(["zstd", "-d", "-q", "-f", str(pz), "-o", str(ptmp)], check=True)
        obj = torch.load(ptmp, map_location=device, weights_only=False)
        ptmp.unlink(missing_ok=True)
        model.load_state_dict(obj["model"])
        opt.load_state_dict(obj["optimizer"])
        verified = verify_state_exact(model, opt, last_snap)
    elif mode == "safetensors":
        loaded = st_load(str(work_dir / f"{last_name}.safetensors"))
        m_snap, o_snap = last_snap
        verified = all(torch.equal(loaded[f"m::{k}"], ref) for k, ref in m_snap.items()) and all(
            torch.equal(loaded[f"o::{pid}::{sk}"], ref)
            for pid, ps in o_snap.items()
            for sk, ref in ps.items()
        )
    else:
        # Open a brand-new Store to force true cold disk restore (empty base_cache_).
        with Store(work_dir, enable_delta=(mode != "td_dedup"), **td_kwargs) as cold_store:
            load_training_state(cold_store, model, opt, last_cid)
        verified = verify_state_exact(model, opt, last_snap)
    restore_ms = (time.perf_counter() - t_res0) * 1000.0

    shutil.rmtree(work_dir, ignore_errors=True)
    if not verified:
        raise RuntimeError(f"BYTE-EXACT verification FAILED for {scenario}/{mode}!")

    inc_saves = save_wall_ms[1:] if len(save_wall_ms) > 1 else save_wall_ms
    inc_stalls = stall_ms[1:] if len(stall_ms) > 1 else stall_ms
    row = {
        "scenario": scenario,
        "size": size,
        "mode": mode,
        "num_ckpts": num_ckpts,
        "logical_mib": round(logical_total_bytes / MIB, 2),
        "stored_mib": round(stored_bytes / MIB, 2),
        "ratio_pct": round(100.0 * stored_bytes / logical_total_bytes, 2),
        "mean_save_ms": round(sum(inc_saves) / len(inc_saves), 2),
        "mean_stall_ms": round(sum(inc_stalls) / len(inc_stalls), 2),
        "cold_restore_ms": round(restore_ms, 2),
        "verify": "BYTE-EXACT",
    }
    print(
        f"[{scenario:9s} | {mode:15s}] stored={row['stored_mib']:8.1f}/{row['logical_mib']:8.1f} MiB "
        f"({row['ratio_pct']:5.1f}%) | save={row['mean_save_ms']:7.1f} ms | "
        f"stall={row['mean_stall_ms']:7.1f} ms | restore={row['cold_restore_ms']:7.1f} ms | OK"
    )
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=["quick", "small", "medium"], default="small")
    ap.add_argument("--scenario", choices=["all", "full_bf16", "lora_bf16"], default="all")
    ap.add_argument("--ckpts", type=int, default=6)
    ap.add_argument("--steps-per-ckpt", type=int, default=5)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--modes", nargs="+", default=None,
                    help="subset of modes to run (e.g. td_v2_sync td_v4_sync)")
    ap.add_argument("--out", default=None, help="optional output CSV path")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.size = "quick"
        args.ckpts = 4
        args.steps_per_ckpt = 2

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda:0")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device: {device} ({dev_name}) | size={args.size} | ckpts={args.ckpts} | threads={args.threads}")

    scenarios = ["full_bf16", "lora_bf16"] if args.scenario == "all" else [args.scenario]
    default_modes = [
        "torch_save",
        "safetensors",
        "torch_save_zstd",
        "td_dedup",
        "td_xor_zstd",
        "td_v2_sync",
        "td_v2_async",
        "td_v4_sync",
    ]
    modes = args.modes if args.modes else default_modes
    out_csv = Path(args.out) if args.out else RESULTS_CSV

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for sc in scenarios:
        for m in modes:
            row = run_baseline(m, sc, args.size, device, args.ckpts, args.steps_per_ckpt, args.threads)
            if row is not None:
                rows.append(row)

    fieldnames = [
        "scenario", "size", "mode", "num_ckpts", "logical_mib", "stored_mib",
        "ratio_pct", "mean_save_ms", "mean_stall_ms", "cold_restore_ms", "verify",
    ]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved results to {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
