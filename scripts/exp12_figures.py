#!/usr/bin/env python3
"""Exp12 figures: space comparison, save/restore latency, shuffle ablation,
update-pattern matrix. All from real measured data in results/exp12/."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results" / "exp12"
F = R / "figures"
F.mkdir(parents=True, exist_ok=True)

ALGO_LABEL = {
    "B1_fullcopy": "B1 FullCopy", "B2_fullcopy_zstd": "B2 FC+Zstd",
    "B3_dedup": "B3 Dedup", "B4_xor_zstd": "B4 XOR+Zstd",
    "B5_adaptive": "B5 Adaptive(no-shuf)", "B6_shuffle_zstd": "B6 Shuffle+Zstd",
    "B6b_sub_shuffle_zstd": "B6b OrdSub+Zstd",
    "B7_adaptive_v2": "B7 Adaptive v2", "B8_v3_full_compress": "B8 v3 FullComp",
    "B9_v4_ordsub_fullcomp": "B9 v4 OrdSub+FC",
    "LORA_BASE_ONCE": "BaseOnce+Adapter",
}

def load_space():
    rows = []
    for f in sorted(R.glob("raw/space_*.jsonl")):
        for l in open(f):
            rows.append(json.loads(l))
    return rows

def fig_space():
    rows = load_space()
    # average saving% per (mode-family, algo) across seeds
    agg = {}
    for r in rows:
        fam = "Full FT" if r["trace"].startswith("full") else "LoRA"
        if r["algo"] == "LORA_BASE_ONCE" and fam != "LoRA":
            continue
        agg.setdefault((fam, r["algo"]), []).append(r["saving_pct"])
    fams = ["Full FT", "LoRA"]
    candidate_algos = [
        "B1_fullcopy", "B2_fullcopy_zstd", "B3_dedup", "B4_xor_zstd",
        "B5_adaptive", "B6_shuffle_zstd", "B6b_sub_shuffle_zstd",
        "B7_adaptive_v2", "B8_v3_full_compress", "B9_v4_ordsub_fullcomp",
        "LORA_BASE_ONCE",
    ]
    algos = [a for a in candidate_algos if any((fam, a) in agg for fam in fams)]
    n_full_seeds = len({r["trace"] for r in rows if r["trace"].startswith("full")})
    n_lora_seeds = len({r["trace"] for r in rows if r["trace"].startswith("lora")})
    fig, ax = plt.subplots(figsize=(10, 5))
    w = 0.35
    xs = np.arange(len(algos))
    colors = {"Full FT": "#4292c6", "LoRA": "#fdae6b"}
    for fi, fam in enumerate(fams):
        vals, errs = [], []
        for a in algos:
            v = agg.get((fam, a))
            vals.append(np.mean(v) if v else 0)
            errs.append(np.std(v) if v and len(v) > 1 else 0)
        ax.bar(xs + fi * w - w / 2, vals, w, yerr=errs, capsize=3,
               label=fam, color=colors[fam])
    ax.set_xticks(xs)
    ax.set_xticklabels([ALGO_LABEL.get(a, a) for a in algos], rotation=25,
                       ha="right", fontsize=8)
    ax.set_ylabel("storage saving vs logical (%)")
    ax.set_title(f"Exp12-A Space: B1-B8 + base-once (mean±std across seeds;\n"
                 f"Full n={n_full_seeds} seeds, LoRA n={n_lora_seeds} seeds, 20 versions each)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(F / "exp12_space.png", dpi=150)
    plt.close(fig)

def fig_latency():
    # lora speed (3 reps) + full from space-stage timings (1 pass)
    speed = {}
    for l in open(R / "csv" / "speed_lora_s17.jsonl"):
        d = json.loads(l)
        speed[d["algo"]] = d
    full = {}
    for l in open(R / "raw" / "space_full_s17.jsonl"):
        d = json.loads(l)
        full[d["algo"]] = d
    algos = [a for a in ALGO_LABEL if a in speed and a != "LORA_BASE_ONCE"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    xs = np.arange(len(algos))
    # save: later-version mean (use true per-version save_wall_ms when timings file exists)
    lora_save = [speed[a]["later_save_mean_ms_p50"] / 1000 for a in algos]
    full_save = []
    for a in algos:
        tf = R / "raw" / f"timings_full_s17_{a}.jsonl"
        if tf.exists():
            trows = [json.loads(l) for l in open(tf)]
            later = [r["save_wall_ms"] for r in trows if r.get("version", 0) >= 1]
            full_save.append(np.mean(later) / 1000 if later else full[a]["elapsed_s"] / 20)
        else:
            full_save.append(full[a]["elapsed_s"] / 20)
    axes[0].bar(xs - 0.2, full_save, 0.4, label="Full FT (1 pass)", color="#4292c6")
    axes[1].bar(xs - 0.2, [full[a]["restore_latest_ms"] / 1000 for a in algos],
                0.4, label="Full FT (1 pass)", color="#4292c6")
    axes[0].bar(xs + 0.2, lora_save, 0.4, label="LoRA (P50 of 3)", color="#fdae6b")
    axes[1].bar(xs + 0.2, [speed[a]["restore_latest_ms_p50"] / 1000 for a in algos],
                0.4, label="LoRA (P50 of 3)", color="#fdae6b")
    for ax, ttl in zip(axes, ["later-version save (s)", "restore latest (s)"]):
        ax.set_xticks(xs)
        ax.set_xticklabels([ALGO_LABEL[a] for a in algos], rotation=25,
                           ha="right", fontsize=8)
        ax.set_title(ttl)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Exp12-B Latency (shared disk ~70 MB/s; sync mode, 8 encode threads)")
    fig.tight_layout()
    fig.savefig(F / "exp12_latency.png", dpi=150)
    plt.close(fig)

def fig_ablation():
    rows = [r for r in load_space() if r["trace"] == "full_s17"]
    by = {r["algo"]: r for r in rows}
    stages = [("B3_dedup", "Dedup"), ("B4_xor_zstd", "+XOR+Zstd"),
              ("B5_adaptive", "Adaptive"), ("B6_shuffle_zstd", "+Shuffle")]
    vals = [by[a]["saving_pct"] for a, _ in stages]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar([lbl for _, lbl in stages], vals,
                  color=["#9ecae1", "#6baed6", "#4292c6", "#08519c"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%",
                ha="center", fontsize=10)
    ax.set_ylabel("storage saving (%)")
    ax.set_title("Exp12-C Ablation (full_s17): incremental contribution of\n"
                 "XOR, adaptive selection, and byte-plane shuffle")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(F / "exp12_ablation.png", dpi=150)
    plt.close(fig)

def fig_modes():
    rows = [json.loads(l) for l in open(R / "csv" / "modes.jsonl")]
    by = {}
    for r in rows:
        by[(r["pattern"], r["algo"])] = r
    patterns = ["static", "sparse1", "lowdrift", "dense", "random"]
    algos = ["B3_dedup", "B5_adaptive", "B6_shuffle_zstd"]
    mat = np.zeros((len(patterns), len(algos)))
    for i, p in enumerate(patterns):
        for j, a in enumerate(algos):
            mat[i, j] = by.get((p, a), {}).get("saving_pct", 0)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(len(algos)))
    ax.set_xticklabels([ALGO_LABEL[a] for a in algos], rotation=20, ha="right")
    ax.set_yticks(range(len(patterns)))
    ax.set_yticklabels(patterns)
    for i in range(len(patterns)):
        for j in range(len(algos)):
            ax.text(j, i, f"{mat[i,j]:.1f}%", ha="center", va="center",
                    fontsize=9, color="black" if mat[i, j] < 60 else "white")
    fig.colorbar(im, label="saving (%)")
    ax.set_title("Exp12-D Update-pattern matrix (full_s17 base, 6 versions,\n"
                 "3 algos): dedup alone collapses on scattered updates")
    fig.tight_layout()
    fig.savefig(F / "exp12_modes.png", dpi=150)
    plt.close(fig)

if __name__ == "__main__":
    fig_space()
    fig_latency()
    fig_ablation()
    fig_modes()
    print("figures:", sorted(p.name for p in F.glob("*.png")))
