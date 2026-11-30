"""Generate experiment figures from results/*.csv into results/figures/.

Run after scripts/run_experiments.sh. All charts use the real measured CSVs —
nothing is estimated.
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent.parent / "results"
F = R / "figures"
F.mkdir(parents=True, exist_ok=True)


def load(name):
    with open(R / name) as f:
        rows = list(csv.DictReader(f))
    return rows


def num(rows, key):
    return [float(r[key]) for r in rows]


def summarize_mode(name):
    """Aggregate one exp12-style csv: totals across steps."""
    rows = load(name)
    logical = sum(float(r["logical_bytes"]) for r in rows)
    content = sum(float(r["content_bytes"]) for r in rows)
    delta = sum(float(r["delta_bytes"]) for r in rows)
    saves = num(rows, "save_ms")
    restores = num(rows, "restore_ms")
    return {
        "logical": logical,
        "stored": content + delta,
        "save_mean": sum(saves[1:]) / max(len(saves) - 1, 1),  # skip initial full save
        "restore_mean": sum(restores[1:]) / max(len(restores) - 1, 1),
        "ref": sum(int(float(r["blocks_ref"])) for r in rows),
        "delta": sum(int(float(r["blocks_delta"])) for r in rows),
        "full": sum(int(float(r["blocks_full"])) for r in rows),
    }


def fig_exp12():
    modes = ["fullcopy", "dedup", "zstd", "sparse", "sparsezstd", "adaptive", "adaptivep"]
    labels = {
        "fullcopy": "True full rewrite", "dedup": "Dedup only",
        "zstd": "XOR+Zstd", "sparse": "XOR+Sparse",
        "sparsezstd": "XOR+Sparse+Zstd", "adaptive": "Adaptive (ours)",
        "adaptivep": "Adaptive+Predict",
    }
    stats = {m: summarize_mode(f"exp12_{m}.csv") for m in modes}
    colors = ["#999", "#6baed6", "#74c476", "#fdae6b", "#e6550d", "#d94801"]

    # --- space ---
    fig, ax = plt.subplots(figsize=(7, 4))
    stored = [stats[m]["stored"] / 2**20 for m in modes]
    logical = stats["fullcopy"]["logical"] / 2**20
    bars = ax.bar([labels[m] for m in modes], stored, color=colors)
    ax.axhline(logical, color="k", ls="--", lw=1, label=f"logical total ({logical:.0f} MiB)")
    for b, v in zip(bars, stored):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("stored on disk (MiB)")
    ax.set_title("Experiment 1+2: space for 10 checkpoints (128 MiB workload)")
    ax.legend()
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(F / "exp12_space.png", dpi=150)
    plt.close(fig)

    # --- save latency ---
    fig, ax = plt.subplots(figsize=(7, 4))
    saves = [stats[m]["save_mean"] for m in modes]
    ax.bar([labels[m] for m in modes], saves, color=colors)
    ax.set_ylabel("mean save latency per step (ms, steps 1-9)")
    ax.set_title("Experiment 1+2: save latency")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(F / "exp12_save_ms.png", dpi=150)
    plt.close(fig)
    return stats


def fig_exp3():
    bss = ["256", "1024", "4096"]
    stats = {b: summarize_mode(f"exp3_bs{b}.csv") for b in bss}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = [f"{int(b)//1024} MiB" if int(b) >= 1024 else f"{b} KiB" for b in bss]
    stored = [stats[b]["stored"] / 2**20 for b in bss]
    delta = [stats[b]["delta"] / 2**20 for b in bss]
    bars = axes[0].bar(x, stored, color=["#6baed6", "#4292c6", "#08519c"])
    for b, v in zip(bars, stored):
        axes[0].text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
    axes[0].set_title("stored space")
    axes[0].set_ylabel("MiB")
    bars2 = axes[1].bar(x, delta, color="#e6550d")
    for b, v in zip(bars2, delta):
        axes[1].text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_title("delta payload bytes")
    axes[1].set_ylabel("MiB")
    fig.suptitle("Experiment 3: block size effect (adaptive, 128 MiB x 10 steps)")
    fig.tight_layout()
    fig.savefig(F / "exp3_blocksize.png", dpi=150)
    plt.close(fig)
    return stats


def fig_exp4():
    depths = ["1", "2", "5", "10"]
    stats = {d: summarize_mode(f"exp4_chain{d}.csv") for d in depths}
    fig, ax = plt.subplots(figsize=(7, 4))
    rs = [stats[d]["restore_mean"] for d in depths]
    ss = [stats[d]["save_mean"] for d in depths]
    ax.plot(depths, rs, "o-", color="#d94801", label="restore latency")
    ax.plot(depths, ss, "s--", color="#4292c6", label="save latency")
    ax.set_xlabel("max delta chain depth")
    ax.set_ylabel("mean latency per step (ms)")
    ax.set_title("Experiment 4: chain depth vs save/restore latency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(F / "exp4_chain.png", dpi=150)
    plt.close(fig)
    return stats


def fig_exp5():
    fig, ax = plt.subplots(figsize=(7, 4))
    modes = ["sync", "async", "pipeline"]
    means_train, means_durable = [], []
    for m in modes:
        rows = load(f"exp5_{m}.csv")
        tr = [float(r["train_thread_ms"]) for r in rows]
        du = [float(r["durable_ms"]) for r in rows]
        means_train.append(sum(tr[1:]) / (len(tr) - 1))
        means_durable.append(sum(du[1:]) / (len(du) - 1))
    x = range(len(modes))
    ax.bar([i - 0.18 for i in x], means_train, 0.36, label="training thread latency", color="#4292c6")
    ax.bar([i + 0.18 for i in x], means_durable, 0.36, label="durability latency", color="#e6550d")
    ax.set_xticks(list(x))
    ax.set_xticklabels(["sync save", "async stage+await", "async pipeline"])
    ax.set_ylabel("mean per checkpoint (ms)")
    ax.set_title("Experiment 5: training-thread vs durability latency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(F / "exp5_async.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    s12 = fig_exp12()
    s3 = fig_exp3()
    s4 = fig_exp4()
    fig_exp5()
    print("figures written to", F)
    print("\nsummary exp12:")
    for m, s in s12.items():
        print(f"  {m:11s} stored={s['stored']/2**20:8.1f} MiB "
              f"save={s['save_mean']:7.1f}ms restore={s['restore_mean']:7.1f}ms "
              f"ref/delta/full={s['ref']}/{s['delta']}/{s['full']}")
    print("summary exp3:", {b: round(s['stored']/2**20, 1) for b, s in s3.items()})
    print("summary exp4:", {d: round(s['restore_mean'], 1) for d, s in s4.items()})
