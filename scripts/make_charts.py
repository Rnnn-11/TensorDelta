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
        "delta_bytes": delta,
        "save_mean": sum(saves[1:]) / max(len(saves) - 1, 1),  # skip initial full save
        "restore_mean": sum(restores[1:]) / max(len(restores) - 1, 1),
        "ref": sum(int(float(r["blocks_ref"])) for r in rows),
        "delta": sum(int(float(r["blocks_delta"])) for r in rows),
        "full": sum(int(float(r["blocks_full"])) for r in rows),
    }


def fig_exp12():
    base_modes = ["fullcopy", "dedup", "zstd", "sparse", "sparsezstd", "shufflezstd", "adaptive", "adaptivep"]
    modes = [m for m in base_modes if (R / f"exp12_{m}.csv").exists()]
    labels = {
        "fullcopy": "True full rewrite", "dedup": "Dedup only",
        "zstd": "XOR+Zstd", "sparse": "XOR+Sparse",
        "sparsezstd": "XOR+Sparse+Zstd", "shufflezstd": "XOR+Shuffle+Zstd",
        "adaptive": "Adaptive (ours)", "adaptivep": "Adaptive+Predict",
    }
    color_map = {
        "fullcopy": "#999999", "dedup": "#6baed6", "zstd": "#74c476",
        "sparse": "#fdae6b", "sparsezstd": "#fd8d3c", "shufflezstd": "#31a354",
        "adaptive": "#e6550d", "adaptivep": "#a63603",
    }
    stats = {m: summarize_mode(f"exp12_{m}.csv") for m in modes}
    colors = [color_map[m] for m in modes]

    # --- space ---
    fig, ax = plt.subplots(figsize=(8, 4.2))
    stored = [stats[m]["stored"] / 2**20 for m in modes]
    logical = stats["fullcopy"]["logical"] / 2**20
    bars = ax.bar([labels[m] for m in modes], stored, color=colors)
    ax.axhline(logical, color="k", ls="--", lw=1, label=f"logical total ({logical:.1f} MiB)")
    for b, v in zip(bars, stored):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylabel("stored on disk (MiB)")
    ax.set_title("Experiment 1+2: space for 10 checkpoints (128 MiB workload)")
    ax.legend()
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(F / "exp12_space.png", dpi=150)
    plt.close(fig)

    # --- save latency ---
    fig, ax = plt.subplots(figsize=(8, 4.2))
    saves = [stats[m]["save_mean"] for m in modes]
    bars = ax.bar([labels[m] for m in modes], saves, color=colors)
    for b, v in zip(bars, saves):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5)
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
    delta = [stats[b]["delta_bytes"] / 2**20 for b in bss]
    bars = axes[0].bar(x, stored, color=["#6baed6", "#4292c6", "#08519c"])
    for b, v in zip(bars, stored):
        axes[0].text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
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


def fig_thread_scaling():
    """Plot parallel encoding thread scaling + phase breakdown (Amdahl limit)."""
    path = R / "thread_scaling.csv"
    if not path.exists():
        return
    rows = load("thread_scaling.csv")
    by_t = {}
    for r in rows:
        t = int(r["threads"])
        by_t.setdefault(t, []).append(r)

    def med(vals):
        s = sorted(vals)
        return s[len(s) // 2]

    threads = sorted(by_t.keys())
    enc_s = [med([float(r["encode_wall_ms"]) / 1000.0 for r in by_t[t]]) for t in threads]
    io_s = [med([float(r["batch_put_ms"]) / 1000.0 for r in by_t[t]]) for t in threads]
    other_s = [
        med([
            max(0.0, float(r["save_ms"]) - float(r["encode_wall_ms"]) - float(r["batch_put_ms"])) / 1000.0
            for r in by_t[t]
        ])
        for t in threads
    ]
    total_s = [med([float(r["save_ms"]) / 1000.0 for r in by_t[t]]) for t in threads]
    speedup = [total_s[0] / v for v in total_s]
    enc_speedup = [enc_s[0] / v for v in enc_s]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = [str(t) for t in threads]
    axes[0].bar(labels, enc_s, label="Parallel encode (wall)", color="#4292c6")
    axes[0].bar(labels, io_s, bottom=enc_s, label="Batch write + fsync (serial I/O)", color="#e6550d")
    bottom2 = [a + b for a, b in zip(enc_s, io_s)]
    axes[0].bar(labels, other_s, bottom=bottom2, label="Base / probe / manifest", color="#bdbdbd")
    for i, tot in enumerate(total_s):
        axes[0].text(i, tot + 0.8, f"{tot:.1f}s", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_xlabel("encode threads")
    axes[0].set_ylabel("median save wall time (s)")
    axes[0].set_title("3 GiB save phase breakdown (Amdahl bottleneck)")
    axes[0].legend(fontsize=8)

    axes[1].plot(labels, enc_speedup, "o-", color="#4292c6", label="Encode phase speedup")
    axes[1].plot(labels, speedup, "s-", color="#d94801", label="End-to-end save speedup")
    for i, (es, ts) in enumerate(zip(enc_speedup, speedup)):
        axes[1].text(i, es + 0.2, f"{es:.1f}x", ha="center", va="bottom", fontsize=8, color="#4292c6")
        axes[1].text(i, ts + 0.2, f"{ts:.2f}x", ha="center", va="bottom", fontsize=8, color="#d94801")
    axes[1].set_xlabel("encode threads")
    axes[1].set_ylabel("speedup vs 1 thread")
    axes[1].set_title("Thread scaling (3 GiB dense workload, 3-run median)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", ls="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(F / "thread_scaling.png", dpi=150)
    plt.close(fig)


def fig_exp7_workloads():
    """Plot Experiment 7 update-pattern matrix (100 MiB weights + 200 MiB Adam state)."""
    pats = ["local", "sparse", "big", "tiny"]
    avail = [p for p in pats if (R / f"exp7_wl_100MiB_{p}.csv").exists()]
    if not avail:
        return
    written_mib, pct_logical, save_ms = [], [], []
    for p in avail:
        rows = [r for r in load(f"exp7_wl_100MiB_{p}.csv") if r.get("component") == "all"]
        inc = rows[1:] if len(rows) > 1 else rows
        mean_log = sum(float(r["logical_bytes"]) for r in inc) / len(inc)
        mean_w = sum(float(r["content_bytes"]) + float(r["delta_bytes"]) for r in inc) / len(inc)
        mean_ms = sum(float(r["save_ms"]) for r in inc) / len(inc)
        written_mib.append(mean_w / 2**20)
        pct_logical.append(100.0 * mean_w / mean_log)
        save_ms.append(mean_ms / 1000.0)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    colors = ["#4292c6", "#31a354", "#fd8d3c", "#d94801"][:len(avail)]
    bars = axes[0].bar(avail, pct_logical, color=colors)
    axes[0].axhline(100.0, color="k", ls="--", lw=1, label="full rewrite (300 MiB)")
    for b, pct, mib in zip(bars, pct_logical, written_mib):
        axes[0].text(b.get_x() + b.get_width() / 2, pct + 1.5, f"{pct:.1f}%\n({mib:.0f} MiB)",
                     ha="center", va="bottom", fontsize=8.5)
    axes[0].set_ylim(0, 115)
    axes[0].set_ylabel("per-step written / logical (%)")
    axes[0].set_title("Incremental write ratio (100 MiB W + 200 MiB Adam)")
    axes[0].legend(fontsize=8)

    bars2 = axes[1].bar(avail, save_ms, color=colors)
    for b, s in zip(bars2, save_ms):
        axes[1].text(b.get_x() + b.get_width() / 2, s + 0.1, f"{s:.2f}s",
                     ha="center", va="bottom", fontsize=8.5)
    axes[1].set_ylabel("mean incremental save time (s)")
    axes[1].set_title("Per-step save latency by update pattern")
    fig.suptitle("Experiment 7: workload update patterns with Adam optimizer state")
    fig.tight_layout()
    fig.savefig(F / "exp7_workloads.png", dpi=150)
    plt.close(fig)


def fig_llm_4090():
    """Plot real GPU Transformer/LLM benchmark if results/exp_llm_4090.csv exists."""
    path = R / "exp_llm_4090.csv"
    if not path.exists():
        return
    rows = load("exp_llm_4090.csv")
    scenarios = sorted({r["scenario"] for r in rows})
    for sc in scenarios:
        sc_rows = [r for r in rows if r["scenario"] == sc]
        modes = [r["mode"] for r in sc_rows]
        ratios = [float(r["ratio_pct"]) for r in sc_rows]
        stalls = [float(r["mean_stall_ms"]) for r in sc_rows]
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
        b1 = axes[0].bar(modes, ratios, color="#4292c6")
        for b, v in zip(b1, ratios):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
        axes[0].set_ylabel("stored / logical (%)")
        axes[0].set_title(f"{sc}: checkpoint storage ratio")
        axes[0].tick_params(axis="x", rotation=25)

        b2 = axes[1].bar(modes, stalls, color="#e6550d")
        for b, v in zip(b2, stalls):
            axes[1].text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
        axes[1].set_ylabel("training-thread stall per checkpoint (ms)")
        axes[1].set_title(f"{sc}: training-thread stall time")
        axes[1].tick_params(axis="x", rotation=25)

        fig.suptitle(f"RTX 4090 Real Transformer Benchmark ({sc})")
        fig.tight_layout()
        fig.savefig(F / f"exp_llm_4090_{sc}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    s12 = fig_exp12()
    s3 = fig_exp3()
    s4 = fig_exp4()
    fig_exp5()
    fig_thread_scaling()
    fig_exp7_workloads()
    fig_llm_4090()
    print("figures written to", F)
    print("\nsummary exp12:")
    for m, s in s12.items():
        print(f"  {m:12s} stored={s['stored']/2**20:8.1f} MiB "
              f"save={s['save_mean']:7.1f}ms restore={s['restore_mean']:7.1f}ms "
              f"ref/delta/full={s['ref']}/{s['delta']}/{s['full']}")
    print("summary exp3:", {b: (round(s['stored']/2**20, 1), round(s['delta_bytes']/2**20, 1)) for b, s in s3.items()})
    print("summary exp4:", {d: round(s['restore_mean'], 1) for d, s in s4.items()})
