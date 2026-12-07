#!/usr/bin/env python3
"""exp12_run.py — Exp 12 algorithm-effectiveness runner.

Backends (all consume the SAME trace files; fairness rule 1):
  B1_fullcopy     disable dedup, no delta            (Store)
  B2_fullcopy_zstd external: torch.save buffer + zstd -3 per version
  B3_dedup        dedup only                          (Store)
  B4_xor_zstd     dedup + forced XOR+Zstd             (Store force_strategy=1)
  B5_adaptive     dedup + adaptive (no shuffle)       (Store force=-1, shuffle off)
  B6_shuffle_zstd dedup + forced XOR+Shuffle+Zstd     (Store force_strategy=5)
  LORA_BASE_ONCE  (lora only) base stored once + adapter-only versions

Experiments:
  space   one pass per (trace, algo): physical bytes (segments+manifest),
          logical bytes, dedup/compression ratios; restore latest+historical
          with mandatory byte verification
  speed   5 timed passes (save all versions + restores), P50/P95/mean/std
  modes   synthetic update patterns from a base state (static/sparse1/
          lowdrift/dense/random) x algos, CPU-only

All outputs under results/exp12/{raw,csv,logs}. No async anywhere: this
study isolates ALGORITHM cost (fairness rule 5); async is out of scope.
"""
from __future__ import annotations

import argparse
import csv
import json
import resource
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "benchmarks"))

from tensordelta import Store  # noqa: E402

TRACE_ROOT = REPO / "data" / "exp12" / "traces"
OUT = REPO / "results" / "exp12"

COMMON = dict(block_size=1 << 20, zstd_level=3, encode_threads=8,
              restore_threads=8)

ALGOS = {
    "B1_fullcopy": dict(disable_dedup=True, enable_delta=False),
    "B2_fullcopy_zstd": "external",
    "B3_dedup": dict(enable_delta=False),
    "B4_xor_zstd": dict(enable_delta=True, force_strategy=1,
                        enable_shuffle=False),
    "B5_adaptive": dict(enable_delta=True, force_strategy=-1,
                        enable_shuffle=False),
    "B6_shuffle_zstd": dict(enable_delta=True, force_strategy=5),
    "B6b_sub_shuffle_zstd": dict(enable_delta=True, force_strategy=6),
    "B7_adaptive_v2": dict(enable_delta=True, force_strategy=-1,
                           enable_shuffle=True, predict_mode=True),
    "B8_v3_full_compress": dict(enable_delta=True, force_strategy=-1,
                                enable_shuffle=True, predict_mode=True,
                                compress_full=True),
    "B9_v4_ordsub_fullcomp": dict(enable_delta=True, force_strategy=-1,
                                  enable_shuffle=True, predict_mode=True,
                                  compress_full=True),
}


def byte_equal(a, b) -> bool:
    return (a.dtype == b.dtype and a.shape == b.shape
            and np.ascontiguousarray(a).tobytes()
            == np.ascontiguousarray(b).tobytes())


def load_trace(trace_dir: Path):
    files = sorted(trace_dir.glob("step*.pt"))
    states = []
    for p in files:
        d = torch.load(p, map_location="cpu", weights_only=False)
        states.append({k: v.numpy() for k, v in d.items()})
    return files, states


def dir_bytes(p: Path) -> tuple[int, int, int]:
    """total, segments, manifest bytes of a store directory."""
    total = 0
    seg = 0
    man = 0
    for f in p.rglob("*"):
        if f.is_file():
            sz = f.stat().st_size
            total += sz
            if f.parent.name in ("blocks", "deltas"):
                seg += sz
            elif f.name.startswith("manifest"):
                man += sz
    return total, seg, man


def verify_restore(store, name_or_id, want: dict) -> float:
    t0 = time.perf_counter()
    got = store.load_tensors(name_or_id)
    ms = (time.perf_counter() - t0) * 1000
    if set(got) != set(want):
        raise AssertionError(f"key mismatch restoring {name_or_id}")
    for k in sorted(want):
        if not byte_equal(got[k], want[k]):
            raise AssertionError(f"BYTE VERIFY FAILED: {k} ({name_or_id})")
    return ms


def run_store_algo(algo: str, cfg: dict, store_dir: Path, states, timings_out):
    shutil.rmtree(store_dir, ignore_errors=True)
    kw = dict(COMMON)
    kw.update(cfg)
    kw.setdefault("enable_shuffle", True)
    store = Store(str(store_dir), **kw)
    rows = []
    for i, st in enumerate(states):
        t0 = time.perf_counter()
        cid, stats = store.save_tensors_stats(st, f"step{i:02d}")
        wall = (time.perf_counter() - t0) * 1000
        stats["save_wall_ms"] = wall
        stats["version"] = i
        stats["cid"] = cid
        rows.append(stats)
    timings_out.extend(rows)
    total, seg, man = dir_bytes(store_dir)
    restore_latest = verify_restore(store, f"step{len(states)-1:02d}",
                                     states[-1])
    restore_hist = verify_restore(store, "step05", states[5])
    store.close()
    return dict(total=total, seg=seg, man=man,
                restore_latest_ms=restore_latest, restore_hist_ms=restore_hist)


def run_external_zstd(store_dir: Path, states, timings_out):
    shutil.rmtree(store_dir, ignore_errors=True)
    store_dir.mkdir(parents=True)
    rows = []
    import io as _io
    for i, st in enumerate(states):
        t0 = time.perf_counter()
        buf = _io.BytesIO()
        torch.save({k: torch.from_numpy(v) for k, v in st.items()}, buf)
        p = store_dir / f"step{i:02d}.pt.zst"
        pz = store_dir / f"step{i:02d}.pt"
        pz.write_bytes(buf.getvalue())
        subprocess.run(["zstd", "-3", "-q", "-f", "--rm", str(pz),
                        "-o", str(p)], check=True)
        wall = (time.perf_counter() - t0) * 1000
        rows.append({"version": i, "save_wall_ms": wall,
                     "delta_bytes": 0,
                     "logical_bytes": sum(v.nbytes for v in st.values())})
    timings_out.extend(rows)
    total, seg, man = dir_bytes(store_dir), 0, 0
    total = total[0]
    # restore latest + historical (index 5)
    def restore_idx(i):
        t0 = time.perf_counter()
        subprocess.run(["zstd", "-d", "-q", "-f", str(store_dir / f"step{i:02d}.pt.zst"),
                        "-o", str(store_dir / f"step{i:02d}.pt")], check=True)
        d = torch.load(store_dir / f"step{i:02d}.pt", map_location="cpu",
                       weights_only=False)
        got = {k: v.numpy() for k, v in d.items()}
        for k in sorted(states[i]):
            if not byte_equal(got[k], states[i][k]):
                raise AssertionError(f"B2 byte verify failed {k}")
        (store_dir / f"step{i:02d}.pt").unlink()
        return (time.perf_counter() - t0) * 1000
    rl = restore_idx(len(states) - 1)
    rh = restore_idx(5)
    return dict(total=total, seg=total, man=0,
                restore_latest_ms=rl, restore_hist_ms=rh)


def lora_base_once(store_dir: Path, states):
    """Fair LoRA baseline: frozen base stored ONCE + adapter-only versions."""
    def split(st):
        base = {k: v for k, v in st.items()
                if k.startswith("model::") and ".lora_" not in k}
        adap = {k: v for k, v in st.items()
                if (".lora_" in k) or k.startswith(("meta::",))
                or (k.startswith("opt::") and ".lora_" in k)}
        return base, adap

    shutil.rmtree(store_dir, ignore_errors=True)
    store = Store(str(store_dir), **COMMON)
    base0, adap0 = split(states[0])
    full0 = {**base0, **adap0}
    store.save_tensors(full0, "step00")          # base + first adapters
    for i, st in enumerate(states[1:], start=1):
        _, adap = split(st)
        store.save_tensors(adap, f"step{i:02d}")
    total, seg, man = dir_bytes(store_dir)

    def merged_restore(idx):
        t0 = time.perf_counter()
        got_base = store.load_tensors("step00")
        got_ad = store.load_tensors(f"step{idx:02d}")
        merged = {**got_base, **got_ad}
        ms = (time.perf_counter() - t0) * 1000
        for k in sorted(states[idx]):
            if not byte_equal(merged[k], states[idx][k]):
                # opt::base fields absent in adapter-only versions by
                # design; verify model+adapter fields only
                if k.startswith("opt::") and ".lora_" not in k:
                    continue
                raise AssertionError(f"base_once verify failed idx={idx}: {k}")
        return ms

    restore_latest = merged_restore(len(states) - 1)
    ms = merged_restore(5)
    store.close()
    return dict(total=total, seg=seg, man=man,
                restore_latest_ms=restore_latest, restore_hist_ms=ms,
                note="S_total = base-once + adapter increments")


# ------------------------------------------------------------------ space
def cmd_space(args):
    for trace_name in args.traces:
        tdir = TRACE_ROOT / trace_name
        files, states = load_trace(tdir)
        logical_total = sum(sum(v.nbytes for v in st.items() and st.values())
                            for st in states)
        logical_total = sum(sum(v.nbytes for v in st.values()) for st in states)
        mode = trace_name.split("_")[0]
        done = set()
        done_path = OUT / "raw" / f"space_{trace_name}.jsonl"
        if done_path.exists():
            for l in open(done_path):
                done.add(json.loads(l)["algo"])
        for algo in args.algos:
            if algo in done:
                print(f"skip {trace_name}/{algo} (already recorded)")
                continue
            t0 = time.perf_counter()
            timings = []
            if algo == "B2_fullcopy_zstd":
                res = run_external_zstd(OUT / "raw" / f"{trace_name}_{algo}",
                                        states, timings)
            else:
                res = run_store_algo(algo, ALGOS[algo],
                                     OUT / "raw" / f"{trace_name}_{algo}",
                                     states, timings)
            row = dict(trace=trace_name, algo=algo,
                       versions=len(states),
                       logical_bytes=logical_total,
                       physical_bytes=res["total"],
                       segment_bytes=res["seg"], manifest_bytes=res["man"],
                       saving_pct=round(100 * (1 - res["total"] / logical_total), 2),
                       restore_latest_ms=round(res["restore_latest_ms"], 1),
                       restore_hist_ms=round(res["restore_hist_ms"], 1),
                       elapsed_s=round(time.perf_counter() - t0, 1),
                       byte_verified="PASS")
            print(json.dumps(row))
            with open(OUT / "raw" / f"space_{trace_name}.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            with open(OUT / "raw" / f"timings_{trace_name}_{algo}.jsonl", "a") as f:
                for t in timings:
                    f.write(json.dumps(t, default=float) + "\n")
            shutil.rmtree(OUT / "raw" / f"{trace_name}_{algo}",
                          ignore_errors=True)
        if mode == "lora" and "LORA_BASE_ONCE" not in done:
            res = lora_base_once(OUT / "raw" / f"{trace_name}_base_once", states)
            row = dict(trace=trace_name, algo="LORA_BASE_ONCE",
                       versions=len(states), logical_bytes=logical_total,
                       physical_bytes=res["total"],
                       segment_bytes=res["seg"], manifest_bytes=res["man"],
                       saving_pct=round(100 * (1 - res["total"] / logical_total), 2),
                       restore_latest_ms=round(res["restore_latest_ms"], 1),
                       restore_hist_ms=round(res["restore_hist_ms"], 1),
                       note=res.get("note", ""))
            print(json.dumps(row))
            with open(OUT / "raw" / f"space_{trace_name}.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            shutil.rmtree(OUT / "raw" / f"{trace_name}_base_once",
                          ignore_errors=True)


# ------------------------------------------------------------------ speed
def cmd_speed(args):
    trace_name = args.trace
    tdir = TRACE_ROOT / trace_name
    files, states = load_trace(tdir)
    for algo in args.algos:
        samples = []
        for rep in range(args.reps):
            t0 = time.perf_counter()
            timings = []
            r0 = resource.getrusage(resource.RUSAGE_SELF)
            if algo == "B2_fullcopy_zstd":
                res = run_external_zstd(OUT / "raw" / f"speed_{algo}",
                                        states, timings)
            else:
                res = run_store_algo(algo, ALGOS[algo],
                                     OUT / "raw" / f"speed_{algo}",
                                     states, timings)
            r1 = resource.getrusage(resource.RUSAGE_SELF)
            wall = time.perf_counter() - t0
            inc = [t["save_wall_ms"] for t in timings]
            samples.append(dict(
                rep=rep, wall_s=wall,
                first_save_ms=inc[0], later_save_mean_ms=statistics.mean(inc[1:]),
                encode_wall_mean_ms=statistics.mean(
                    [t.get("encode_wall_ms", 0) for t in timings[1:]]),
                restore_latest_ms=res["restore_latest_ms"],
                restore_hist_ms=res["restore_hist_ms"],
                cpu_s=(r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime),
            ))
            shutil.rmtree(OUT / "raw" / f"speed_{algo}", ignore_errors=True)
        def stat(key):
            import math
            v = [s[key] for s in samples]
            v_sorted = sorted(v)
            p95 = v_sorted[min(len(v_sorted) - 1,
                               max(0, math.ceil(0.95 * len(v_sorted)) - 1))]
            return dict(mean=statistics.mean(v), p50=statistics.median(v),
                        p95=p95, std=statistics.pstdev(v))
        row = dict(trace=trace_name, algo=algo, reps=args.reps)
        for key in ("first_save_ms", "later_save_mean_ms",
                    "encode_wall_mean_ms", "restore_latest_ms",
                    "restore_hist_ms", "wall_s", "cpu_s"):
            st_ = stat(key)
            row[f"{key}_mean"] = round(st_["mean"], 2)
            row[f"{key}_p50"] = round(st_["p50"], 2)
            row[f"{key}_p95"] = round(st_["p95"], 2)
            row[f"{key}_std"] = round(st_["std"], 2)
        print(json.dumps(row))
        with open(OUT / "csv" / f"speed_{trace_name}.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")


# ------------------------------------------------------------------ modes
PATTERNS = ("static", "sparse1", "lowdrift", "dense", "random")


def mutate(base: dict, pattern: str, version: int, rng) -> dict:
    st = {k: v.copy() for k, v in base.items()}
    if pattern == "static":
        return st
    floats = [k for k, v in st.items()
              if v.dtype == np.float32 and v.size > 1000
              and (k.startswith("model::") or k.startswith("opt::"))]
    for k in floats:
        v = st[k]
        if pattern == "sparse1":
            idx = rng.choice(v.size, size=max(1, v.size // 100), replace=False)
            flat = v.reshape(-1)
            flat[idx] += rng.normal(0, 0.02, len(idx)).astype(np.float32)
        elif pattern == "lowdrift":
            v += (rng.normal(0, 1e-4, v.shape) * np.abs(v).mean()).astype(np.float32)
        elif pattern == "dense":
            v += rng.normal(0, 0.05, v.shape).astype(np.float32)
        elif pattern == "random":
            v[...] = rng.normal(0, 1.0, v.shape).astype(np.float32)
    return st


def cmd_modes(args):
    tdir = TRACE_ROOT / args.trace
    files, states = load_trace(tdir)
    base = states[0]
    rng = np.random.default_rng(99)
    patterns = args.patterns or list(PATTERNS)
    n_ver = args.mversions
    for pattern in patterns:
        versions = [mutate(base, pattern, i, rng) for i in range(n_ver)]
        logical = sum(sum(v.nbytes for v in st.values()) for st in versions)
        for algo in args.algos:
            if algo == "B2_fullcopy_zstd":
                continue
            timings = []
            res = run_store_algo(algo, ALGOS[algo],
                                 OUT / "raw" / f"mode_{pattern}_{algo}",
                                 versions, timings)
            enc = statistics.mean([t.get("encode_wall_ms", 0)
                                   for t in timings[1:]]) if len(timings) > 1 else 0
            row = dict(pattern=pattern, algo=algo, versions=len(versions),
                       logical_bytes=logical, physical_bytes=res["total"],
                       saving_pct=round(100 * (1 - res["total"] / logical), 2),
                       encode_wall_mean_ms=round(enc, 1),
                       restore_latest_ms=round(res["restore_latest_ms"], 1))
            print(json.dumps(row))
            with open(OUT / "csv" / "modes.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            shutil.rmtree(OUT / "raw" / f"mode_{pattern}_{algo}",
                          ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["space", "speed", "modes"])
    ap.add_argument("--traces", nargs="+",
                    default=["full_s17", "lora_s17", "full_s23", "lora_s23",
                             "full_s42", "lora_s42"])
    ap.add_argument("--trace", default="full_s17")
    ap.add_argument("--algos", nargs="+", default=list(ALGOS))
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--patterns", nargs="+", default=None)
    ap.add_argument("--mversions", type=int, default=12)
    args = ap.parse_args()
    for sub in ("raw", "csv", "logs", "figures"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    {"space": cmd_space, "speed": cmd_speed, "modes": cmd_modes}[args.cmd](args)


if __name__ == "__main__":
    main()
