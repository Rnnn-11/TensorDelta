#!/bin/bash
# TensorDelta - run_experiments.sh
# Phase 5 experiment suite (repeatable: fixed seeds, same workload).
# Records machine state, CPU time and peak RSS per run.
# Usage: bash scripts/run_experiments.sh   (env QUICK=1 for smoke test)

set -e
cd "$(dirname "$0")/.."
mkdir -p results data/td_exp

BUILD=build
[ -x "$BUILD/bench_delta" ] || { echo "build first: cmake --build build -j"; exit 1; }
TIMEBIN=/usr/bin/time

if [ "${QUICK:-0}" = "1" ]; then
  MIB=16; STEPS=6; ASYNC_MIB=16
else
  MIB=128; STEPS=10; ASYNC_MIB=128
fi
BLOCK=1024  # KiB, default block size
DATA=data/td_exp

{
  echo "date: $(date -Is)"
  echo "host: $(uname -a)"
  echo "cpu: $(lscpu | grep 'Model name' | head -1 | sed 's/^ *//')"
  echo "mem_available_g: $(free -g | awk '/Mem:/{print $7}')"
  echo "loadavg: $(cat /proc/loadavg)"
  echo "disk: $(df -h /data5 | tail -1 | awk '{print $4}') free on /data5"
  [ "${QUICK:-0}" = "1" ] && echo "mode: QUICK smoke test (not for reporting)"
} > results/meta.txt

run_bench () {  # $1=csv_name  $2=binary  $3...=args
  local name=$1; shift
  local bin=$1; shift
  $TIMEBIN -v "$BUILD/$bin" "$@" > "results/$name.csv" 2> "results/$name.time"
  tail -1 "results/$name.csv"
  grep -E "Elapsed|Maximum resident|User time|System time" "results/$name.time" \
    | tr '\n' ' ' >> results/meta.txt
  echo " <- $name" >> results/meta.txt
}

echo "== Experiment 1+2: storage strategies (dedup & delta encoding) =="
for m in full dedup zstd sparse sparsezstd adaptive; do
  rm -rf $DATA/e12_$m
  run_bench "exp12_$m" bench_delta $m $DATA/e12_$m $MIB $STEPS $BLOCK 10
  rm -rf $DATA/e12_$m
done

echo "== Experiment 3: block size (256K / 1M / 4M, adaptive) =="
for bs in 256 1024 4096; do
  rm -rf $DATA/e3_$bs
  run_bench "exp3_bs$bs" bench_delta adaptive $DATA/e3_$bs $MIB $STEPS $bs 10
  rm -rf $DATA/e3_$bs
done

echo "== Experiment 4: delta chain depth (restore cost vs depth) =="
# Same workload, only max_chain_depth varies: depth caps how many delta
# hops restoring the newest version must walk.
for depth in 1 2 5 10; do
  rm -rf $DATA/e4_$depth
  run_bench "exp4_chain$depth" bench_delta adaptive $DATA/e4_$depth 32 $STEPS 1024 $depth
  rm -rf $DATA/e4_$depth
done

echo "== Experiment 5: async write (sync / async / pipeline) =="
for m in sync async pipeline; do
  rm -rf $DATA/e5_$m
  run_bench "exp5_$m" bench_async $m $DATA/e5_$m $ASYNC_MIB 6 $BLOCK
  rm -rf $DATA/e5_$m
done

echo "== Experiment 6: real PyTorch checkpoints (optional, needs torch) =="
if python3 -c "import torch" 2>/dev/null; then
  QUICK_FLAG=""
  [ "${QUICK:-0}" = "1" ] && QUICK_FLAG="--quick"
  $TIMEBIN -v python3 -I benchmarks/bench_torch.py $QUICK_FLAG \
    > results/exp6_torch.txt 2> results/exp6_torch.time
  tail -20 results/exp6_torch.txt
else
  echo "torch unavailable, skipped" > results/exp6_torch.txt
fi

echo "All results in results/ (see meta.txt for machine state)."
