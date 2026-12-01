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

echo "== Experiment 1+2: storage strategies (layered baselines + delta encoding) =="
# fullcopy = TRUE full rewrite (no dedup, no delta)  <- the honest baseline
# dedup    = block dedup only
# zstd/sparse/sparsezstd/adaptive = dedup + delta encodings
# adaptivep = adaptive with sample-based candidate gating (predict mode)
for m in fullcopy dedup zstd sparse sparsezstd shufflezstd adaptive adaptivep; do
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

echo "== Experiment 5: async write (sync / async / pipeline / sustained) =="
for m in sync async pipeline; do
  rm -rf $DATA/e5_$m
  run_bench "exp5_$m" bench_async $m $DATA/e5_$m $ASYNC_MIB 6 $BLOCK
  rm -rf $DATA/e5_$m
done
# sustained end-to-end: 100 training iterations, save every `steps`
$BUILD/bench_async sustainedsync $DATA/e5s_sync $ASYNC_MIB 10 $BLOCK \
  | grep sustained > results/exp5_sustained_sync.txt
$BUILD/bench_async sustainedp $DATA/e5s_pipe $ASYNC_MIB 10 $BLOCK \
  | grep sustained > results/exp5_sustained_pipe.txt
cat results/exp5_sustained_sync.txt results/exp5_sustained_pipe.txt
rm -rf $DATA/e5s_sync $DATA/e5s_pipe

echo "== Experiment 7: scale & update-pattern matrix (with Adam-style state) =="
for pat in local sparse tiny big; do
  rm -rf $DATA/e7_100_$pat
  run_bench "exp7_wl_100MiB_$pat" bench_workload $DATA/e7_100_$pat 100 6 1024 $pat
  rm -rf $DATA/e7_100_$pat
done
rm -rf $DATA/e7_1g
run_bench "exp7_wl_1GiB_tiny" bench_workload $DATA/e7_1g 1024 3 1024 tiny
rm -rf $DATA/e7_1g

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
