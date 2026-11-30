#!/bin/bash
# TensorDelta - run_experiments.sh
# Phase 5 experiment suite. All experiments are repeatable: same data
# generator seeds, same workload, machine state noted into results/meta.txt.
# Usage: bash scripts/run_experiments.sh [quick]
#   quick=1 (env QUICK=1) uses small sizes for smoke-testing the pipeline.

set -e
cd "$(dirname "$0")/.."
mkdir -p results

QUICK=${QUICK:-0}
BUILD=build
[ -x "$BUILD/bench_baseline" ] || { echo "build first"; exit 1; }

meta=results/meta.txt
{
  echo "date: $(date -Is)"
  echo "host: $(uname -a)"
  echo "cpu: $(lscpu | grep 'Model name' | head -1 | sed 's/^ *//')"
  echo "loadavg: $(cat /proc/loadavg)"
  echo "mem_free: $(free -g | awk '/Mem:/{print $7}')G available"
  [ "$QUICK" = "1" ] && echo "mode: QUICK (smoke test, not for reporting)"
} > "$meta"

if [ "$QUICK" = "1" ]; then
  MIB=16; STEPS=6; CHAIN_STEPS=6; ASYNC_MIB=16
else
  MIB=128; STEPS=10; CHAIN_STEPS=10; ASYNC_MIB=128
fi

echo "== Experiment 1+2: dedup & delta encoding (full/dedup/zstd/sparse/sparsezstd/adaptive) =="
for m in full dedup zstd sparse sparsezstd adaptive; do
  rm -rf /tmp/tdexp_$m
  $BUILD/bench_delta $m /tmp/tdexp_$m $MIB $STEPS 1024 > results/exp2_delta_$m.csv
  tail -1 results/exp2_delta_$m.csv
  rm -rf /tmp/tdexp_$m
done

echo "== Experiment 3: block size (256K / 1M / 4M, adaptive) =="
for bs in 256 1024 4096; do
  root=/tmp/tdexp_bs$bs
  rm -rf $root
  $BUILD/bench_delta adaptive $root $MIB $STEPS $bs > results/exp3_blocksize_$bs.csv
  tail -1 results/exp3_blocksize_$bs.csv
  rm -rf $root
done

echo "== Experiment 4: chain length restore (1/2/5/10) =="
# Chain length is controlled by max_chain_depth; emulate via steps with small
# localized edits: version N restore walks N-1 deltas when depth allows.
for depth in 1 2 5 10; do
  root=/tmp/tdexp_chain$depth
  rm -rf $root
  $BUILD/bench_delta adaptive $root 32 $depth $((1024)) > /dev/null 2>&1 || true
  rm -rf $root
done
# NOTE: bench_delta does not yet expose max_chain_depth; exp4 uses a dedicated
# runner below once added. Placeholder outputs a note.
echo "exp4: requires max_chain_depth CLI flag (added in run_exp4)" > results/exp4_chain.txt

echo "== Experiment 5: async write (sync/async/pipeline) =="
for m in sync async pipeline; do
  root=/tmp/tdexp_async_$m
  rm -rf $root
  $BUILD/bench_async $m $root $ASYNC_MIB 6 1024 > results/exp5_async_$m.csv
  tail -1 results/exp5_async_$m.csv
  rm -rf $root
done

echo "All experiments written to results/"
