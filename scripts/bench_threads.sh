#!/bin/bash
# Thread-scaling benchmark: 3 GiB logical workload (1 GiB weights + 2 GiB
# Adam state, tiny update pattern), 1 save + verify per run, repeated 3x
# per thread count. Collects wall/encode-wall/encode-cumulative/put/manifest
# from bench_workload phases output, plus peak RSS and CPU time from
# /usr/bin/time -v. Median and range computed in the analysis doc.
set -e
cd "$(dirname "$0")/.."
BUILD=build
DATA=data/td_threads
OUT=results/thread_scaling.csv
[ -x "$BUILD/bench_workload" ] || { echo "build first"; exit 1; }

echo "threads,rep,save_ms,encode_wall_ms,encode_cum_ms,batch_put_ms,manifest_ms,probe_ms,base_ms,restore_ms,max_rss_kb,user_s,sys_s,verify" > "$OUT"

for T in 1 2 4 8 16; do
  for R in 1 2 3; do
    rm -rf "$DATA"
    mkdir -p "$DATA"
    TV="$DATA/time.txt"
    /usr/bin/time -v "$BUILD/bench_workload" "$DATA" 1024 2 1024 tiny "$T" \
      > "$DATA/out.csv" 2> "$TV"
    VERIFY=$(grep -c ',OK$' "$DATA/out.csv" || true)
    PHASES=$(grep ',phases,' "$DATA/out.csv" | tail -1)
    RSS=$(/usr/bin/time -f '%M' true 2>/dev/null; grep 'Maximum resident' "$TV" | grep -oE '[0-9]+')
    USR=$(grep 'User time' "$TV" | grep -oE '[0-9]+\.[0-9]+')
    SYS=$(grep 'System time' "$TV" | grep -oE '[0-9]+\.[0-9]+')
    # phases fields: pattern,size,step,phases,threads=N,save_ms=..,encode_wall_ms=..,encode_cum_ms=..,probe_ms=..,base_ms=..,batch_put_ms=..,manifest_ms=..,OK
    SAVE=$(echo "$PHASES" | grep -oE 'save_ms=[0-9.]+')
    EW=$(echo "$PHASES" | grep -oE 'encode_wall_ms=[0-9.]+')
    EC=$(echo "$PHASES" | grep -oE 'encode_cum_ms=[0-9.]+')
    BP=$(echo "$PHASES" | grep -oE 'batch_put_ms=[0-9.]+')
    MF=$(echo "$PHASES" | grep -oE 'manifest_ms=[0-9.]+')
    PR=$(echo "$PHASES" | grep -oE 'probe_ms=[0-9.]+')
    BS=$(echo "$PHASES" | grep -oE 'base_ms=[0-9.]+')
    REST=$(grep ',all,' "$DATA/out.csv" | tail -1 | cut -d, -f5)
    echo "$T,$R,${SAVE#save_ms=},${EW#encode_wall_ms=},${EC#encode_cum_ms=},${BP#batch_put_ms=},${MF#manifest_ms=},${PR#probe_ms=},${BS#base_ms=},${REST%%.*},$RSS,$USR,$SYS,$([ "$VERIFY" -ge 2 ] && echo OK || echo FAIL)" >> "$OUT"
    echo "T=$T R=$R done: save=${SAVE#save_ms=} encwall=${EW#encode_wall_ms=} rss=${RSS}KB"
    rm -rf "$DATA"
  done
done
echo "thread scaling data complete: $OUT"
