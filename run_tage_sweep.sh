#!/bin/bash
# Runs TAGE-SC-L over every trace in traces/ and writes a per-PC
# misprediction summary for each. Resumable: finished traces are skipped,
# so re-run it after more downloads complete. PAR runs execute in parallel.

BIN=demo/champsim_tage_sc_l   # frozen copy; bin/champsim changes on rebuild
WARMUP=10000000
SIM=50000000
PAR=${PAR:-3}
OUT=results/tage_sweep
mkdir -p "$OUT"

run_one() {
  trace="$1"
  name=$(basename "$trace" .champsimtrace.xz)
  [ -f "$OUT/$name.summary.csv" ] && { echo "skip  $name"; return; }
  echo "start $name  $(date +%H:%M:%S)"
  if CHAMPSIM_LOG_SKIP=$WARMUP CHAMPSIM_BRANCH_SUMMARY="$OUT/$name.summary.tmp" \
       "$BIN" --warmup-instructions $WARMUP --simulation-instructions $SIM \
       "$trace" > "$OUT/$name.txt" 2>&1; then
    mv "$OUT/$name.summary.tmp" "$OUT/$name.summary.csv"
    echo "done  $name  $(date +%H:%M:%S)"
  else
    echo "FAIL  $name"
  fi
}
export -f run_one
export BIN WARMUP SIM OUT

ls traces/*.champsimtrace.xz | xargs -P "$PAR" -I{} bash -c 'run_one "$@"' _ {}
echo "sweep finished"
