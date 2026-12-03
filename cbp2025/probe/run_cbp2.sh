#!/bin/bash
# Runs the patched CBP2025 simulator (TAGE-SC-L + probe) on every *_trace.gz under a trace folder.
# Usage (inside the cbp2025 folder):  PAR=3 ./run_cbp.sh /path/to/traces
# Output: results_cbp2/<category>__<trace>.{bin.gz,json,txt}   (resumable)
TRACES=${1:?usage: ./run_cbp.sh /path/to/traces}
PAR=${PAR:-3}
WARMUP=${WARMUP:-5000000}
OUT=results_cbp2
mkdir -p "$OUT"
run_one() {
  t="$1"
  cat=$(basename "$(dirname "$t")"); name=$(basename "$t" .gz)
  base="$OUT/${cat}__${name}"
  [ -f "$base.bin.gz" ] && { echo "skip  $cat/$name"; return; }
  echo "start $cat/$name  $(date +%H:%M:%S)"
  if CBP_PROBE_LOG="$base.bin" CBP_PROBE_SUMMARY="$base.json" CBP_PROBE_WARMUP=$WARMUP ./cbp "$t" > "$base.txt" 2>&1; then
    gzip -1 -f "$base.bin" && echo "done  $cat/$name  $(date +%H:%M:%S)"
  else
    echo "FAIL  $cat/$name (see $base.txt)"
  fi
}
export -f run_one
export OUT WARMUP
find "$TRACES" -name '*_trace.gz' | sort | xargs -P "$PAR" -I{} bash -c 'run_one "$@"' _ {}
echo "all runs finished. next: python3 cbp_value_bench2.py"
