#!/bin/bash
# Runs the iso-storage TAGE-SC-L (+26 KB: 14 low + 30 high banks) on every *_trace.gz under a trace folder.
# Misses are counted by the probe summary (same commit-time rule and warmup as the baseline probe runs).
# No probe log is written.
# Usage (inside the cbp2025-iso folder):  PAR=3 caffeinate -i ./run_iso.sh ~/cbp2025/traces
# Output: results_iso/<category>__<trace>.{json,txt}   (resumable: a trace with a .json is skipped)
TRACES=${1:?usage: ./run_iso.sh /path/to/traces}
PAR=${PAR:-3}
WARMUP=${WARMUP:-5000000}
OUT=${OUT:-results_iso}
mkdir -p "$OUT"
run_one() {
  t="$1"
  cat=$(basename "$(dirname "$t")"); name=$(basename "$t" .gz)
  base="$OUT/${cat}__${name}"
  [ -f "$base.json" ] && { echo "skip  $cat/$name"; return; }
  echo "start $cat/$name  $(date +%H:%M:%S)"
  if CBP_PROBE_SUMMARY="$base.json.tmp" CBP_PROBE_WARMUP=$WARMUP ./cbp "$t" > "$base.txt" 2>&1 && [ -s "$base.json.tmp" ]; then
    mv "$base.json.tmp" "$base.json" && echo "done  $cat/$name  $(date +%H:%M:%S)"
  else
    echo "FAIL  $cat/$name (see $base.txt)"
  fi
}
export -f run_one
export OUT WARMUP
find "$TRACES" -name '*_trace.gz' | sort | xargs -P "$PAR" -I{} bash -c 'run_one "$@"' _ {}
echo "all iso runs finished. next: python3 iso_compare.py"
