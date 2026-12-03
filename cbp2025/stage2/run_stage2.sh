#!/bin/bash
# Runs the stage-2 simulator (make clean && make STAGE2=1) on every *_trace.gz under a trace folder.
# Usage (inside the cbp2025-stage2 folder):  PAR=3 caffeinate -i ./run_stage2.sh ~/cbp2025/traces
# Output: results_stage2/<category>__<trace>.{json,txt}   (resumable: a trace with a .json is skipped)
# Extra env passed through: S2_NO_OVERRIDE=1 disables overrides.
TRACES=${1:?usage: ./run_stage2.sh /path/to/traces}
PAR=${PAR:-3}
WARMUP=${WARMUP:-5000000}
OUT=${OUT:-results_stage2}
mkdir -p "$OUT"
run_one() {
  t="$1"
  cat=$(basename "$(dirname "$t")"); name=$(basename "$t" .gz)
  base="$OUT/${cat}__${name}"
  [ -f "$base.json" ] && { echo "skip  $cat/$name"; return; }
  echo "start $cat/$name  $(date +%H:%M:%S)"
  if S2_SUMMARY="$base.json.tmp" S2_WARMUP=$WARMUP ./cbp "$t" > "$base.txt" 2>&1 && [ -s "$base.json.tmp" ]; then
    mv "$base.json.tmp" "$base.json" && echo "done  $cat/$name  $(date +%H:%M:%S)"
  else
    echo "FAIL  $cat/$name (see $base.txt)"
  fi
}
export -f run_one
export OUT WARMUP
find "$TRACES" -name '*_trace.gz' | sort | xargs -P "$PAR" -I{} bash -c 'run_one "$@"' _ {}
echo "all stage-2 runs finished. next: python3 stage2_summary.py"
