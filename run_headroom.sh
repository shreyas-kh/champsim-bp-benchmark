#!/bin/bash
# Headroom limit study: perfect direction prediction for each trace's top-k
# TAGE-mispredicted branches (k=0 baseline, k=all ceiling). Resumable.
BIN=demo/champsim_tage_oracle
WARMUP=10000000
SIM=50000000
PAR=${PAR:-4}
SUM=results/tage_sweep
OUT=results/headroom
mkdir -p "$OUT/oracles"

TRACES="600.perlbench_s-210B 620.omnetpp_s-141B 605.mcf_s-994B 657.xz_s-4994B 641.leela_s-1083B 631.deepsjeng_s-928B"
KS="0 5 10 20 all"

jobs=()
for t in $TRACES; do
  pcs=$(grep -v '^#' "$SUM/$t.summary.csv" | tail -n +2 | cut -d, -f1)
  for k in $KS; do
    f="$OUT/oracles/$t.k$k.txt"
    if [ "$k" = all ]; then echo "$pcs" > "$f"
    elif [ "$k" = 0 ]; then : > "$f"
    else echo "$pcs" | head -n "$k" > "$f"
    fi
    jobs+=("$t:$k")
  done
done

run_one() {
  t="${1%%:*}"; k="${1##*:}"; name="$t.k$k"
  grep -q "^CPU 0 cumulative IPC" "$OUT/$name.txt" 2>/dev/null && { echo "skip  $name"; return; }
  echo "start $name  $(date +%H:%M:%S)"
  if CHAMPSIM_ORACLE_PCS="$OUT/oracles/$name.txt" "$BIN" \
       --warmup-instructions $WARMUP --simulation-instructions $SIM \
       "traces/$t.champsimtrace.xz" > "$OUT/$name.txt" 2>&1; then
    echo "done  $name  $(date +%H:%M:%S)"
  else
    echo "FAIL  $name"
  fi
}
export -f run_one
export BIN WARMUP SIM OUT

printf '%s\n' "${jobs[@]}" | xargs -P "$PAR" -I{} bash -c 'run_one "$@"' _ {}
echo "headroom sweep finished"
