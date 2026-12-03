#!/bin/bash
# Full data collection for branch classification, all traces in traces/.
# Per trace:
#   normal TAGE-SC-L : full probe log (44 B/branch, gzipped) + per-PC summary
#   16x TAGE         : lite probe log (6 B/branch, gzipped)  + per-PC summary
# Resumable: finished outputs are skipped. PAR runs in parallel (default 3).
# Run from ~/champsim_tage_new:   caffeinate -i ./run_classify.sh 2>&1 | tee logs/classify.log
PROBE=demo/champsim_tage_probe
BIG=demo/champsim_tage_big
WARMUP=10000000
SIM=50000000
PAR=${PAR:-3}
OUT=results/classify
mkdir -p "$OUT" logs

FREE_GB=$(df -g . | awk 'NR==2 {print $4}')
echo "free disk: ${FREE_GB} GB (expect up to ~5 GB of output)"
[ "$FREE_GB" -lt 10 ] && { echo "less than 10 GB free: clear space first"; exit 1; }

run_one() {
  trace="$1"; kind="$2"
  name=$(basename "$trace" .champsimtrace.xz)
  final="$OUT/$name.$kind.bin.gz"
  [ -f "$final" ] && { echo "skip  $name $kind"; return; }
  if [ "$kind" = normal ]; then bin=$PROBE; lite=""; else bin=$BIG; lite=1; fi
  echo "start $name $kind  $(date +%H:%M:%S)"
  if env CHAMPSIM_LOG_SKIP=$WARMUP CHAMPSIM_BRANCH_SUMMARY="$OUT/$name.$kind.summary.csv" \
         CHAMPSIM_BRANCH_BIN="$OUT/$name.$kind.bin" ${lite:+CHAMPSIM_PROBE_LITE=1} \
         "$bin" --warmup-instructions $WARMUP --simulation-instructions $SIM "$trace" \
         > "$OUT/$name.$kind.txt" 2> "$OUT/$name.$kind.err"; then
    gzip -1 -c "$OUT/$name.$kind.bin" > "$final.tmp" && mv "$final.tmp" "$final" && rm -f "$OUT/$name.$kind.bin"
    echo "done  $name $kind  $(date +%H:%M:%S)"
  else
    echo "FAIL  $name $kind (see $OUT/$name.$kind.err)"
  fi
}
export -f run_one
export PROBE BIG WARMUP SIM OUT

{ for t in traces/*.champsimtrace.xz; do echo "$t normal"; done
  for t in traces/*.champsimtrace.xz; do echo "$t big"; done; } |
  xargs -P "$PAR" -n 2 bash -c 'run_one "$@"' _
echo "classification runs finished"
