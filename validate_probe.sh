#!/bin/bash
# Quick checks on perlbench (10M warmup + 5M measured), about 5 minutes.
#  1. logging OFF reproduces the old binary's IPC exactly  (patch changed nothing)
#  2. logging ON  gives the same IPC again                  (logging changes nothing)
#  3. the probe's misprediction count equals the per-PC summary
#  4. the big-TAGE run lines up record-for-record with the normal one
# Run from ~/champsim_tage_new.
set -u
T=traces/600.perlbench_s-210B.champsimtrace.xz
V=results/classify/validate
W=10000000; S=5000000
mkdir -p "$V"
ARGS="--warmup-instructions $W --simulation-instructions $S $T"
ipc() { grep -m1 "CPU 0 cumulative IPC" "$1" | awk '{print $5}'; }

echo "running 4 short simulations in parallel..."
demo/champsim_tage_stagec $ARGS > "$V/ref.txt" 2>&1 &
demo/champsim_tage_probe  $ARGS > "$V/off.txt" 2>&1 &
CHAMPSIM_LOG_SKIP=$W CHAMPSIM_BRANCH_SUMMARY=$V/sum.csv CHAMPSIM_BRANCH_BIN=$V/probe.bin \
  demo/champsim_tage_probe $ARGS > "$V/on.txt" 2> "$V/on.err" &
CHAMPSIM_LOG_SKIP=$W CHAMPSIM_BRANCH_SUMMARY=$V/big_sum.csv CHAMPSIM_PROBE_LITE=1 CHAMPSIM_BRANCH_BIN=$V/big.bin \
  demo/champsim_tage_big $ARGS > "$V/big.txt" 2> "$V/big.err" &
wait

R=$(ipc "$V/ref.txt"); O=$(ipc "$V/off.txt"); N=$(ipc "$V/on.txt"); B=$(ipc "$V/big.txt")
echo "IPC  old binary $R | probe, logging off $O | probe, logging on $N | big TAGE $B"
if [ "$R" = "$O" ] && [ "$O" = "$N" ]; then echo "IPC check: PASS (identical)"; else echo "IPC check: FAIL, send me this output"; fi
cat "$V/on.err"
python3 read_probe.py "$V/probe.bin" --summary "$V/sum.csv" --big "$V/big.bin"
