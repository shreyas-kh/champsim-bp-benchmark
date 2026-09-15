#!/bin/bash
# Re-runs all four predictors on the same Alder Lake-style config
# (deep pipeline, realistic mispredict cost, prefetchers disabled)
# so IPC differences reflect branch prediction only.
#
# No `set -e`: a failed run is logged and the sweep continues.

WARMUP=10000000
SIM=50000000

predictors=("bimodal" "gshare" "hashed_perceptron" "tage_sc_l")
benchmarks=(
  "600.perlbench_s-210B.champsimtrace.xz"
  "602.gcc_s-734B.champsimtrace.xz"
  "605.mcf_s-472B.champsimtrace.xz"
)

FAILED=""

for predictor in "${predictors[@]}"; do
  echo "=== Building $predictor ==="
  rm -rf .csconfig
  if ! ./config.sh configs/${predictor}_alderlake.json > /dev/null 2>&1; then
    echo "!! config failed: $predictor"; FAILED="$FAILED ${predictor}:config"; continue
  fi
  if ! make -j4 > /dev/null 2>&1; then
    echo "!! build failed: $predictor"; FAILED="$FAILED ${predictor}:build"; continue
  fi

  mkdir -p results/alderlake/${predictor}

  for bench in "${benchmarks[@]}"; do
    short=$(basename "$bench" .champsimtrace.xz)
    echo "--- $predictor / $short  ($(date +%H:%M:%S)) ---"
    if bin/champsim \
         --warmup-instructions $WARMUP \
         --simulation-instructions $SIM \
         traces/$bench \
         > results/alderlake/${predictor}/${short}.txt 2>&1; then
      grep -h "Branch Prediction Accuracy" results/alderlake/${predictor}/${short}.txt
    else
      echo "!! run failed: $predictor / $short"
      FAILED="$FAILED ${predictor}/${short}"
    fi
  done
done

echo "=================================="
if [ -z "$FAILED" ]; then
  echo "All 12 runs complete."
else
  echo "Completed with failures:$FAILED"
fi
