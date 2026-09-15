#!/bin/bash
# Parses results/alderlake/<predictor>/<benchmark>.txt into a CSV.
# Predictor comes from the directory name, so multi-underscore
# names (hashed_perceptron, tage_sc_l) parse correctly.

OUT=results/csv/alderlake_results.csv
mkdir -p results/csv
echo "Predictor,Benchmark,IPC,Accuracy,MPKI,ROB_At_Mispredict" > $OUT

for dir in results/alderlake/*/; do
  predictor=$(basename "$dir")
  for file in "$dir"*.txt; do
    [ -e "$file" ] || continue
    bench=$(basename "$file" .txt)

    ipc=$(grep "CPU 0 cumulative IPC" "$file" | tail -1 | awk '{print $5}')
    line=$(grep "Branch Prediction Accuracy" "$file" | tail -1)
    acc=$(echo "$line" | sed -E 's/.*Accuracy: ([0-9.]+)%.*/\1/')
    mpki=$(echo "$line" | sed -E 's/.*MPKI: ([0-9.]+).*/\1/')
    rob=$(echo "$line" | sed -E 's/.*Mispredict: ([0-9.]+).*/\1/')

    echo "$predictor,$bench,$ipc,$acc,$mpki,$rob" >> $OUT
  done
done

column -s, -t < $OUT
echo ""
echo "Written to $OUT"
