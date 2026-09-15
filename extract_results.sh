#!/bin/bash

mkdir -p results/csv

echo "Benchmark,Predictor,IPC,Branch_Accuracy,MPKI,ROB_Occupancy" > results/csv/baseline_results.csv

for file in results/raw/*.txt
do
    filename=$(basename "$file" .txt)

    # Extract predictor: everything before first underscore
    # But hashed_perceptron has underscore, so use known predictor list to match
    predictor=""
    for p in "hashed_perceptron" "bimodal" "gshare" "perceptron" "tage"; do
        if [[ "$filename" == ${p}_* ]]; then
            predictor="$p"
            break
        fi
    done

    # Extract benchmark: strip predictor prefix
    benchmark="${filename#${predictor}_}"

    # IPC
    ipc=$(grep "CPU 0 cumulative IPC:" "$file" | tail -1 | awk '{print $5}')

    # Branch Accuracy - line format: "CPU 0 Branch Prediction Accuracy: 97.49% MPKI: 3.477 ..."
    accuracy=$(grep "Branch Prediction Accuracy:" "$file" | awk '{print $6}' | tr -d '%')

    # MPKI - same line
    mpki=$(grep "Branch Prediction Accuracy:" "$file" | awk '{print $8}')

    # ROB Occupancy - same line
    rob=$(grep "Branch Prediction Accuracy:" "$file" | awk '{print $NF}')

    echo "$benchmark,$predictor,$ipc,$accuracy,$mpki,$rob" >> results/csv/baseline_results.csv
done

echo "CSV generated at results/csv/baseline_results.csv"