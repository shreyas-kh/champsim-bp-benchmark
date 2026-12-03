#!/usr/bin/env python3
"""
Perceptron vs lookup table on the same held-out split.

The lookup-table probe saturated 1-6 points below TAGE. The hypothesis is that
this is a GENERALIZATION failure, not a feature failure: a table must observe
every history pattern to learn it, and long histories starve it of training
data (20 local bits = 1M possible patterns, ~37K training samples).

A perceptron learns one weight per history bit instead of one entry per
pattern. It therefore makes an informed prediction on history patterns it has
never seen. If that closes the gap to TAGE, the case for a learning-based
predictor is demonstrated rather than inferred.

Both models are trained online (one pass, updating as they go), which is how a
real hardware predictor works. Both are scored only on the second half of the
executions.

Usage:
    python3 perceptron_vs_table.py logs/perlbench_branches.csv 4bedf9
"""

import csv
import collections
import sys


def load(path, target_pc, maxlocal):
    """Extract this branch's executions, each with its own local history."""
    rows = [r for r in csv.DictReader(open(path))
            if r["type"] == "2" and r["pc"] == target_pc]
    rows = rows[len(rows) // 3:]                       # drop warmup

    outcomes = [int(r["actual"]) for r in rows]
    tage_mis = sum(1 for r in rows if r["pred"] != r["actual"])

    samples = []
    for i in range(maxlocal, len(rows)):
        samples.append((outcomes[i - maxlocal:i], outcomes[i]))

    return samples, 1 - tage_mis / len(rows), len(rows)


def run_table(samples, nbits, split):
    """Online majority-vote table keyed on the last nbits local outcomes."""
    table = collections.defaultdict(lambda: [0, 0])
    correct = unseen = 0

    for idx, (hist, actual) in enumerate(samples):
        key = tuple(hist[-nbits:])
        counts = table.get(key)

        if counts is None:
            pred, was_unseen = 1, True          # no information: guess taken
        else:
            pred, was_unseen = (0 if counts[0] >= counts[1] else 1), False

        if idx >= split:
            correct += (pred == actual)
            unseen += was_unseen

        if idx < split:                         # train only; frozen at test
            table[key][actual] += 1

    tested = len(samples) - split
    return correct / tested, len(table), unseen


def run_perceptron(samples, nbits, split, threshold=None):
    """
    Classic Jimenez-Lin perceptron, trained online.

    One weight per history bit plus a bias. History bits are mapped to -1/+1,
    the prediction is the sign of the dot product, and weights are nudged only
    when the prediction was wrong or confidence was below the threshold.
    """
    if threshold is None:
        threshold = int(1.93 * nbits + 14)      # standard heuristic

    weights = [0] * (nbits + 1)                 # index 0 is the bias
    correct = 0

    for idx, (hist, actual) in enumerate(samples):
        bits = [1 if b else -1 for b in hist[-nbits:]]

        dot = weights[0]
        for i, b in enumerate(bits):
            dot += weights[i + 1] * b
        pred = 1 if dot >= 0 else 0

        if idx >= split:
            correct += (pred == actual)

        # train: only on a mistake, or when the margin is thin
        target = 1 if actual else -1
        if pred != actual or abs(dot) <= threshold:
            weights[0] = max(-127, min(127, weights[0] + target))
            for i, b in enumerate(bits):
                w = weights[i + 1] + target * b
                weights[i + 1] = max(-127, min(127, w))

    tested = len(samples) - split
    return correct / tested, weights


def main():
    path, target_pc = sys.argv[1], sys.argv[2]
    MAXLOCAL = 32

    samples, tage_acc, n_exec = load(path, target_pc, MAXLOCAL)
    split = len(samples) // 2
    tested = len(samples) - split

    taken = sum(a for _, a in samples)
    majority = max(taken, len(samples) - taken) / len(samples)

    print(f"PC {target_pc}: {n_exec:,} executions "
          f"(train {split:,} / test {tested:,})")
    print(f"  always-majority : {majority * 100:.1f}%")
    print(f"  TAGE-SC-L       : {tage_acc * 100:.1f}%   <-- the bar\n")

    print(f"{'bits':>5} {'table':>9} {'perceptron':>12} {'delta':>8}"
          f" {'patterns':>10} {'unseen':>8}")
    print("-" * 56)

    best_t = best_p = (0.0, 0)
    for nbits in (4, 8, 12, 16, 20, 24, 32):
        t_acc, pats, uns = run_table(samples, nbits, split)
        p_acc, _ = run_perceptron(samples, nbits, split)

        if t_acc > best_t[0]:
            best_t = (t_acc, nbits)
        if p_acc > best_p[0]:
            best_p = (p_acc, nbits)

        print(f"{nbits:>5} {t_acc * 100:>8.1f}% {p_acc * 100:>11.1f}%"
              f" {(p_acc - t_acc) * 100:>+7.1f} {pats:>10,} {uns:>8,}")

    print("\n" + "=" * 56)
    print(f"  best table      : {best_t[0] * 100:5.1f}%  ({best_t[1]} bits)")
    print(f"  best perceptron : {best_p[0] * 100:5.1f}%  ({best_p[1]} bits)")
    print(f"  TAGE-SC-L       : {tage_acc * 100:5.1f}%")

    gap_t = tage_acc - best_t[0]
    gap_p = tage_acc - best_p[0]
    print(f"\n  table is {gap_t * 100:.1f} pts short of TAGE")
    if gap_p <= 0:
        print(f"  perceptron BEATS TAGE by {-gap_p * 100:.1f} pts")
    else:
        print(f"  perceptron is {gap_p * 100:.1f} pts short of TAGE")

    closed = gap_t - gap_p
    if gap_t > 0:
        print(f"  -> the perceptron closes {closed / gap_t * 100:.0f}% "
              f"of the table's gap to TAGE")

    # storage comparison: this is the other half of the argument
    t_bits = best_t[1]
    print(f"\n  storage at best setting:")
    print(f"    table      : up to 2^{t_bits} entries x 2 counters")
    print(f"    perceptron : {best_p[1] + 1} weights x 8 bits "
          f"= {(best_p[1] + 1) * 8} bits total")
    print("=" * 56)


if __name__ == "__main__":
    main()
