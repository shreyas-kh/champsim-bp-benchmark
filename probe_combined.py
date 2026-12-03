#!/usr/bin/env python3
"""
Combined-feature probe.

Tests whether a predictor keyed on LOCAL history combined with GLOBAL history
(and/or path history) outperforms either feature alone, using honest held-out
evaluation: the table is built on the first half of the executions and scored
on the second half, which it never saw.

This is the question that determines the state representation for an RL
branch predictor: is feature combination worth the extra state bits?

Usage:
    python3 probe_combined.py logs/perlbench_branches.csv 4bedf9
"""

import csv
import collections
import sys


def build_and_score(samples, key_fn, split):
    """
    Build a majority-vote table on samples[:split], score on samples[split:].

    Returns (accuracy, n_patterns, n_unseen). Unseen contexts fall back to the
    global majority outcome from training - the same graceful degradation a
    real predictor would use when a table entry is missing.
    """
    table = collections.defaultdict(lambda: [0, 0])
    for s in samples[:split]:
        table[key_fn(s)][s["actual"]] += 1

    # fallback for contexts never seen during training
    train_taken = sum(s["actual"] for s in samples[:split])
    fallback = 1 if train_taken * 2 >= split else 0

    correct = unseen = 0
    for s in samples[split:]:
        key = key_fn(s)
        if key in table:
            counts = table[key]
            pred = 0 if counts[0] >= counts[1] else 1
        else:
            pred = fallback
            unseen += 1
        correct += (pred == s["actual"])

    tested = len(samples) - split
    return correct / tested, len(table), unseen


def main():
    path = sys.argv[1]
    target_pc = sys.argv[2]

    rows = [r for r in csv.DictReader(open(path))
            if r["type"] == "2" and r["pc"] == target_pc]
    rows = rows[len(rows) // 3:]          # drop warmup

    if len(rows) < 500:
        print(f"WARNING: only {len(rows)} executions - results unreliable.\n")

    outcomes = [int(r["actual"]) for r in rows]
    tage_mis = sum(1 for r in rows if r["pred"] != r["actual"])
    tage_acc = 1 - tage_mis / len(rows)

    # Each sample carries its own local history (previous outcomes of THIS
    # branch), the global history, and the path history at that point.
    MAXLOCAL = 20
    samples = []
    for i in range(MAXLOCAL, len(rows)):
        samples.append({
            "local": tuple(outcomes[i - MAXLOCAL:i]),
            "ghr": int(rows[i]["ghr"], 16),
            "phist": int(rows[i]["phist"], 16),
            "actual": outcomes[i],
        })

    split = len(samples) // 2
    majority = max(sum(outcomes), len(outcomes) - sum(outcomes)) / len(outcomes)

    print(f"PC {target_pc}: {len(rows):,} executions "
          f"(train {split:,} / test {len(samples) - split:,})")
    print(f"  always-majority baseline : {majority * 100:.1f}%")
    print(f"  TAGE-SC-L actual         : {tage_acc * 100:.1f}%   <-- the bar\n")

    # ---- single features ---------------------------------------------------
    print("LOCAL history alone:")
    best_local = (0, 0)
    for n in (4, 8, 12, 16, 20):
        acc, pats, uns = build_and_score(
            samples, lambda s, n=n: s["local"][-n:], split)
        if acc > best_local[0]:
            best_local = (acc, n)
        print(f"  {n:>2} bits : {acc * 100:5.1f}%   "
              f"({pats:,} patterns, {uns:,} unseen)")

    print("\nGLOBAL history alone:")
    best_global = (0, 0)
    for g in (8, 16, 32, 64):
        mask = (1 << g) - 1 if g < 64 else (1 << 64) - 1
        acc, pats, uns = build_and_score(
            samples, lambda s, m=mask: s["ghr"] & m, split)
        if acc > best_global[0]:
            best_global = (acc, g)
        print(f"  {g:>2} bits : {acc * 100:5.1f}%   "
              f"({pats:,} patterns, {uns:,} unseen)")

    # ---- combinations ------------------------------------------------------
    print("\nLOCAL + GLOBAL combined:")
    best_combo = (0, None)
    for n in (4, 8, 12, 16):
        for g in (4, 8, 16):
            mask = (1 << g) - 1
            acc, pats, uns = build_and_score(
                samples,
                lambda s, n=n, m=mask: (s["local"][-n:], s["ghr"] & m),
                split)
            if acc > best_combo[0]:
                best_combo = (acc, f"{n} local + {g} global")
            print(f"  {n:>2} local + {g:>2} global : {acc * 100:5.1f}%   "
                  f"({pats:,} patterns, {uns:,} unseen)")

    print("\nLOCAL + PATH history combined:")
    for n in (8, 12, 16):
        for p in (8, 16):
            mask = (1 << p) - 1
            acc, pats, uns = build_and_score(
                samples,
                lambda s, n=n, m=mask: (s["local"][-n:], s["phist"] & m),
                split)
            if acc > best_combo[0]:
                best_combo = (acc, f"{n} local + {p} path")
            print(f"  {n:>2} local + {p:>2} path   : {acc * 100:5.1f}%   "
                  f"({pats:,} patterns, {uns:,} unseen)")

    # ---- verdict -----------------------------------------------------------
    print("\n" + "=" * 58)
    print(f"  best local only  : {best_local[0] * 100:5.1f}%  "
          f"({best_local[1]} bits)")
    print(f"  best global only : {best_global[0] * 100:5.1f}%  "
          f"({best_global[1]} bits)")
    print(f"  best combined    : {best_combo[0] * 100:5.1f}%  ({best_combo[1]})")
    print(f"  TAGE-SC-L        : {tage_acc * 100:5.1f}%")

    gain = best_combo[0] - max(best_local[0], best_global[0])
    print(f"\n  combination gains {gain * 100:+.1f} pts over the best "
          f"single feature")
    if best_combo[0] > tage_acc:
        print(f"  BEATS TAGE by {(best_combo[0] - tage_acc) * 100:.1f} pts")
    else:
        print(f"  short of TAGE by {(tage_acc - best_combo[0]) * 100:.1f} pts")
    print("=" * 58)

    print("\nNote: pattern counts near the training size indicate memorization;")
    print("trust configurations where patterns << training samples.")


if __name__ == "__main__":
    main()
