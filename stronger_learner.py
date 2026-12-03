#!/usr/bin/env python3
"""
Stage C, part 3: can a stronger learner get more out of branch history than
TAGE-SC-L does?

The simple lookup tables in branch_profile.py never beat TAGE on mcf's hard
branches, but a table is a weak learner: it needs every pattern observed and
cannot combine features. This script trains stronger OFFLINE models on long
history, with the same temporal split (first half train, second half test):

  logistic    logistic regression on the history bits (linear, like a
              perceptron but trained offline to convergence)
  trees       gradient-boosted decision trees on the history bits
              (nonlinear: captures interactions such as XOR)
  trees+TAGE  the same, with TAGE's own prediction as an extra input.
              This is the augment design: an auxiliary model that sees
              TAGE's guess and learns when to overrule it.

Inputs per execution (128 binary features):
  local  32 bits  the branch's own previous outcomes
  global 64 bits  outcomes of all recent conditional branches
  path   32 bits  hash of recent branch addresses

Reading the result:
  trees >= TAGE + ~2 pts       history holds information TAGE is not using:
                               a learning-based predictor has a real target
  trees+TAGE clearly > TAGE    an auxiliary corrector on top of TAGE could help
  neither beats TAGE           history is exhausted for this branch

These are offline upper bounds for a history-based learner, like BranchNet's
role in the literature, not hardware designs. The model is trained on one
part of the run and tested on a later part, so behaviour that drifts over
time can hurt it where an online predictor would adapt.

Usage:
  python3 stronger_learner.py results/stagec/605.mcf_s-994B.log.csv [pc ...]
  (no PCs = every branch in the log with at least MIN_EXEC executions)

Needs:  pip3 install scikit-learn
Outputs: terminal table, results/stagec/<trace>.learners.csv
Complexity: histogram-based trees are ~O(n * f * iterations) per branch for
n executions and f = 128 features; seconds to a minute per branch.
"""

import csv
import os
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

L, G, P = 32, 64, 32          # local / global / path history bits
MIN_EXEC = 5000


def load(path, only):
    """Per-PC lists of (actual, TAGE prediction, ghr, phist), in order."""
    data = {}
    with open(path) as f:
        rd = csv.reader(f)
        header = next(rd)
        ix = {k: n for n, k in enumerate(header)}
        for row in rd:
            if len(row) != len(header) or row[ix["type"]] != "2":
                continue                        # truncated line or not conditional
            pc = row[ix["pc"]]
            if only and pc not in only:
                continue
            d = data.setdefault(pc, ([], [], [], []))
            d[0].append(int(row[ix["actual"]]))
            d[1].append(int(row[ix["pred"]]))
            d[2].append(int(row[ix["ghr"]], 16))
            d[3].append(int(row[ix["phist"]], 16))
    return data


def int_bits(values, n):
    """Low n bits of each integer as a 0/1 column matrix."""
    v = np.array(values, dtype=np.uint64)
    shifts = np.arange(n, dtype=np.uint64)
    return ((v[:, None] >> shifts) & np.uint64(1)).astype(np.uint8)


def local_bits(y, n):
    """Column j = this branch's outcome j+1 executions ago."""
    out = np.zeros((len(y), n), dtype=np.uint8)
    for j in range(n):
        out[j + 1:, j] = y[: len(y) - j - 1]
    return out


def main():
    path = sys.argv[1]
    only = set(sys.argv[2:])
    trace = os.path.basename(path).replace(".log.csv", "")

    t0 = time.time()
    data = load(path, only)
    print(f"{trace}: loaded {len(data)} branches in {time.time() - t0:.0f}s\n")

    hdr = (f"{'PC':<9}{'execs':>10}{'majority':>10}{'TAGE':>8}{'logistic':>10}"
           f"{'trees':>8}{'trees+TAGE':>12}{'best vs TAGE':>14}{'of TAGE misses':>16}")
    print(hdr)
    print("-" * len(hdr))

    rows = []
    for pc, (act, pred, ghr, phist) in sorted(data.items(), key=lambda kv: -len(kv[1][0])):
        if len(act) < MIN_EXEC:
            continue
        y = np.array(act, dtype=np.uint8)
        t = np.array(pred, dtype=np.uint8)
        X = np.hstack([local_bits(y, L), int_bits(ghr, G), int_bits(phist, P)])

        # drop executions whose local history is incomplete
        X, y, t = X[L:], y[L:], t[L:]
        split = len(y) // 2
        Xtr, Xte, ytr, yte = X[:split], X[split:], y[:split], y[split:]
        ttr, tte = t[:split], t[split:]

        maj_dir = 1 if ytr.mean() >= 0.5 else 0
        majority = float((yte == maj_dir).mean())
        tage = float((tte == yte).mean())

        if len(np.unique(ytr)) < 2:
            print(f"{pc:<9}{len(act):>10,}  training half has one outcome only, skipped")
            continue

        lr = LogisticRegression(max_iter=500)
        lr.fit(Xtr, ytr)
        acc_lr = float(lr.score(Xte, yte))

        gb = HistGradientBoostingClassifier(max_iter=300, max_leaf_nodes=63, random_state=0)
        gb.fit(Xtr, ytr)
        acc_gb = float(gb.score(Xte, yte))

        Xtr_t = np.hstack([Xtr, ttr[:, None]])
        Xte_t = np.hstack([Xte, tte[:, None]])
        gbt = HistGradientBoostingClassifier(max_iter=300, max_leaf_nodes=63, random_state=0)
        gbt.fit(Xtr_t, ytr)
        acc_gbt = float(gbt.score(Xte_t, yte))

        best = max(acc_lr, acc_gb, acc_gbt)
        gap = (best - tage) * 100
        # share of TAGE's test-half mispredictions the best model removes
        removed = (best - tage) / (1 - tage) * 100 if tage < 1 and best > tage else 0.0

        print(f"{pc:<9}{len(act):>10,}{majority * 100:>9.1f}%{tage * 100:>7.1f}%"
              f"{acc_lr * 100:>9.1f}%{acc_gb * 100:>7.1f}%{acc_gbt * 100:>11.1f}%"
              f"{gap:>+13.1f}{removed:>15.1f}%")

        rows.append(dict(pc=pc, executions=len(act), majority=round(majority * 100, 2),
                         tage=round(tage * 100, 2), logistic=round(acc_lr * 100, 2),
                         trees=round(acc_gb * 100, 2), trees_tage=round(acc_gbt * 100, 2),
                         best_vs_tage=round(gap, 2), tage_misses_removed_pct=round(removed, 2)))

    if rows:
        os.makedirs("results/stagec", exist_ok=True)
        dst = f"results/stagec/{trace}.learners.csv"
        with open(dst, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {dst}  ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
