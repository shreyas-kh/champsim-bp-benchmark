#!/usr/bin/env python3
"""
Stage C, part 1: what predicts TAGE's hardest branches?

Reads a PC-filtered branch log (results/stagec/<trace>.log.csv, columns
seq,pc,type,target,pred,actual,ghr,phist) and, for each logged branch:

  profile   executions, taken rate, TAGE mispredictions, flip rate (how often
            the outcome differs from the previous execution), mean run
            lengths of taken / not-taken, loop-like (backward target) or not
  features  held-out accuracy of a lookup table keyed on
              local history  - the branch's own previous outcomes
              global history - outcomes of all recent conditional branches
              path history   - a hash of recent branch addresses
              local + global
            trained on the first half of the executions, tested on the
            second half; TAGE is scored on the same test half

'*' marks a table with more than one distinct pattern per 10 training
samples: it is memorising, so its accuracy is inflated. The "best reliable"
line ignores those.

It also cross-checks the log against the per-PC summary from the sweep.
Both come from the same deterministic run window, so mispredictions must
match exactly; a mismatch means the log is not trustworthy.

Usage:
  python3 branch_profile.py results/stagec/605.mcf_s-994B.log.csv

Outputs: terminal report, results/stagec/<trace>.profile.csv
Complexity: O(E * F) for E logged executions and F feature settings (~25).
"""

import collections
import csv
import os
import sys

MAXL = 24                                   # longest local history tested
LOCAL = (4, 8, 12, 16, 20, 24)
GLOBAL = (8, 16, 32, 64)
PATH = (8, 16, 32)
COMBO = [(l, g) for l in (4, 8, 12) for g in (8, 16, 32)]
MEMO = 0.10                                 # patterns per training sample


def heldout(keys, ys, split):
    """Batch-train a majority-vote table on [0, split), score on the rest.

    Unseen patterns fall back to the training majority, as a real table
    would with a missing entry. Returns (accuracy, patterns / train size).
    """
    table = collections.defaultdict(lambda: [0, 0])
    for k, y in zip(keys[:split], ys[:split]):
        table[k][y] += 1
    fallback = 1 if 2 * sum(ys[:split]) >= split else 0
    correct = 0
    for k, y in zip(keys[split:], ys[split:]):
        c = table.get(k)                    # .get does not insert
        pred = fallback if c is None else (1 if c[1] > c[0] else 0)
        correct += pred == y
    return correct / (len(ys) - split), len(table) / split


def mean_runs(y):
    """Mean length of consecutive runs of taken (1) and not-taken (0)."""
    runs = {0: [], 1: []}
    cur, length = y[0], 1
    for v in y[1:]:
        if v == cur:
            length += 1
        else:
            runs[cur].append(length)
            cur, length = v, 1
    runs[cur].append(length)

    def avg(xs):
        return sum(xs) / len(xs) if xs else 0.0

    return avg(runs[1]), avg(runs[0])


def main():
    path = sys.argv[1]
    trace = os.path.basename(path).replace(".log.csv", "")

    by_pc = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r["type"] == "2":                # conditional branches only
            by_pc[r["pc"]].append(r)
    if not by_pc:
        sys.exit(f"no conditional branches in {path}")

    summary = {}
    spath = f"results/tage_sweep/{trace}.summary.csv"
    if os.path.exists(spath):
        lines = [l for l in open(spath) if not l.startswith("#")]
        summary = {r["pc"]: int(r["mispred"]) for r in csv.DictReader(lines)}

    def mispredicts(pc):
        return sum(r["pred"] != r["actual"] for r in by_pc[pc])

    print(f"{trace}: {len(by_pc)} branches logged\n")
    out = []

    for pc in sorted(by_pc, key=lambda k: -mispredicts(k)):
        rows = by_pc[pc]
        y = [int(r["actual"]) for r in rows]
        p = [int(r["pred"]) for r in rows]
        n = len(y)
        if n < 2 * MAXL + 200:
            print(f"PC {pc}: only {n} executions, skipped\n")
            continue

        mis = sum(a != b for a, b in zip(y, p))
        flips = sum(y[i] != y[i - 1] for i in range(1, n)) / (n - 1)
        run_t, run_n = mean_runs(y)
        tgt = next((int(r["target"], 16) for r in rows if r["actual"] == "1"), 0)
        shape = "backward (loop-like)" if tgt and tgt < int(pc, 16) else "forward"

        if pc in summary:
            check = ("matches sweep" if summary[pc] == mis
                     else f"MISMATCH: sweep says {summary[pc]:,}")
        else:
            check = "no sweep summary to check"

        # local history as an integer, bit 0 = the previous outcome
        lh, h, mask = [], 0, (1 << MAXL) - 1
        for v in y:
            lh.append(h)
            h = ((h << 1) | v) & mask
        gh = [int(r["ghr"], 16) for r in rows]
        ph = [int(r["phist"], 16) for r in rows]

        # skip the first MAXL executions so every local history is complete
        ys, ps = y[MAXL:], p[MAXL:]
        lh, gh, ph = lh[MAXL:], gh[MAXL:], ph[MAXL:]
        split = len(ys) // 2
        tage = sum(a == b for a, b in zip(ys[split:], ps[split:])) / (len(ys) - split)

        res = []                            # (family, setting, acc, memorising)
        for l in LOCAL:
            m = (1 << l) - 1
            acc, ratio = heldout([x & m for x in lh], ys, split)
            res.append(("local", str(l), acc, ratio > MEMO))
        for g in GLOBAL:
            m = (1 << g) - 1
            acc, ratio = heldout([x & m for x in gh], ys, split)
            res.append(("global", str(g), acc, ratio > MEMO))
        for b in PATH:
            m = (1 << b) - 1
            acc, ratio = heldout([x & m for x in ph], ys, split)
            res.append(("path", str(b), acc, ratio > MEMO))
        for l, g in COMBO:
            ml, mg = (1 << l) - 1, (1 << g) - 1
            acc, ratio = heldout([(a & ml, c & mg) for a, c in zip(lh, gh)], ys, split)
            res.append(("local+global", f"{l}+{g}", acc, ratio > MEMO))

        print(f"PC {pc}   executions {n:,}   taken {sum(y) / n * 100:.1f}%   "
              f"flips {flips * 100:.1f}%   mean runs T {run_t:.1f} / N {run_n:.1f}   {shape}")
        print(f"  TAGE: {mis:,} mispredictions ({mis / n * 100:.1f}%; {check}); "
              f"test-half accuracy {tage * 100:.1f}%")
        for fam in ("local", "global", "path", "local+global"):
            cells = "  ".join(f"{s}:{a * 100:.1f}{'*' if memo else ''}"
                              for f_, s, a, memo in res if f_ == fam)
            print(f"  {fam:<13} {cells}")

        reliable = [x for x in res if not x[3]]
        if reliable:
            fam, setting, acc, _ = max(reliable, key=lambda x: x[2])
            gap = (acc - tage) * 100
            print(f"  best reliable table: {fam} {setting} = {acc * 100:.1f}%  "
                  f"({gap:+.1f} pts vs TAGE)\n")
        else:
            fam, setting, acc, gap = "-", "-", 0.0, 0.0
            print("  every table memorises: not enough executions\n")

        out.append(dict(pc=pc, executions=n, taken_pct=round(sum(y) / n * 100, 2),
                        flip_pct=round(flips * 100, 2), run_taken=round(run_t, 2),
                        run_not_taken=round(run_n, 2), shape=shape,
                        tage_mispred=mis, tage_test_acc=round(tage * 100, 2),
                        best_feature=f"{fam} {setting}", best_acc=round(acc * 100, 2),
                        gap_vs_tage=round(gap, 2)))

    if out:
        print(f"{'PC':<10}{'execs':>10}{'TAGE':>8}{'best reliable table':>24}{'acc':>8}{'vs TAGE':>9}")
        for r in out:
            print(f"{r['pc']:<10}{r['executions']:>10,}{r['tage_test_acc']:>7.1f}%"
                  f"{r['best_feature']:>24}{r['best_acc']:>7.1f}%{r['gap_vs_tage']:>+8.1f}")
        os.makedirs("results/stagec", exist_ok=True)
        dst = f"results/stagec/{trace}.profile.csv"
        with open(dst, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
        print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
