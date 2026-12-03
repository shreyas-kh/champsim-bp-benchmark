#!/usr/bin/env python3
"""
Concentration study: does a small set of static branches account for most of
TAGE-SC-L's direction mispredictions, consistently across benchmarks and
SimPoints?

Reads results/tage_sweep/<trace>.summary.csv (per-PC counts from the logger)
and <trace>.txt (ChampSim output), and reports per trace:

  k50/k80/k90  fewest static branches covering 50/80/90% of mispredictions
  k90%         k90 as a share of all executed static conditional branches
  top1/top10   share of mispredictions from the 1 / 10 worst branches
  gini         inequality of mispredictions across executed branches
               (0 = spread evenly, 1 = all concentrated in one branch)
  tgt%         share of ChampSim's conditional mispredictions caused by
               BTB target misses rather than TAGE's direction output

It then measures cross-SimPoint transfer: what fraction of SimPoint B's
mispredictions is covered by SimPoint A's top-10 branches. SimPoints of one
benchmark come from the same binary, so PCs are directly comparable.

Outputs:
  terminal table
  results/csv/concentration.csv
  results/concentration_lorenz.png   (only if matplotlib is installed)

Usage:
  python3 concentration.py [results/tage_sweep]

Complexity: O(P log P) per trace for P static branches (a sort); negligible.
"""

import csv
import glob
import os
import re
import statistics
import sys
from itertools import permutations

DIR = sys.argv[1] if len(sys.argv) > 1 else "results/tage_sweep"


# ----------------------------------------------------------------- loading --

def load_summary(path):
    """Per-PC rows from the logger's summary file, skipping '#' comments."""
    with open(path) as f:
        lines = [line for line in f if not line.startswith("#")]
    return [(r["pc"], int(r["exec"]), int(r["mispred"]))
            for r in csv.DictReader(lines)]


def load_run(path):
    """IPC, simulated instructions, and reported conditional MPKI."""
    txt = open(path).read()
    m = re.search(r"CPU 0 cumulative IPC: ([\d.]+) instructions: (\d+)", txt)
    c = re.search(r"BRANCH_CONDITIONAL:\s*([\d.]+)", txt)
    if not m or not c:
        return None
    return float(m.group(1)), int(m.group(2)), float(c.group(1))


# ----------------------------------------------------------------- metrics --

def k_for(mis_desc, total, frac):
    """Fewest branches (taken worst-first) whose mispredictions reach frac."""
    cum = 0
    for i, m in enumerate(mis_desc, 1):
        cum += m
        if cum >= frac * total:
            return i
    return len(mis_desc)


def gini(values):
    """Gini coefficient; values need not be sorted."""
    xs = sorted(values)
    n, s = len(xs), sum(xs)
    if n == 0 or s == 0:
        return 0.0
    weighted = sum((i + 1) * x for i, x in enumerate(xs))
    return 2 * weighted / (n * s) - (n + 1) / n


def split_name(name):
    """'600.perlbench_s-210B' -> ('perlbench', '210B')."""
    body = name.split(".", 1)[1]
    bench, sp = body.split("_s-", 1)
    return bench, sp


# -------------------------------------------------------------------- main --

def main():
    traces = []
    for spath in sorted(glob.glob(os.path.join(DIR, "*.summary.csv"))):
        name = os.path.basename(spath).replace(".summary.csv", "")
        run = load_run(os.path.join(DIR, name + ".txt"))
        if run is None:
            print(f"warning: could not parse output for {name}, skipping")
            continue
        ipc, instr, rep_mpki = run
        rows = load_summary(spath)

        mis = {pc: m for pc, _, m in rows}
        mis_desc = sorted(mis.values(), reverse=True)
        total = sum(mis_desc)
        n_pcs = len(rows)
        bench, sp = split_name(name)

        dir_mpki = total / instr * 1000
        tgt = (rep_mpki - dir_mpki) / rep_mpki * 100 if rep_mpki > 0 else 0.0

        if total == 0:
            k50 = k80 = k90 = 0
            top1 = top10 = 0.0
        else:
            k50 = k_for(mis_desc, total, 0.5)
            k80 = k_for(mis_desc, total, 0.8)
            k90 = k_for(mis_desc, total, 0.9)
            top1 = mis_desc[0] / total * 100
            top10 = sum(mis_desc[:10]) / total * 100

        traces.append(dict(
            name=name, bench=bench, sp=sp, ipc=ipc, pcs=n_pcs,
            mispred=total, dir_mpki=dir_mpki, tgt=tgt,
            k50=k50, k80=k80, k90=k90,
            k90_pct=(k90 / n_pcs * 100) if n_pcs else 0.0,
            top1=top1, top10=top10, gini=gini(mis.values()),
            mis=mis, mis_desc=mis_desc,
            top10_set={pc for pc, _ in sorted(mis.items(),
                                               key=lambda kv: -kv[1])[:10]},
        ))

    if not traces:
        print(f"no summaries found in {DIR}")
        return

    # sort by benchmark, then SimPoint numerically
    traces.sort(key=lambda t: (t["name"].split(".")[0],
                               int(t["sp"].rstrip("B"))))

    # ---- per-trace table
    hdr = (f"{'trace':<24}{'PCs':>6}{'mispred':>9}{'dirMPKI':>9}{'tgt%':>6}"
           f"{'k50':>5}{'k80':>5}{'k90':>5}{'k90%':>7}"
           f"{'top1':>7}{'top10':>7}{'gini':>6}{'IPC':>7}")
    print(hdr)
    print("-" * len(hdr))
    for t in traces:
        print(f"{t['name']:<24}{t['pcs']:>6}{t['mispred']:>9,}"
              f"{t['dir_mpki']:>9.3f}{t['tgt']:>5.1f}%"
              f"{t['k50']:>5}{t['k80']:>5}{t['k90']:>5}{t['k90_pct']:>6.1f}%"
              f"{t['top1']:>6.1f}%{t['top10']:>6.1f}%{t['gini']:>6.2f}"
              f"{t['ipc']:>7.3f}")

    # ---- aggregates
    def stat(key):
        vals = [t[key] for t in traces]
        return statistics.median(vals), min(vals), max(vals)

    print(f"\nacross {len(traces)} traces   (median  [min, max])")
    for key, label, fmt in [("k90", "k90 (branches)", "{:.0f}"),
                            ("k90_pct", "k90 (% of static)", "{:.1f}%"),
                            ("top10", "top-10 coverage", "{:.1f}%"),
                            ("gini", "gini", "{:.2f}"),
                            ("tgt", "target/BTB share", "{:.1f}%")]:
        med, lo, hi = stat(key)
        print(f"  {label:<20} {fmt.format(med):>8}   "
              f"[{fmt.format(lo)}, {fmt.format(hi)}]")

    # ---- cross-SimPoint transfer
    by_bench = {}
    for t in traces:
        by_bench.setdefault(t["bench"], []).append(t)

    print("\ncross-SimPoint transfer: share of B's mispredictions covered "
          "by A's top-10 PCs")
    transfer_rows = []
    for bench, ts in by_bench.items():
        if len(ts) < 2:
            print(f"  {bench:<12} only one SimPoint, no transfer measured")
            continue
        covers = []
        for a, b in permutations(ts, 2):
            tot_b = b["mispred"]
            cov = (sum(b["mis"].get(pc, 0) for pc in a["top10_set"]) / tot_b
                   * 100) if tot_b else 0.0
            covers.append(cov)
            transfer_rows.append((bench, a["sp"], b["sp"], cov))
        print(f"  {bench:<12} mean {statistics.mean(covers):5.1f}%   "
              f"min {min(covers):5.1f}%   ({len(covers)} ordered pairs)")

    # ---- CSV
    os.makedirs("results/csv", exist_ok=True)
    out_csv = "results/csv/concentration.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trace", "benchmark", "simpoint", "static_pcs",
                    "mispredictions", "direction_mpki", "target_share_pct",
                    "k50", "k80", "k90", "k90_pct_of_static",
                    "top1_pct", "top10_pct", "gini", "ipc"])
        for t in traces:
            w.writerow([t["name"], t["bench"], t["sp"], t["pcs"],
                        t["mispred"], f"{t['dir_mpki']:.4f}",
                        f"{t['tgt']:.2f}", t["k50"], t["k80"], t["k90"],
                        f"{t['k90_pct']:.2f}", f"{t['top1']:.2f}",
                        f"{t['top10']:.2f}", f"{t['gini']:.3f}",
                        f"{t['ipc']:.4f}"])
    print(f"\nwrote {out_csv}")

    # ---- Lorenz-style plot (optional)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot "
              "(pip3 install matplotlib to enable)")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    cmap = plt.get_cmap("tab10")
    colours = {b: cmap(i % 10) for i, b in enumerate(by_bench)}
    labelled = set()

    for t in traces:
        if t["mispred"] == 0:
            continue
        cum, run = [], 0
        for m in t["mis_desc"]:
            run += m
            cum.append(run / t["mispred"])
        xs = range(1, len(cum) + 1)
        label = t["bench"] if t["bench"] not in labelled else None
        labelled.add(t["bench"])
        c = colours[t["bench"]]
        ax1.plot(xs, cum, color=c, lw=1.2, alpha=0.8, label=label)
        ax2.plot([x / t["pcs"] * 100 for x in xs], cum,
                 color=c, lw=1.2, alpha=0.8)

    for ax in (ax1, ax2):
        ax.axhline(0.9, ls="--", lw=0.8, color="grey")
        ax.set_ylabel("cumulative share of mispredictions")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    ax1.set_xscale("log")
    ax1.set_xlabel("number of static branches (worst first, log scale)")
    ax1.set_title("How many branches cover the mispredictions?")
    ax2.set_xlabel("% of executed static conditional branches")
    ax2.set_title("As a share of the program's branches")
    ax1.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    out_png = "results/concentration_lorenz.png"
    fig.savefig(out_png, dpi=150)
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
