#!/usr/bin/env python3
"""
Headroom limit study analysis.

For each trace, compares perfect direction prediction of the top-k TAGE-
mispredicted branches (k = 5, 10, 20) and of every branch (k = all) against
plain TAGE-SC-L (k = 0). Reports conditional MPKI (ChampSim's count, which
still includes BTB target misses), IPC, IPC gain over the baseline, and the
share of the k=all ceiling that each k captures.

Outputs: terminal table, results/csv/headroom.csv, results/headroom_gain.png
(plot only if matplotlib is installed).
"""
import csv, os, re

DIR = "results/headroom"
TRACES = ["600.perlbench_s-210B", "620.omnetpp_s-141B", "605.mcf_s-994B",
          "657.xz_s-4994B", "641.leela_s-1083B", "631.deepsjeng_s-928B"]
KS = ["0", "5", "10", "20", "all"]

def parse(path):
    txt = open(path).read()
    m = re.search(r"^CPU 0 cumulative IPC: ([\d.]+) instructions: (\d+)", txt, re.M)
    c = re.search(r"BRANCH_CONDITIONAL:\s*([\d.]+)", txt)
    return float(m.group(1)), float(c.group(1))

def short(t):
    bench, sp = t.split(".", 1)[1].split("_s-")
    return f"{bench}-{sp}"

rows = []
print(f"{'trace':<18}{'k':>5}{'condMPKI':>10}{'MPKI cut':>10}{'IPC':>8}{'IPC gain':>10}{'of ceiling':>12}")
print("-" * 73)
for t in TRACES:
    base_ipc, base_mpki = parse(f"{DIR}/{t}.k0.txt")
    all_ipc, _ = parse(f"{DIR}/{t}.kall.txt")
    for k in KS:
        ipc, mpki = parse(f"{DIR}/{t}.k{k}.txt")
        gain = (ipc / base_ipc - 1) * 100
        cut = (1 - mpki / base_mpki) * 100 if base_mpki else 0.0
        share = (ipc - base_ipc) / (all_ipc - base_ipc) * 100 if all_ipc > base_ipc else 0.0
        rows.append(dict(trace=short(t), k=k, mpki=mpki, cut=cut, ipc=ipc, gain=gain, share=share))
        print(f"{short(t):<18}{k:>5}{mpki:>10.3f}{cut:>9.1f}%{ipc:>8.3f}{gain:>9.2f}%{share:>11.1f}%")
    print()

os.makedirs("results/csv", exist_ok=True)
with open("results/csv/headroom.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("wrote results/csv/headroom.csv")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping plot")
    raise SystemExit

fig, ax = plt.subplots(figsize=(8, 4.8))
for t in TRACES:
    pts = [r for r in rows if r["trace"] == short(t)]
    ax.plot(KS, [r["gain"] for r in pts], marker="o", label=short(t))
ax.set_xlabel("branches given perfect direction prediction (top-k by TAGE mispredictions)")
ax.set_ylabel("IPC gain over TAGE-SC-L (%)")
ax.set_title("Headroom: IPC gain from perfectly predicting TAGE's worst branches")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("results/headroom_gain.png", dpi=150)
print("wrote results/headroom_gain.png")
