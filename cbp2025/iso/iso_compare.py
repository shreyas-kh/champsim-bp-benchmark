#!/usr/bin/env python3
"""iso_compare.py: TAGE-SC-L baseline vs iso-storage TAGE-SC-L (+26 KB) vs stage 2 (+26 KB).

  python3 iso_compare.py [iso_dir] [baseline_dir] [stage2_dir]
  defaults: results_iso, ~/cbp2025/results_cbp2, ~/cbp2025-stage2/results_stage2

All three count misses at commit after the same 5M-instruction warmup. The instruction count
(after warmup) comes from the stage-2 runs and is the same trace for all three.
MPKI per category = mean of per-trace MPKI. Output: <iso_dir>/iso_compare.txt
"""
import glob, json, os, sys

ISO = sys.argv[1] if len(sys.argv) > 1 else 'results_iso'
BASE = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser('~/cbp2025/results_cbp2')
S2 = sys.argv[3] if len(sys.argv) > 3 else os.path.expanduser('~/cbp2025-stage2/results_stage2')

rows = []
for f in sorted(glob.glob(os.path.join(ISO, '*.json'))):
    name = os.path.basename(f)[:-5]
    bf, sf = os.path.join(BASE, name + '.json'), os.path.join(S2, name + '.json')
    if not (os.path.exists(bf) and os.path.exists(sf)): print('skipping (no baseline or stage 2):', name); continue
    s = json.load(open(sf))
    rows.append(dict(name=name, cat=name.split('__')[0], instr=s['instr'], base=json.load(open(bf))['miss'],
                     iso=json.load(open(f))['miss'], s2=s['final_miss']))
if not rows: sys.exit('nothing to compare')

lines = []
def P(x=''): lines.append(x); print(x)
P(f"{len(rows)} traces. Storage: baseline TAGE-SC-L 524,615 bits (64.04 KB). iso TAGE-SC-L 737,607 bits (+212,992 = +26.00 KB,")
P("14 low + 30 high banks instead of 10 + 20). Stage 2 adds 212,830 bits (+25.98 KB) on top of the baseline.")
P(f"\n{'category':<10}{'n':>4}{'base MPKI':>11}{'iso MPKI':>11}{'iso chg':>9}{'S2 MPKI':>10}{'S2 chg':>9}"
  f"{'iso cut':>9}{'S2 cut':>9}{'S2 vs iso':>11}{'S2 wins':>9}")
def block(rs, label):
    mp = lambda k: sum(1000.0 * r[k] / r['instr'] for r in rs) / len(rs)
    b, i, s = mp('base'), mp('iso'), mp('s2')
    tb, ti, ts = (sum(r[k] for r in rs) for k in ('base', 'iso', 's2'))
    wins = sum(r['s2'] < r['iso'] for r in rs)
    P(f"{label:<10}{len(rs):>4}{b:>11.4f}{i:>11.4f}{100 * (i - b) / b:>+8.2f}%{s:>10.4f}{100 * (s - b) / b:>+8.2f}%"
      f"{100 * (tb - ti) / tb:>+8.2f}%{100 * (tb - ts) / tb:>+8.2f}%{100 * (s - i) / i:>+10.2f}%{wins:>5}/{len(rs)}")
for c in sorted({r['cat'] for r in rows}):
    block([r for r in rows if r['cat'] == c], c)
block(rows, 'ALL')
P("\nchg = change in mean MPKI vs baseline. cut = mispredictions removed vs baseline, summed over traces.")
P("S2 vs iso = stage-2 MPKI relative to iso TAGE-SC-L MPKI (negative = stage 2 better).")
P("S2 wins = traces where stage 2 has fewer misses than iso TAGE-SC-L.")
open(os.path.join(ISO, 'iso_compare.txt'), 'w').write('\n'.join(lines) + '\n')
print(f"\nwritten: {ISO}/iso_compare.txt")
