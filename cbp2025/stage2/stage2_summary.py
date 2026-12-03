#!/usr/bin/env python3
"""stage2_summary.py: stage-2 MPKI vs TAGE-SC-L, per category and overall.

  python3 stage2_summary.py [stage2_dir] [baseline_dir]
  defaults: results_stage2 and ~/cbp2025/results_cbp2 (probe v2 runs, same 5M warmup)

Baseline TAGE-SC-L misses come from the probe runs ("miss", counted at commit after the warmup,
predictions identical to TAGE-SC-L). Stage-2 misses and the instruction count come from the
stage-2 runs, counted with the same rule. MPKI per category is the mean of per-trace MPKI
(as in the CBP reports). Output: <stage2_dir>/stage2_summary.txt
"""
import glob, json, os, sys

S2 = sys.argv[1] if len(sys.argv) > 1 else 'results_stage2'
BASE = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser('~/cbp2025/results_cbp2')

rows = []
for f in sorted(glob.glob(os.path.join(S2, '*.json'))):
    name = os.path.basename(f)[:-5]
    s = json.load(open(f))
    bf = os.path.join(BASE, name + '.json')
    b = json.load(open(bf)) if os.path.exists(bf) else None
    rows.append(dict(name=name, cat=name.split('__')[0], s=s, base_miss=b['miss'] if b else None))

lines = []
def P(x=''): lines.append(x); print(x)
if not rows: sys.exit(f'no stage-2 results in {S2}/')
missing = [r['name'] for r in rows if r['base_miss'] is None]
P(f"{len(rows)} traces in {S2}/, baseline from {BASE}/" + (f" (no baseline for {len(missing)}: {missing})" if missing else ''))
s0 = rows[0]['s']
P(f"storage {s0['storage_bits']} bits = {s0['storage_bits'] / 8192:.2f} KB, override threshold {s0['threshold']}, warmup {s0['warmup']}")

def block(rs, label):
    rs = [r for r in rs if r['base_miss'] is not None and r['s']['instr'] > 0]
    if not rs: return
    mk = lambda m, n: 1000.0 * m / n
    b_mpki = sum(mk(r['base_miss'], r['s']['instr']) for r in rs) / len(rs)
    f_mpki = sum(mk(r['s']['final_miss'], r['s']['instr']) for r in rs) / len(rs)
    bm = sum(r['base_miss'] for r in rs); fm = sum(r['s']['final_miss'] for r in rs); tm = sum(r['s']['tage_miss'] for r in rs)
    ov = sum(r['s']['over'] for r in rs); orr = sum(r['s']['over_right'] for r in rs)
    better = sum(r['s']['final_miss'] < r['base_miss'] for r in rs); worse = sum(r['s']['final_miss'] > r['base_miss'] for r in rs)
    P(f"{label:<10}{len(rs):>4}{b_mpki:>11.4f}{f_mpki:>11.4f}{f_mpki - b_mpki:>+10.4f}{100 * (f_mpki - b_mpki) / b_mpki:>+9.2f}%"
      f"{100 * (bm - fm) / bm:>+11.2f}%{ov:>11}{(100 * orr / ov if ov else 0):>9.1f}%{orr - (ov - orr):>+9}"
      f"{100 * (tm - bm) / bm:>+10.3f}%{better:>5}/{worse}")

P(f"\n{'category':<10}{'n':>4}{'TAGE MPKI':>11}{'S2 MPKI':>11}{'change':>10}{'rel':>10}{'misses cut':>12}"
  f"{'overrides':>11}{'precision':>10}{'net':>9}{'TAGE drift':>11}{'  better/worse'}")
for c in sorted({r['cat'] for r in rows}):
    block([r for r in rows if r['cat'] == c], c)
block(rows, 'ALL')
P("\nTAGE MPKI = baseline TAGE-SC-L (probe run). S2 MPKI = with stage-2 overrides. Both are means of per-trace MPKI.")
P("misses cut = (baseline misses - stage-2 misses) / baseline misses, summed over traces.")
P("precision = overrides that were right / all overrides. net = right - wrong overrides.")
P("TAGE drift = TAGE's own misses in the stage-2 run vs the baseline run. TAGE's logic is unchanged, but overrides")
P("change pipeline timing, which changes when TAGE's delayed updates land, so a small drift is expected.")
open(os.path.join(S2, 'stage2_summary.txt'), 'w').write('\n'.join(lines) + '\n')
print(f"\nwritten: {S2}/stage2_summary.txt")
