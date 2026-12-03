#!/usr/bin/env python3
"""
read_probe.py: validate a TP_PROBE_V2 log and print a first look at where
TAGE-SC-L's mispredictions come from.

  python3 read_probe.py results/classify/X.probe.bin.gz [--summary X.summary.csv] [--big X.big.bin.gz]

Sections:
  1. validation (record count, contiguous seq, mispredictions vs the per-PC summary)
  2. which component made the final call wrong (TAGE, loop override, SC override)
  3. misprediction rate by TAGE confidence and provider bank, and how much a
     flip table over those signals could fix (ceiling and held-out)
  4. table-entry takeovers between branches (interference)
  5. clustering of mispredictions in time
  6. (with --big) mispredictions a 16x-larger TAGE avoids (capacity / interference)
"""
import argparse, gzip, sys
import numpy as np

FULL = np.dtype([('seq', '<u4'), ('instr', '<u4'), ('pc', '<u8'), ('stolen_by', '<u8'), ('victim_pc', '<u8'),
                 ('lsum', '<i2'), ('thres', '<i2'), ('prov_ctr', 'i1'), ('alt_ctr', 'i1'), ('prov_u', 'u1'),
                 ('hitbank', 'u1'), ('altbank', 'u1'), ('n_alloc', 'u1'), ('flags', '<u2')])
LITE = np.dtype([('pc_lo', '<u4'), ('flags', '<u2')])
assert FULL.itemsize == 44 and LITE.itemsize == 6

# flag bits
OUTCOME, FINAL, TAGE, LONGEST, ALT, INTER, LOOP_USED, LOOP_PRED, HIGH, MED, LOW, LOST, SHARED, SELF = range(14)
def bit(a, b): return ((a['flags'] >> b) & 1).astype(bool)

def load(path):
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'rb') as f:
        raw = f.read()
    magic, body = raw[:8], raw[8:]
    if magic == b'TPV2FULL': dt = FULL
    elif magic == b'TPV2LITE': dt = LITE
    else: sys.exit(f"{path}: not a TP_PROBE_V2 file")
    if len(body) % dt.itemsize:
        sys.exit(f"{path}: truncated ({len(body)} bytes is not a multiple of {dt.itemsize}); was the run finished?")
    return np.frombuffer(body, dtype=dt), magic == b'TPV2LITE'

def pct(a, b): return 100.0 * a / b if b else float('nan')

def flip_gain(state, wrong, min_n=32):
    """Flip-table gain. Ceiling: in-sample sum of max(0, w - r). Held-out: decide on first half, score on second."""
    S = int(state.max()) + 1
    n = np.bincount(state, minlength=S); w = np.bincount(state, weights=wrong, minlength=S)
    ceiling = np.maximum(0, 2 * w - n).sum()
    h = len(state) // 2
    n1 = np.bincount(state[:h], minlength=S); w1 = np.bincount(state[:h], weights=wrong[:h], minlength=S)
    n2 = np.bincount(state[h:], minlength=S); w2 = np.bincount(state[h:], weights=wrong[h:], minlength=S)
    flip = (2 * w1 > n1) & (n1 >= min_n)
    held = ((2 * w2 - n2) * flip).sum()
    return ceiling, held, int(wrong[h:].sum())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('probe'); ap.add_argument('--summary'); ap.add_argument('--big')
    a = ap.parse_args()
    r, lite = load(a.probe)
    if lite: sys.exit("give the FULL probe file first; the lite one goes in --big")
    N = len(r)
    out, fin, tage, inter = bit(r, OUTCOME), bit(r, FINAL), bit(r, TAGE), bit(r, INTER)
    wrong = fin != out
    M = int(wrong.sum())

    print(f"== 1. validation: {a.probe}")
    print(f"records {N:,}   final mispredictions {M:,} ({pct(M, N):.3f}% of conditional branches)")
    print("seq contiguous:", bool(N == 0 or (r['seq'][0] == 0 and np.all(np.diff(r['seq'].astype(np.int64)) == 1))))
    if a.summary:
        tot = 0
        for line in open(a.summary):
            if line.startswith('#') or line.startswith('pc,'): continue
            tot += int(line.split(',')[3])
        print(f"summary mispredictions {tot:,}  ->  {'MATCH' if tot == M else 'MISMATCH: stop and send me this'}")

    print("\n== 2. which component decided wrong")
    loop_used, sc_flip = bit(r, LOOP_USED), fin != inter
    tw, iw = tage != out, inter != out
    print(f"TAGE alone wrong          {int(tw.sum()):>10,}  ({pct(tw.sum(), N):.3f}%)")
    print(f"after loop predictor      {int(iw.sum()):>10,}   loop used on {pct(loop_used.sum(), N):.2f}% of branches;"
          f" fixed {int((loop_used & tw & ~iw).sum()):,}, broke {int((loop_used & ~tw & iw).sum()):,}")
    print(f"after SC (final)          {M:>10,}   SC flipped {pct(sc_flip.sum(), N):.2f}%;"
          f" fixed {int((sc_flip & iw & ~wrong).sum()):,}, broke {int((sc_flip & ~iw & wrong).sum()):,}")
    corr_err = int((sc_flip & ~iw & wrong).sum() + (loop_used & ~tw & iw & wrong).sum())
    print(f"'corrector error' (a component overrode a correct TAGE call and stayed wrong): {corr_err:,} = {pct(corr_err, M):.1f}% of mispredictions")

    print("\n== 3. where TAGE is unsure, and what a flip table could fix")
    hb = r['hitbank'].astype(int)
    bank = np.select([hb == 0, hb <= 8, hb <= 20], [0, 1, 2], 3)
    conf = np.select([bit(r, HIGH), bit(r, MED), bit(r, LOW)], [0, 1, 2], 3)
    names_b = ['bimodal', 'short', 'medium', 'long']; names_c = ['high', 'med', 'low', 'other']
    print(f"{'provider':<9}{'conf':<7}{'share':>8}{'mispred rate':>14}{'share of misp':>15}")
    for b in range(4):
        for c in range(4):
            m = (bank == b) & (conf == c)
            if m.sum() == 0: continue
            print(f"{names_b[b]:<9}{names_c[c]:<7}{pct(m.sum(), N):>7.2f}%{pct(wrong[m].sum(), m.sum()):>13.2f}%{pct(wrong[m].sum(), M):>14.1f}%")
    margin = np.abs(r['lsum'].astype(int)); th = np.maximum(r['thres'].astype(int), 1)
    mb = np.select([margin < th // 4, margin < th // 2, margin < th], [0, 1, 2], 3)
    states = {
        'TAGE confidence only (conf x provider)': conf * 4 + bank,
        '+ SC margin, SC flip, loop used': ((conf * 4 + bank) * 4 + mb) * 4 + sc_flip * 2 + loop_used,
        '+ TAGE/alt disagree, alt is bimodal': (((conf * 4 + bank) * 4 + mb) * 4 + sc_flip * 2 + loop_used) * 4
                                               + (bit(r, LONGEST) != bit(r, ALT)) * 2 + (r['altbank'] == 0),
    }
    print("\nflip table: flip the final prediction wherever, in that state, it is wrong more than half the time")
    for name, s in states.items():
        ceil, held, m2 = flip_gain(s.astype(np.int64), wrong.astype(np.int64))
        print(f"  {name:<42} ceiling {pct(ceil, M):5.2f}% of mispredictions   held-out {pct(held, m2):+6.2f}%")

    print("\n== 4. interference: did another branch take over this branch's TAGE entry?")
    lost = bit(r, LOST)
    print(f"branches whose last provider entry was taken over: {pct(lost.sum(), N):.2f}%")
    print(f"mispredict rate when taken over {pct(wrong[lost].sum(), lost.sum()):.2f}%  vs  otherwise {pct(wrong[~lost].sum(), (~lost).sum()):.2f}%")
    print(f"mispredictions right after a takeover: {pct((wrong & lost).sum(), M):.1f}% of all mispredictions")
    print(f"provider entry allocated by another PC (aliasing): {pct(bit(r, SHARED).sum(), N):.2f}% of predictions,"
          f" mispredict rate {pct(wrong[bit(r, SHARED)].sum(), bit(r, SHARED).sum()):.2f}%")
    pairs = {}
    for pc, by in zip(r['pc'][wrong & lost], r['stolen_by'][wrong & lost]):
        pairs[(by, pc)] = pairs.get((by, pc), 0) + 1
    if pairs:
        print("top takeover pairs (taker -> victim : victim mispredictions right after):")
        for (by, pc), c in sorted(pairs.items(), key=lambda kv: -kv[1])[:8]:
            print(f"   {by:x} -> {pc:x} : {c:,}")

    print("\n== 5. do mispredictions cluster in time?")
    p = wrong.mean()
    w = wrong.astype(np.int8)
    row = []
    for k in [1, 2, 4, 8, 16, 32, 64]:
        prev = w[:-k].astype(bool)
        row.append(f"k={k}: x{(w[k:][prev].mean() / p) if p else float('nan'):.1f}")
    print("P(miss at t | miss at t-k) / P(miss):  " + "   ".join(row))
    order = np.lexsort((r['seq'], r['pc']))
    pcs, ws = r['pc'][order], w[order]
    same = pcs[1:] == pcs[:-1]
    prev_miss = ws[:-1][same].astype(bool); now = ws[1:][same]
    if prev_miss.any():
        print(f"same branch: P(miss | its previous execution missed) {pct(now[prev_miss].sum(), prev_miss.sum()):.1f}%"
              f"  vs  P(miss | previous was right) {pct(now[~prev_miss].sum(), (~prev_miss).sum()):.2f}%")

    if a.big:
        print("\n== 6. capacity: what a 16x-larger TAGE gets right")
        b, blite = load(a.big)
        if len(b) != N:
            sys.exit(f"record counts differ ({N:,} vs {len(b):,}): runs are not aligned")
        pc_lo = b['pc_lo'] if blite else (b['pc'] & 0xffffffff).astype(np.uint32)
        if not np.array_equal(pc_lo, (r['pc'] & 0xffffffff).astype(np.uint32)):
            sys.exit("PC sequences differ: runs are not aligned")
        bw = bit(b, FINAL) != bit(b, OUTCOME)
        print(f"big TAGE mispredictions {int(bw.sum()):,} vs {M:,}")
        print(f"fixed by size (capacity / interference): {pct((wrong & ~bw).sum(), M):.1f}% of mispredictions;"
              f" new ones it makes: {pct((~wrong & bw).sum(), M):.1f}%")

if __name__ == '__main__':
    main()
