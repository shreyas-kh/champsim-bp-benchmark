#!/usr/bin/env python3
"""
cbp_value_bench2.py: stage-2 test bench on CBP2025 with REALISTIC value prediction (probe v2 logs).

  python3 cbp_value_bench2.py [results_dir]     (inside the cbp2025 folder, after run_cbp2.sh, default results_cbp2)

Inputs : results_cbp2/<category>__<trace>.{bin.gz,json}
Output : results_cbp2/value_bench2.txt

For each routed branch we know the two "leaf" values its condition is computed from, whether each was
ready when the branch was predicted, and what four value predictors (last value, stride, 2-delta stride,
order-2 context) had guessed for it at fetch time, from committed state only, with a confidence (0-7).
A leaf's usable value = its true value if ready, otherwise a predictor's guess.

Sections
  A  gate coverage on CBP2025 and overall value-predictor accuracy
  A2 value-predictor accuracy and coverage on the compare operands (leaves) of ROUTED branches only,
     overall and at high confidence (conf >= 6, conf = 7)
  B  how often each predictor gets the leaf RELATION right (a<b, a=b, a>b ...) on routed mispredictions
  B2 the same, split by how many older copies of the leaf's producer were in flight at its fetch
     (largest over the branch's leaves that were not ready, buckets 0, 1-3, 4-15, 16+)
  B3 the same, split by whether the leaf values themselves were exact: how often the relation is still
     right when a value is wrong (how much "relation is easier than value" helps)
  C  per-program tables (branch hash + TAGE prediction + predicted relation [+ confidence]), learned on the
     first half of each trace and tested on the second half: net gain, % of all mispredictions
  D  one fixed design for every program (no per-program training):
       per gated branch, an online mini-table remembers which way the branch went the last 8 times it
       had the same predicted relation and the same TAGE prediction (8-bit history per slot);
       a small UNIVERSAL policy table, trained offline (offline RL with gamma = 0), decides per execution
       whether to follow that proposal or defer to TAGE. State: proposal strength, agrees-with-TAGE,
       value-predictor confidence, TAGE confidence. Tested leave-one-category-out and on 5 trace folds.
"""
import glob, gzip, json, os, sys
import numpy as np

RES = sys.argv[1] if len(sys.argv) > 1 else 'results_cbp2'
LEAF = np.dtype([('reg', '<u2'), ('cls', 'u1'), ('ready', 'u1'), ('dist', '<u4'), ('value', '<u8'), ('pc', '<u8'),
                 ('pred', '<u8', (4,)), ('conf', 'u1', (4,)), ('has_pred', 'u1'), ('inflight', 'u1'), ('pad', 'u1', (2,))])
BR = np.dtype([('seq', '<u8'), ('pc', '<u8'), ('taken', 'u1'), ('pred', 'u1'), ('routed', 'u1'), ('active', 'u1'),
               ('conf', 'u1'), ('hitbank', 'u1'), ('scflip', 'u1'), ('flags_branch', 'u1'), ('leaf', LEAF, (2,))])
assert LEAF.itemsize == 64 and BR.itemsize == 152
NONE = 255
PRED_NAMES = ['last value', 'stride', '2-delta stride', 'context (order 2)', 'most confident of the four']

def load(path):
    with gzip.open(path, 'rb') if path.endswith('.gz') else open(path, 'rb') as f:
        raw = f.read()
    if raw[:8] != b'CBPPRB02': raise ValueError(f'{path}: not a probe v2 log')
    n = (len(raw) - 8) // BR.itemsize
    return np.frombuffer(raw[8:8 + n * BR.itemsize], dtype=BR)

def relation(a, b, a_ok, b_ok):
    a = a.view(np.int64); b = b.view(np.int64)
    rel2 = np.select([a < b, a == b], [0, 1], 2)
    rel1 = np.select([a == 0, a < 0], [3, 4], 5)
    return np.where(a_ok & b_ok, rel2, np.where(a_ok, rel1, 6)).astype(np.int64)

def leaf_values(r, which):
    """usable leaf values: true if ready, else predictor `which` (0-3) or 4 = most confident; 'oracle' = true always."""
    L = r['leaf']; ok = L['cls'] != NONE
    true = L['value']
    if which == 'oracle':
        return true, ok, np.full(ok.shape, 8)
    if which == 4:
        pick = np.argmax(L['conf'], axis=2)
        guess = np.take_along_axis(L['pred'], pick[..., None], axis=2)[..., 0]
        conf = np.take_along_axis(L['conf'], pick[..., None], axis=2)[..., 0]
    else:
        guess = L['pred'][..., which]; conf = L['conf'][..., which]
    ready = L['ready'] == 1
    usable = ok & (ready | (L['has_pred'] == 1))
    vals = np.where(ready, true, guess)
    conf = np.where(ready, 8, np.where(L['has_pred'] == 1, conf, 0))
    return vals, usable, conf

def raw_guess(L, which):
    """what predictor `which` (0-3, or 4 = most confident of the four) guessed for each leaf, and its confidence"""
    if which == 4:
        pick = np.argmax(L['conf'], axis=2)
        return (np.take_along_axis(L['pred'], pick[..., None], axis=2)[..., 0],
                np.take_along_axis(L['conf'], pick[..., None], axis=2)[..., 0])
    return L['pred'][..., which], L['conf'][..., which]

INF_NAMES = ['all leaves ready', '0 in flight', '1-3 in flight', '4-15 in flight', '16+ in flight']
def inflight_bucket(r):
    """per branch: 0 if every leaf was ready, else 1-4 by the largest in-flight count over its not-ready leaves"""
    L = r['leaf']; pend = (L['cls'] != NONE) & (L['ready'] != 1)
    inf = np.where(pend, L['inflight'].astype(np.int64), -1).max(axis=1)
    return np.select([inf < 0, inf == 0, inf <= 3, inf <= 15], [0, 1, 2, 3], 4).astype(np.int64)

def branch_conf(conf, ok):
    c = np.where(ok, conf, 99).min(axis=1)
    c = np.where(ok.any(axis=1), c, 0)
    return np.select([c >= 8, c >= 6, c >= 3], [3, 2, 1], 0).astype(np.int64)

def table_gain(key, taken, tc, use, min_n=8):
    """per-program table: learn on first half, score on second half. Vectorised. Returns (fixed, broken)."""
    n = len(key); h = n // 2
    tr = np.zeros(n, bool); tr[:h] = True
    tr &= use; te = use.copy(); te[:h] = False
    if not tr.any() or not te.any(): return 0, 0
    u, iv = np.unique(key[tr], return_inverse=True)
    N = np.bincount(iv, minlength=len(u)); TK = np.bincount(iv, weights=taken[tr], minlength=len(u)); TC = np.bincount(iv, weights=tc[tr], minlength=len(u))
    gT, gN = TK - TC, (N - TK) - TC
    act = np.where((gT >= gN) & (gT > 0), 1, np.where(gN > 0, 0, -1)); act[N < min_n] = -1
    pos = np.searchsorted(u, key[te]); pos = np.minimum(pos, len(u) - 1)
    a = np.where(u[pos] == key[te], act[pos], -1)
    t2, c2 = taken[te], tc[te]
    over = a >= 0
    right = (a == t2) & over
    return int((right & ~c2).sum()), int((over & ~right & c2).sum())

def recent_votes(key, taken, k=8):
    """for each record: how many of the previous k records with the same key were taken, and how many there were."""
    n = len(key)
    order = np.argsort(key, kind='stable'); ks = key[order]; ts = taken[order].astype(np.int64)
    newg = np.r_[True, ks[1:] != ks[:-1]]; start = np.flatnonzero(newg)[np.cumsum(newg) - 1]
    i = np.arange(n); cs = np.r_[0, np.cumsum(ts)]
    lo = np.maximum(start, i - k)
    t_cnt = cs[i] - cs[lo]; n_cnt = i - lo
    out_t = np.empty(n, np.int64); out_n = np.empty(n, np.int64)
    out_t[order] = t_cnt; out_n[order] = n_cnt
    return out_t, out_n

def main():
    files = sorted(glob.glob(os.path.join(RES, '*.bin.gz')))
    if not files: sys.exit(f"no logs in {RES}/ (run run_cbp2.sh first)")
    lines = []
    def P(x=''): lines.append(x); print(x)
    P('=' * 100); P('CBP2025 STAGE-2 BENCH v2: realistic value prediction'); P('=' * 100)
    tot = dict(cond=0, miss=0, routed=0, routed_miss=0, active_miss=0, vp_made=0); vpr = np.zeros(4)
    C_rows, D_rows = [], []
    variants = ['oracle', 0, 1, 2, 3, 4]
    A2_POPS = ['with a prediction', 'not ready (prediction used)']
    A2 = {(p, v): np.zeros(6, np.int64) for p in A2_POPS for v in range(5)}   # n, right, n6, right6, n7, right7
    B2 = {v: np.zeros((len(INF_NAMES), 2), np.int64) for v in range(5)}       # per bucket: misses, relation right
    B3 = {v: np.zeros(4, np.int64) for v in range(5)}                          # values exact, rel right | exact, value wrong, rel right | wrong
    for f in files:
        base = f[:-len('.bin.gz')]; name = os.path.basename(base); cat = name.split('__')[0]
        S = json.load(open(base + '.json'))
        for k in tot: tot[k] += S.get(k, 0)
        vpr += np.array(S.get('vp_right', [0, 0, 0, 0]))
        r = load(f); r = r[r['routed'] == 1]
        if len(r) == 0: continue
        taken = r['taken'].astype(bool); tc = r['pred'] == r['taken']; miss = ~tc
        pch = (((r['pc'] >> np.uint64(2)) ^ (r['pc'] >> np.uint64(12))) & np.uint64(0x3ff)).astype(np.int64)
        tp = r['pred'].astype(np.int64)
        L = r['leaf']; ok = L['cls'] != NONE
        true_rel = relation(L['value'][:, 0], L['value'][:, 1], ok[:, 0], ok[:, 1])
        hp = ok & (L['has_pred'] == 1); nr = hp & (L['ready'] != 1)
        bucket = inflight_bucket(r)
        for v in range(5):
            g, gc = raw_guess(L, v); gr = g == L['value']
            for pop, m in zip(A2_POPS, (hp, nr)):
                h6, h7 = m & (gc >= 6), m & (gc == 7)
                A2[(pop, v)] += [m.sum(), (gr & m).sum(), h6.sum(), (gr & h6).sum(), h7.sum(), (gr & h7).sum()]
            vals, usable, _ = leaf_values(r, v)
            rr = relation(vals[:, 0], vals[:, 1], usable[:, 0], usable[:, 1]) == true_rel
            exact = (~ok | (usable & (vals == L['value']))).all(axis=1)
            B2[v][:, 0] += np.bincount(bucket[miss], minlength=len(INF_NAMES))
            B2[v][:, 1] += np.bincount(bucket[miss & rr], minlength=len(INF_NAMES))
            B3[v] += [(miss & exact).sum(), (miss & exact & rr).sum(), (miss & ~exact).sum(), (miss & ~exact & rr).sum()]
        row = {'cat': cat, 'name': name, 'miss': S['miss'], 'routed_miss': int(miss.sum())}
        for v in variants:
            vals, usable, conf = leaf_values(r, v)
            rel = relation(vals[:, 0], vals[:, 1], usable[:, 0], usable[:, 1])
            bc = branch_conf(conf, usable)
            vn = v if v == 'oracle' else PRED_NAMES[v]
            row[('relright', vn)] = int(((rel == true_rel) & miss).sum())
            k0 = (pch << 1 | tp) << 3 | rel
            row[('tab', vn)] = table_gain(k0, taken, tc, np.ones(len(r), bool))
            row[('tabc', vn)] = table_gain(k0 << 2 | bc, taken, tc, np.ones(len(r), bool))
            if v in ('oracle', 4):
                # D: online per-branch mini-table + universal policy features
                t_cnt, n_cnt = recent_votes((pch << 1 | tp) << 3 | rel, taken)
                prop = 2 * t_cnt > n_cnt
                strength = np.abs(2 * t_cnt - n_cnt)
                sb = np.select([n_cnt == 0, strength < 2, strength < 4, strength < 6], [0, 0, 1, 2], 3)
                agree = (prop.astype(np.int64) == tp)
                state = ((sb * 2 + agree) * 4 + bc) * 4 + r['conf'].astype(np.int64)
                D_rows.append({'cat': cat, 'name': name, 'v': vn, 'state': state, 'follow_right': (prop == taken) & (n_cnt > 0),
                               'tc': tc, 'miss': S['miss']})
        C_rows.append(row)
    M = tot['miss']; Mh2 = M / 2
    P(f"{len(files)} traces. Gate: routed {100 * tot['routed'] / tot['cond']:.1f}% of conditional branches, "
      f"covering {100 * tot['routed_miss'] / M:.1f}% of mispredictions (active: {100 * tot['active_miss'] / M:.1f}%)")
    if tot['vp_made']:
        P("value-predictor accuracy over ALL value-producing instructions: " +
          ", ".join(f"{PRED_NAMES[i]} {100 * vpr[i] / tot['vp_made']:.1f}%" for i in range(4)))
    pct = lambda a, b: f"{100 * a / b:5.1f}%" if b else '    -'
    P("\nA2. value-predictor accuracy on the compare operands (leaves) of ROUTED branches only")
    P("    coverage = share of leaves at that confidence, accuracy = share of those predicted exactly")
    for pop in A2_POPS:
        P(f"   leaves {pop}: {A2[(pop, 0)][0]} leaves")
        P(f"   {'predictor':<30}{'accuracy':>10}{'cov conf>=6':>13}{'acc conf>=6':>13}{'cov conf=7':>12}{'acc conf=7':>12}")
        for v in range(5):
            n, r_, n6, r6, n7, r7 = A2[(pop, v)]
            P(f"   {PRED_NAMES[v]:<30}{pct(r_, n):>10}{pct(n6, n):>13}{pct(r6, n6):>13}{pct(n7, n):>12}{pct(r7, n7):>12}")
    RM = sum(x['routed_miss'] for x in C_rows)
    P("\nB. on routed MISPREDICTIONS: how often the usable leaf values give the correct relation (a<b, a=b, ...)")
    for v in variants:
        vn = v if v == 'oracle' else PRED_NAMES[v]
        P(f"   {vn:<30} {100 * sum(x[('relright', vn)] for x in C_rows) / max(RM, 1):6.1f}%")
    P("\nB2. relation right on routed mispredictions, by in-flight count of the not-ready leaves")
    P("    (largest over the branch's leaves, counted at the leaf's fetch, 'all leaves ready' needs no prediction)")
    P(f"   {'in flight':<18}{'share':>8}" + ''.join(f"{n.split(' (')[0][:14]:>16}" for n in PRED_NAMES))
    for b, bn in enumerate(INF_NAMES):
        nb = B2[0][b, 0]
        P(f"   {bn:<18}{pct(nb, RM):>8}" + ''.join(f"{pct(B2[v][b, 1], nb):>16}" for v in range(5)))
    P("\nB3. relation right on routed mispredictions, by whether the leaf values were exact")
    P(f"   {'predictor':<30}{'values exact':>14}{'rel right':>11}{'value wrong':>13}{'rel right':>11}{'added by relation':>19}")
    for v in range(5):
        ne, re_, nw, rw = B3[v]
        P(f"   {PRED_NAMES[v]:<30}{pct(ne, RM):>14}{pct(re_, ne):>11}{pct(nw, RM):>13}{pct(rw, nw):>11}{pct(rw, RM):>19}")
    P("   (value wrong = at least one leaf neither ready nor predicted exactly. 'added by relation' = misses where a value")
    P("    is wrong but the relation is still right, as a share of all routed misses: the gain over needing exact values)")
    P("\nC. per-program tables (first half -> second half), net gain as % of all mispredictions (second-half base, approx.)")
    P(f"   {'leaf values from':<30}{'relation only':>22}{'relation + confidence':>26}")
    for v in variants:
        vn = v if v == 'oracle' else PRED_NAMES[v]
        f1 = sum(x[('tab', vn)][0] for x in C_rows); b1 = sum(x[('tab', vn)][1] for x in C_rows)
        f2 = sum(x[('tabc', vn)][0] for x in C_rows); b2 = sum(x[('tabc', vn)][1] for x in C_rows)
        P(f"   {vn:<30}{100 * (f1 - b1) / Mh2:>+9.2f}% (fix {100 * f1 / Mh2:4.1f})"
          f"{100 * (f2 - b2) / Mh2:>+12.2f}% (fix {100 * f2 / Mh2:4.1f})")
    P("\n   per category, relation + confidence (net % of the category's mispredictions):")
    P(f"     {'category':<10}" + ''.join(f"{(v if v == 'oracle' else PRED_NAMES[v]).split(' (')[0][:14]:>16}" for v in variants))
    for c in sorted({x['cat'] for x in C_rows}):
        rr = [x for x in C_rows if x['cat'] == c]; mh = sum(x['miss'] for x in rr) / 2
        cells = []
        for v in variants:
            vn = v if v == 'oracle' else PRED_NAMES[v]
            f2 = sum(x[('tabc', vn)][0] for x in rr); b2 = sum(x[('tabc', vn)][1] for x in rr)
            cells.append(f"{100 * (f2 - b2) / max(mh, 1):>+15.2f}%")
        P(f"     {c:<10}" + ''.join(cells))

    P("\nD. ONE FIXED DESIGN FOR ALL PROGRAMS: online per-branch mini-tables + an offline-trained universal policy")
    NS = 4 * 2 * 4 * 4
    for vn in ['oracle', PRED_NAMES[4]]:
        R = [d for d in D_rows if d['v'] == vn]
        if not R: continue
        cats = sorted({d['cat'] for d in R})
        names = sorted({d['name'] for d in R}); fold = {n: i % 5 for i, n in enumerate(names)}
        def stats(rows):
            n = np.zeros(NS); g = np.zeros(NS)
            for d in rows:
                n += np.bincount(d['state'], minlength=NS)
                g += np.bincount(d['state'], weights=d['follow_right'].astype(float) - d['tc'].astype(float), minlength=NS)
            return n, g
        for split_name, groups in [('leave one category out', [[d for d in R if d['cat'] == c] for c in cats]),
                                   ('5 folds of traces', [[d for d in R if fold[d['name']] == k] for k in range(5)])]:
            fixed = broken = 0.0
            cat_fb = {}
            for gi, test in enumerate(groups):
                train = [d for j, grp in enumerate(groups) if j != gi for d in grp]
                n, g = stats(train)
                follow = (g > 0) & (n >= 30)
                for d in test:
                    use = follow[d['state']]
                    fx = (use & d['follow_right'] & ~d['tc']).sum(); bk = (use & ~d['follow_right'] & d['tc']).sum()
                    fixed += fx; broken += bk
                    cf = cat_fb.setdefault(d['cat'], [0, 0]); cf[0] += fx; cf[1] += bk
            P(f"   leaves from {vn:<28} [{split_name:<22}] fixed {100 * fixed / M:5.2f}%  broken {100 * broken / M:5.2f}%  "
              f"NET {100 * (fixed - broken) / M:+6.2f}% of all mispredictions")
            cat_miss = {c: sum(x['miss'] for x in C_rows if x['cat'] == c) for c in cats}
            P("      per category (net % of the category's mispredictions): " +
              ", ".join(f"{c} {100 * (cat_fb[c][0] - cat_fb[c][1]) / max(cat_miss[c], 1):+.2f}%" for c in cats if c in cat_fb))
    P("   (whole traces; the mini-tables warm up online; the policy has 128 states x 1 bit)")
    open(os.path.join(RES, 'value_bench2.txt'), 'w').write('\n'.join(lines) + '\n')
    print(f"\nwritten: {RES}/value_bench2.txt")

if __name__ == '__main__':
    main()
