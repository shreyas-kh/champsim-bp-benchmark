#!/usr/bin/env python3
"""
classify_suite.py: branch classification over every trace logged by run_classify.sh.

  python3 classify_suite.py              # per-trace analysis (resumable, parallel) + suite report
  python3 classify_suite.py --report     # only rebuild the report from finished per-trace results
  PAR=2 python3 classify_suite.py        # parallel traces (default 2; each needs ~2-3 GB RAM)

Inputs  results/classify/<trace>.normal.bin.gz  (full probe)   and  <trace>.big.bin.gz (16x TAGE, lite)
Outputs results/classify/analysis/
          per_trace/<trace>.npz, .json, .branches.csv     one per trace
          report.txt                                      everything below, as text
          attribution.csv, branches.csv, state_search.csv
          attribution.png, state_search.png

What it computes (see the plan we agreed):
  A. Attribution: every misprediction in the SECOND half of each trace is put in the first
     category it matches:
        cold         first 16 executions of the branch in the window, or >1M instructions since its last run
        capacity     a 16x-larger TAGE predicts it correctly
        corrector    TAGE itself was right, the SC or loop predictor overrode it
        learnable    an offline model (gradient-boosted trees on 32 global + 16 local history bits
                     + TAGE internals), trained on the first half, predicts it correctly; only for the
                     hardest branches and only where the model is a net win for that branch
        unexplained  none of the above: history-unpredictable by every test we have
  B. Branch table: one row per hard branch (top branches covering 90% of mispredictions, max 30
     per trace) plus easy control branches, with behaviour/predictability/TAGE-internal features,
     a rule-based category, k-means clusters, and a decision tree for "fixable".
  C. State search: which runtime-visible, program-independent signals identify "the final
     prediction is about to be wrong". Greedy selection of signal groups, scored by a flip table
     under leave-one-benchmark-out (a fixed table/circuit must work on unseen programs) and
     within-program (train first half, test second half: a profile-loaded table).
  D. Clustering in time: P(miss | miss k branches ago), bursts of the same branch, entry takeovers.
"""
import argparse, gzip, json, os, sys, glob, time
from multiprocessing import Pool
# One BLAS/OpenMP thread pool per worker: oversubscribed threads make the tree models crawl.
_PAR = int(os.environ.get('PAR', 2))
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, str(max(1, (os.cpu_count() or 2) // _PAR)))
import numpy as np

RES = 'results/classify'
OUT = os.path.join(RES, 'analysis')
PT = os.path.join(OUT, 'per_trace')

FULL = np.dtype([('seq', '<u4'), ('instr', '<u4'), ('pc', '<u8'), ('stolen_by', '<u8'), ('victim_pc', '<u8'),
                 ('lsum', '<i2'), ('thres', '<i2'), ('prov_ctr', 'i1'), ('alt_ctr', 'i1'), ('prov_u', 'u1'),
                 ('hitbank', 'u1'), ('altbank', 'u1'), ('n_alloc', 'u1'), ('flags', '<u2')])
LITE = np.dtype([('pc_lo', '<u4'), ('flags', '<u2')])
OUTCOME, FINAL, TAGE, LONGEST, ALT, INTER, LOOP_USED, LOOP_PRED, HIGH, MED, LOW, LOST, SHARED, SELF = range(14)

COLD_EXECS, COLD_GAP = 16, 1_000_000
MAX_HARD, COVER, MIN_EXEC, MIN_MISP = 30, 0.90, 2000, 50
TRAIN_CAP = 200_000
CATS = ['cold', 'capacity', 'corrector', 'learnable', 'unexplained']

# Signal groups for the state search: (name, width in bits). Packed into one uint32 per prediction.
GROUPS = [
    ('tage_conf', 2),        # high / med / low / other
    ('provider_bank', 2),    # bimodal / short / medium / long history
    ('sc_margin', 2),        # |LSUM| vs THRES/4, /2, /1
    ('sc_flipped', 1),       # SC overrode TAGE+loop
    ('loop_used', 1),
    ('tage_alt_disagree', 1),
    ('alt_is_bimodal', 1),
    ('provider_weak', 1),    # provider counter at its weakest value
    ('provider_useful', 1),  # provider u > 0
    ('final_pred', 1),
    ('pc_missed_last', 1),   # this branch was mispredicted last time   (per-branch history)
    ('pc_misses_last8', 2),  # 0 / 1 / 2-3 / 4+ in its last 8 executions
    ('pc_last2_outcomes', 2),
    ('glob_miss_last4', 1),  # any misprediction in the last 4 conditional branches
    ('glob_misses_last16', 2),  # 0 / 1 / 2-3 / 4+
]
OFF = {}
_o = 0
for g, wd in GROUPS:
    OFF[g] = (_o, wd); _o += wd
assert _o <= 32
# Per-branch offline table (profile mode): indexed by a 10-bit PC hash, like TAGE/SC's own per-branch tables.
GROUPS2 = [('pc_hash', 10), ('pc_hist8', 8), ('pc_hist4', 4), ('final_pred', 1), ('tage_conf', 2), ('provider_bank', 2),
           ('sc_flipped', 1), ('sc_margin', 2), ('pc_missed_last', 1), ('pc_misses_last8', 2), ('glob_miss_last4', 1)]
OFF2 = {}
_o = 0
for g, wd in GROUPS2:
    OFF2[g] = (_o, wd); _o += wd
assert _o <= 64

def bit(a, b): return ((a['flags'] >> b) & 1).astype(bool)

def load(path):
    with (gzip.open if path.endswith('.gz') else open)(path, 'rb') as f:
        raw = f.read()
    dt = {b'TPV2FULL': FULL, b'TPV2LITE': LITE}.get(raw[:8])
    if dt is None or (len(raw) - 8) % dt.itemsize:
        raise ValueError(f"{path}: bad or truncated probe file")
    return np.frombuffer(raw[8:], dtype=dt)

def bucket4(x):  # 0, 1, 2-3, 4+
    return np.select([x == 0, x == 1, x <= 3], [0, 1, 2], 3).astype(np.uint32)

def window_count(csx, idx, lo):  # number of 1s in [lo, idx) given csx = concat([0], cumsum)
    return csx[idx] - csx[lo]

# ------------------------------------------------------------------------------------------- per trace
def process(name):
    t0 = time.time()
    r = load(os.path.join(RES, f'{name}.normal.bin.gz'))
    N = len(r)
    idx = np.arange(N)
    out, fin, tage, inter = bit(r, OUTCOME), bit(r, FINAL), bit(r, TAGE), bit(r, INTER)
    wrong = fin != out
    h2 = idx >= N // 2
    pc = r['pc']; instr = r['instr'].astype(np.int64)

    # ---- per-branch sequences (sorted by pc, time order kept) ----
    order = np.argsort(pc, kind='stable')
    ps = pc[order]
    newg = np.r_[True, ps[1:] != ps[:-1]]
    gstart_pos = np.flatnonzero(newg)
    gid = np.cumsum(newg) - 1
    start = gstart_pos[gid]
    i_s = np.arange(N)
    pos = i_s - start
    out_s, wrong_s, instr_s = out[order], wrong[order], instr[order]
    def prev_s(a, k):
        res = np.zeros(N, dtype=a.dtype)
        ok = pos >= k
        res[ok] = a[i_s[ok] - k]
        return res, ok
    pw1, has1 = prev_s(wrong_s, 1)
    po1, _ = prev_s(out_s, 1)
    po2, _ = prev_s(out_s, 2)
    pi1, _ = prev_s(instr_s, 1)
    csw_s = np.r_[0, np.cumsum(wrong_s)]
    cnt8_s = window_count(csw_s, i_s, np.maximum(start, i_s - 8))
    cold_s = (pos < COLD_EXECS) | (has1 & (instr_s - pi1 > COLD_GAP))
    loc_s = np.zeros((N, 16), dtype=np.uint8)  # local history, for the learner
    for k in range(1, 17):
        v, ok = prev_s(out_s, k); loc_s[:, k - 1] = v
    inv = np.empty(N, dtype=np.int64); inv[order] = i_s
    pc_missed_last = pw1[inv]; cnt8 = cnt8_s[inv]; last2 = (po1[inv].astype(np.uint32) << 1) | po2[inv]
    cold = cold_s[inv]; loc = loc_s[inv]; del loc_s

    # ---- global recent mispredictions ----
    csw = np.r_[0, np.cumsum(wrong)]
    g4 = window_count(csw, idx, np.maximum(0, idx - 4)) > 0
    g16 = window_count(csw, idx, np.maximum(0, idx - 16))

    # ---- TAGE internals ----
    hb = r['hitbank'].astype(int)
    bank = np.select([hb == 0, hb <= 8, hb <= 20], [0, 1, 2], 3).astype(np.uint32)
    conf = np.select([bit(r, HIGH), bit(r, MED), bit(r, LOW)], [0, 1, 2], 3).astype(np.uint32)
    margin = np.abs(r['lsum'].astype(int)); th = np.maximum(r['thres'].astype(int), 1)
    mb = np.select([margin < th // 4, margin < th // 2, margin < th], [0, 1, 2], 3).astype(np.uint32)
    sc_flip = fin != inter
    loop_used = bit(r, LOOP_USED)
    disagree = bit(r, LONGEST) != bit(r, ALT)
    alt_bim = r['altbank'] == 0
    pctr = r['prov_ctr'].astype(int)
    weak = (hb > 0) & (np.abs(2 * pctr + 1) == 1)
    useful = r['prov_u'] > 0

    vals = {'tage_conf': conf, 'provider_bank': bank, 'sc_margin': mb, 'sc_flipped': sc_flip, 'loop_used': loop_used,
            'tage_alt_disagree': disagree, 'alt_is_bimodal': alt_bim, 'provider_weak': weak, 'provider_useful': useful,
            'final_pred': fin, 'pc_missed_last': pc_missed_last, 'pc_misses_last8': bucket4(cnt8),
            'pc_last2_outcomes': last2, 'glob_miss_last4': g4, 'glob_misses_last16': bucket4(g16)}
    code = np.zeros(N, dtype=np.uint32)
    for g, (o, wd) in OFF.items():
        code |= (vals[g].astype(np.uint32) & ((1 << wd) - 1)) << o
    pchash = (((pc >> 2) ^ (pc >> 12)) & 0x3ff).astype(np.uint64)
    hist8 = np.zeros(N, dtype=np.uint64)
    for k in range(8):
        hist8 |= loc[:, k].astype(np.uint64) << np.uint64(k)
    vals2 = {'pc_hash': pchash, 'pc_hist8': hist8, 'pc_hist4': hist8 & np.uint64(0xf), **vals}
    code2 = np.zeros(N, dtype=np.uint64)
    for g, (o, wd) in OFF2.items():
        code2 |= (vals2[g].astype(np.uint64) & np.uint64((1 << wd) - 1)) << np.uint64(o)
    tables = {}
    for hname, m in (('h1', ~h2), ('h2', h2)):
        u, iv = np.unique(code2[m], return_inverse=True)
        tables[f'{hname}_code2'] = u
        tables[f'{hname}_n2'] = np.bincount(iv, minlength=len(u)).astype(np.int64)
        tables[f'{hname}_w2'] = np.bincount(iv, weights=wrong[m], minlength=len(u)).astype(np.int64)
    for hname, m in (('h1', ~h2), ('h2', h2)):
        u, iv = np.unique(code[m], return_inverse=True)
        tables[f'{hname}_code'] = u
        tables[f'{hname}_n'] = np.bincount(iv, minlength=len(u)).astype(np.int64)
        tables[f'{hname}_w'] = np.bincount(iv, weights=wrong[m], minlength=len(u)).astype(np.int64)

    # ---- big TAGE ----
    bigp = os.path.join(RES, f'{name}.big.bin.gz')
    big_wrong, have_big = np.zeros(N, bool), False
    if os.path.exists(bigp):
        b = load(bigp)
        nb = min(N, len(b))
        # both runs see the same instruction stream; only the last few fetched branches can differ
        if abs(N - len(b)) <= max(1000, N // 1000) and np.array_equal(b['pc_lo'][:nb], (pc[:nb] & 0xffffffff).astype(np.uint32)):
            big_wrong = wrong.copy()  # beyond the common prefix: no information, counts as neither fix nor new error
            big_wrong[:nb] = bit(b[:nb], FINAL) != bit(b[:nb], OUTCOME); have_big = True
        else:
            print(f"  {name}: big run not aligned (lengths {N:,} vs {len(b):,}), capacity skipped", flush=True)

    # ---- hard branches and the learner ----
    upc, upos, ucnt = np.unique(ps, return_index=True, return_counts=True)
    misp_pc = np.add.reduceat(wrong_s.astype(np.int64), upos)
    rank = np.argsort(-misp_pc)
    tot = max(int(wrong.sum()), 1)
    hard, cum = [], 0
    for j in rank:
        if cum / tot >= COVER or len(hard) >= MAX_HARD: break
        cum += misp_pc[j]
        if ucnt[j] >= MIN_EXEC and misp_pc[j] >= MIN_MISP: hard.append(j)
    easy = [j for j in np.argsort(-ucnt)[:200] if misp_pc[j] / ucnt[j] < 0.001][:10]

    learn_ok = np.zeros(N, bool)
    from sklearn.ensemble import HistGradientBoostingClassifier
    lsum_rel = r['lsum'].astype(np.float32) / th
    longest_b, alt_b = bit(r, LONGEST), bit(r, ALT)
    learner = {}
    for j in hard:
        I = order[upos[j]:upos[j] + ucnt[j]]  # this branch's executions, time order
        tr, te = I[~h2[I]], I[h2[I]]
        if len(tr) < 500 or len(te) < 200 or out[tr].all() or (~out[tr]).all():
            continue
        def feats(J):
            gidx = J[:, None] - np.arange(1, 33)[None, :]
            gh = np.where(gidx >= 0, out[np.maximum(gidx, 0)], 0).astype(np.uint8)
            extra = np.column_stack([fin[J], tage[J], longest_b[J], alt_b[J], conf[J], bank[J], hb[J],
                                     pctr[J], r['alt_ctr'][J], lsum_rel[J], sc_flip[J], loop_used[J], useful[J],
                                     pc_missed_last[J], cnt8[J], g16[J]]).astype(np.float32)
            return np.hstack([gh, loc[J], extra])
        trs = tr if len(tr) <= TRAIN_CAP else tr[-TRAIN_CAP:]
        m = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=31, random_state=0)
        m.fit(feats(trs), out[trs])
        pred = m.predict(feats(te)).astype(bool)
        ok = pred == out[te]
        base = fin[te] == out[te]
        gain = int(ok.sum()) - int(base.sum())
        learner[int(upc[j])] = {'model_acc': float(ok.mean()), 'final_acc': float(base.mean()), 'net_gain': gain,
                                'fixes': int((ok & ~base).sum()), 'breaks': int((~ok & base).sum())}
        if gain > 0:
            learn_ok[te] = ok

    # ---- A. attribution (second half) ----
    W = wrong & h2
    rem = W.copy()
    cat = {}
    cat['cold'] = rem & cold; rem &= ~cat['cold']
    cat['capacity'] = rem & ~big_wrong if have_big else np.zeros(N, bool); rem &= ~cat['capacity']
    cat['corrector'] = rem & (tage == out); rem &= ~cat['corrector']
    cat['learnable'] = rem & learn_ok; rem &= ~cat['learnable']
    cat['unexplained'] = rem
    attribution = {c: int(cat[c].sum()) for c in CATS}
    attribution['total_h2'] = int(W.sum())
    attribution['big_new_errors_h2'] = int((h2 & ~wrong & big_wrong).sum()) if have_big else None
    attribution['big_fixed_h2'] = int((W & ~big_wrong).sum()) if have_big else None

    # ---- D. clustering in time ----
    p = wrong.mean() if N else 0
    w8 = wrong.astype(np.int8)
    lift = {k: (float(w8[k:][w8[:-k].astype(bool)].mean() / p) if p and w8[:-k].any() else None) for k in [1, 2, 4, 8, 16, 32, 64]}
    pm = pw1[has1].astype(bool); nw = wrong_s[has1]
    clus = {'lift': lift,
            'same_pc_miss_after_miss': float(nw[pm].mean()) if pm.any() else None,
            'same_pc_miss_after_hit': float(nw[~pm].mean()) if (~pm).any() else None,
            'misp_after_takeover_share': float((wrong & bit(r, LOST)).sum() / tot),
            'aliased_provider_share': float(bit(r, SHARED).mean())}

    # ---- B. branch rows ----
    rows = []
    for j, kind in [(j, 'hard') for j in hard] + [(j, 'easy') for j in easy]:
        I = order[upos[j]:upos[j] + ucnt[j]]
        n = len(I); o = out[I]; wv = wrong[I]
        ptk = o.mean()
        flips = (o[1:] != o[:-1]).mean() if n > 1 else 0
        exp_flip = 2 * ptk * (1 - ptk)
        pmiss = wv[:-1]; now = wv[1:]
        burst = (now[pmiss].mean() / max(wv.mean(), 1e-9)) if pmiss.any() else np.nan
        Ih2 = I[h2[I]]; Wh2 = wrong[Ih2]
        def share(c): return float(cat[c][Ih2].sum() / max(Wh2.sum(), 1))
        L = learner.get(int(upc[j]), {})
        row = {'trace': name, 'pc': f'{int(upc[j]):x}', 'kind': kind, 'exec': n, 'mispred': int(wv.sum()),
               'share_of_trace_misp': float(wv.sum() / tot), 'mispred_rate': float(wv.mean()),
               'taken_rate': float(ptk), 'flip_rate': float(flips), 'flip_vs_random': float(flips / exp_flip) if exp_flip else np.nan,
               'majority_acc': float(max(ptk, 1 - ptk)), 'final_acc': float(1 - wv.mean()), 'tage_acc': float((tage[I] == o).mean()),
               'burst_lift': float(burst), 'long_provider_in_misses': float((bank[I][wv] == 3).mean()) if wv.any() else np.nan,
               'highconf_in_misses': float((conf[I][wv] == 0).mean()) if wv.any() else np.nan,
               'sc_flip_rate': float(sc_flip[I].mean()),
               'sc_net_per_misp': float(((sc_flip[I] & (inter[I] != o) & ~wv).sum() - (sc_flip[I] & (inter[I] == o) & wv).sum()) / max(wv.sum(), 1)),
               'takeover_in_misses': float(bit(r, LOST)[I][wv].mean()) if wv.any() else np.nan,
               'aliased_rate': float(bit(r, SHARED)[I].mean()),
               'learner_gain_pts': (100 * (L['model_acc'] - L['final_acc'])) if L else np.nan,
               'learner_net_share': (L['net_gain'] / max(Wh2.sum(), 1)) if L else np.nan,
               'capacity_net': (float(((Wh2 & ~big_wrong[Ih2]).sum() - (~Wh2 & big_wrong[Ih2]).sum()) / max(Wh2.sum(), 1)) if have_big else np.nan),
               'sc_override_wrong_share': float((sc_flip[I] & wv).sum() / max(wv.sum(), 1))}
        for c in CATS: row[f'cat_{c}'] = share(c)
        rows.append(row)

    os.makedirs(PT, exist_ok=True)
    np.savez_compressed(os.path.join(PT, f'{name}.npz'), **tables)
    import csv
    if rows:
        with open(os.path.join(PT, f'{name}.branches.csv'), 'w', newline='') as f:
            wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wtr.writeheader(); wtr.writerows(rows)
    summ = {'trace': name, 'records': N, 'mispredictions': int(wrong.sum()), 'have_big': have_big,
            'big_mispredictions': int(big_wrong.sum()) if have_big else None,
            'attribution_h2': attribution, 'clustering': clus, 'learner': learner, 'seconds': round(time.time() - t0, 1)}
    json.dump(summ, open(os.path.join(PT, f'{name}.json'), 'w'), indent=1)
    print(f"done {name}: {N:,} branches, {int(wrong.sum()):,} mispredictions, {len(learner)} branches modelled, {time.time() - t0:.0f}s", flush=True)
    return name

def safe_process(name):
    try:
        return process(name)
    except Exception as e:
        print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True)
        return None

# ------------------------------------------------------------------------------------------- report
def bench_of(trace): return trace.split('-')[0]

def eval_state(T, mask, min_n=100):
    """T: list of (bench_id, half, code, n, w). Returns (lobo_gain, lobo_total, prof_gain, prof_total)."""
    keys, benches, halves, ns, ws = [], [], [], [], []
    for b, h, c, n, w in T:
        keys.append((c & mask).astype(np.int64)); benches.append(np.full(len(c), b)); halves.append(np.full(len(c), h)); ns.append(n); ws.append(w)
    k = np.concatenate(keys); b = np.concatenate(benches); h = np.concatenate(halves); n = np.concatenate(ns); w = np.concatenate(ws)
    uk, ik = np.unique(k, return_inverse=True)
    K = len(uk); B = int(b.max()) + 1
    nb = np.zeros((B, K)); wb = np.zeros((B, K))
    np.add.at(nb, (b, ik), n); np.add.at(wb, (b, ik), w)
    nt, wt = nb.sum(0), wb.sum(0)
    lobo = 0.0
    for bi in range(B):
        ntr, wtr = nt - nb[bi], wt - wb[bi]
        flip = (2 * wtr > ntr) & (ntr >= min_n)
        lobo += ((2 * wb[bi] - nb[bi]) * flip).sum()
    # within-program (profile): per trace, decide on h1, score on h2
    prof, prof_tot = 0.0, 0.0
    tr_id = np.concatenate([np.full(len(c), t) for t, (_, _, c, _, _) in enumerate(T)])
    # pair halves of the same trace: T is ordered (trace0 h1, trace0 h2, trace1 h1, ...)
    for t in range(0, len(T), 2):
        _, _, c1, n1, w1 = T[t]; _, _, c2, n2, w2 = T[t + 1]
        k1, k2 = (c1 & mask).astype(np.int64), (c2 & mask).astype(np.int64)
        u = np.unique(np.r_[k1, k2])
        a1 = np.searchsorted(u, k1); a2 = np.searchsorted(u, k2)
        N1 = np.bincount(a1, n1, len(u)); W1 = np.bincount(a1, w1, len(u))
        N2 = np.bincount(a2, n2, len(u)); W2 = np.bincount(a2, w2, len(u))
        flip = (2 * W1 > N1) & (N1 >= min_n)
        prof += ((2 * W2 - N2) * flip).sum(); prof_tot += W2.sum()
    return lobo, wt.sum(), prof, prof_tot

def mask_of(groups):
    m = 0
    for g in groups:
        o, wd = OFF[g]; m |= ((1 << wd) - 1) << o
    return np.uint32(m)

def decode(code, groups):
    return ', '.join(f"{g}={(int(code) >> OFF[g][0]) & ((1 << OFF[g][1]) - 1)}" for g in groups)

def report():
    import csv
    js = sorted(glob.glob(os.path.join(PT, '*.json')))
    if not js: sys.exit("no per-trace results yet")
    S = [json.load(open(p)) for p in js]
    S = [s for s in S if s['mispredictions'] > 0]  # e.g. a trace TAGE predicts perfectly carries no information
    lines = []
    def P(s=''): lines.append(s); print(s)

    # ---------------- A
    P("=" * 100); P("A. WHY TAGE-SC-L MISPREDICTS: attribution of second-half mispredictions"); P("=" * 100)
    P(f"{'trace':<28}{'misp(h2)':>10}" + ''.join(f"{c:>13}" for c in CATS) + f"{'big new':>9}{'cap net':>9}")
    tot = {c: 0 for c in CATS}; totm = 0; arows = []; capnet_tot = [0, 0]
    for s in S:
        a = s['attribution_h2']; m = max(a['total_h2'], 1); totm += a['total_h2']
        for c in CATS: tot[c] += a[c]
        bn, bf = a.get('big_new_errors_h2'), a.get('big_fixed_h2')
        net = (bf - bn) if bn is not None and bf is not None else None
        if net is not None: capnet_tot[0] += net; capnet_tot[1] += a['total_h2']
        P(f"{s['trace']:<28}{a['total_h2']:>10,}" + ''.join(f"{100 * a[c] / m:>12.1f}%" for c in CATS)
          + (f"{100 * bn / m:>8.1f}%{100 * net / m:>8.1f}%" if net is not None else f"{'n/a':>9}{'n/a':>9}"))
        arows.append({'trace': s['trace'], 'misp_h2': a['total_h2'], **{c: a[c] for c in CATS}, 'big_new': bn, 'big_net': net})
    P(f"{'ALL (count-weighted)':<28}{totm:>10,}" + ''.join(f"{100 * tot[c] / max(totm, 1):>12.1f}%" for c in CATS))
    eq = {c: np.mean([s['attribution_h2'][c] / max(s['attribution_h2']['total_h2'], 1) for s in S]) for c in CATS}
    P(f"{'ALL (each trace equal)':<28}{'':>10}" + ''.join(f"{100 * eq[c]:>12.1f}%" for c in CATS))
    P(f"16x TAGE, net (fixed minus new errors), traces with an aligned big run: {100 * capnet_tot[0] / max(capnet_tot[1], 1):.1f}% of mispredictions")
    P("note: 'learnable' only covers the hardest branches, so it is a lower bound; 'big new' = mispredictions the big TAGE adds;")
    P("      'capacity' counts every misprediction the big TAGE avoids, which includes luck on random-like branches; 'cap net' is the honest gain")
    with open(os.path.join(OUT, 'attribution.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(arows[0].keys())); w.writeheader(); w.writerows(arows)

    # ---------------- B
    import pandas as pd
    bfiles = sorted(glob.glob(os.path.join(PT, '*.branches.csv')))
    df = pd.concat([pd.read_csv(p) for p in bfiles], ignore_index=True)
    def behaviour(x):  # what the branch's outcome stream looks like
        if x['kind'] == 'easy': return 'easy (control)'
        t, f = x['taken_rate'], x['flip_vs_random']
        if f < 0.85: return 'patterned: runs'
        if f > 1.15: return 'patterned: alternating'
        if 0.3 <= t <= 0.7: return '50/50, random-like'
        if t < 0.15 or t > 0.85: return 'biased, rare exceptions'
        return 'moderately biased'
    def cause(x):  # what could fix it (first match)
        if x['kind'] == 'easy': return '-'
        if x.get('capacity_net', np.nan) >= 0.3: return 'more TAGE capacity'
        if x.get('learner_net_share', np.nan) >= 0.10: return 'learnable from history'
        if x['cat_corrector'] >= 0.3: return 'SC/loop overrides'
        return 'history-exhausted'
    df['behaviour'] = df.apply(behaviour, axis=1)
    df['cause'] = df.apply(cause, axis=1)
    df['rule_class'] = df['behaviour']
    df.to_csv(os.path.join(OUT, 'branches.csv'), index=False)
    hard = df[df.kind == 'hard']
    P(); P("=" * 100); P(f"B. HARD BRANCHES ({len(hard)} branches over {df.trace.nunique()} traces)"); P("=" * 100)
    P("share of hard-branch mispredictions, by behaviour (rows) and what could fix them (columns):")
    ct = pd.crosstab(hard.behaviour, hard.cause, values=hard.mispred, aggfunc='sum').fillna(0)
    ct = 100 * ct / ct.values.sum()
    ct['ALL'] = ct.sum(axis=1); ct.loc['ALL'] = ct.sum(axis=0)
    P(ct.to_string(float_format=lambda v: f"{v:5.1f}"))
    P("\nnumber of branches:")
    P(pd.crosstab(hard.behaviour, hard.cause, margins=True).to_string())
    P("rules: behaviour from taken rate and flips vs a random sequence (runs < 0.85 < random < 1.15 < alternating);")
    P("       cause = first of: 16x TAGE net-fixes >= 30% | offline trees net-fix >= 10% | >= 30% are SC/loop overrides | else history-exhausted")
    num = ['taken_rate', 'flip_vs_random', 'final_acc', 'burst_lift', 'long_provider_in_misses', 'highconf_in_misses',
           'sc_flip_rate', 'takeover_in_misses', 'aliased_rate', 'mispred_rate']
    Xd = hard[num].replace([np.inf, -np.inf], np.nan)
    Xd = Xd.fillna(Xd.median())
    Xd['burst_lift'] = np.log1p(Xd['burst_lift'].clip(lower=0))
    X = Xd.values
    if len(hard) >= 12:
        from sklearn.preprocessing import StandardScaler
        from sklearn.cluster import KMeans
        from sklearn.tree import DecisionTreeClassifier, export_text
        Z = StandardScaler().fit_transform(X)
        k = min(6, len(hard) // 4)
        cl = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Z)
        hard = hard.assign(cluster=cl)
        P("\nk-means clusters vs rule classes (rows: cluster, cells: number of branches) -- agreement means the classes are real:")
        P(pd.crosstab(hard.cluster, hard.behaviour).to_string())
        P("\ncluster centres (median of each feature):")
        P(hard.groupby('cluster')[num].median().to_string(float_format=lambda v: f"{v:.2f}"))
        fixable = (hard['cause'] != 'history-exhausted').astype(int)
        if fixable.nunique() == 2:
            dt = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=0).fit(X, fixable)
            P("\ndecision tree: which branches are 'fixable' (cause is not history-exhausted)")
            P(export_text(dt, feature_names=num))
    P("\nhardest 15 branches suite-wide:")
    P(hard.sort_values('mispred', ascending=False).head(15)[['trace', 'pc', 'mispred', 'taken_rate', 'flip_vs_random', 'final_acc',
                                                            'learner_net_share', 'capacity_net', 'cat_corrector', 'behaviour', 'cause']].to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # ---------------- C
    P(); P("=" * 100); P("C. STATE SEARCH: which signals tell us the final prediction is about to be wrong"); P("=" * 100)
    names = [s['trace'] for s in S]
    bids = {b: i for i, b in enumerate(sorted({bench_of(n) for n in names}))}
    T = []
    for n in names:
        z = np.load(os.path.join(PT, f'{n}.npz'))
        T.append((bids[bench_of(n)], 0, z['h1_code'], z['h1_n'], z['h1_w']))
        T.append((bids[bench_of(n)], 1, z['h2_code'], z['h2_n'], z['h2_w']))
    P(f"{len(names)} traces, {len(bids)} benchmarks. Gain = mispredictions fixed minus new ones caused by flipping, % of all mispredictions.")
    P("  LOBO    : table learned on the other benchmarks, scored on the held-out one (a fixed circuit)")
    P("  profile : table learned on the first half of the same trace, scored on the second (a per-program table)")
    ref = [('TAGE signals only', [g for g, _ in GROUPS[:10]]), ('all signals', [g for g, _ in GROUPS])]
    for lbl, gs in ref:
        lo, lt, pr, pt = eval_state(T, mask_of(gs))
        P(f"  {lbl:<26} bits {sum(OFF[g][1] for g in gs):>2}   LOBO {100 * lo / lt:+.2f}%   profile {100 * pr / pt:+.2f}%")
    P("\ngreedy forward selection (by LOBO gain):")
    chosen, best, srows = [], -1e18, []
    cand = [g for g, _ in GROUPS]
    while cand:
        scores = []
        for g in cand:
            lo, lt, pr, pt = eval_state(T, mask_of(chosen + [g]))
            scores.append((lo, g, lt, pr, pt))
        lo, g, lt, pr, pt = max(scores)
        if lo <= best: break
        best = lo; chosen.append(g); cand.remove(g)
        bits = sum(OFF[x][1] for x in chosen)
        P(f"  + {g:<20} bits {bits:>2}   LOBO {100 * lo / lt:+.2f}%   profile {100 * pr / pt:+.2f}%")
        srows.append({'step': len(chosen), 'added': g, 'bits': bits, 'lobo_pct': 100 * lo / lt, 'profile_pct': 100 * pr / pt})
    with open(os.path.join(OUT, 'state_search.csv'), 'w', newline='') as f:
        if srows:
            w = csv.DictWriter(f, fieldnames=list(srows[0].keys())); w.writeheader(); w.writerows(srows)
    if chosen:
        m = mask_of(chosen)
        allc = np.concatenate([(c & m) for _, _, c, _, _ in T]); alln = np.concatenate([n for *_, n, _ in T]); allw = np.concatenate([w for *_, w in T])
        u, iv = np.unique(allc, return_inverse=True)
        N_ = np.bincount(iv, alln); W_ = np.bincount(iv, allw)
        gain = 2 * W_ - N_
        top = np.argsort(-gain)[:10]
        P("\nstates where flipping pays most (pooled over all traces):")
        for t in top:
            if gain[t] <= 0: break
            P(f"  wrong {100 * W_[t] / N_[t]:5.1f}% of {int(N_[t]):>9,}  net fix {int(gain[t]):>8,}   {decode(u[t], chosen)}")

    # why a universal flip table finds (almost) nothing: the most error-prone states
    m = mask_of([g for g, _ in GROUPS])
    allc = np.concatenate([(c & m) for _, _, c, _, _ in T]); alln = np.concatenate([n for *_, n, _ in T]); allw = np.concatenate([w for *_, w in T])
    u, iv = np.unique(allc, return_inverse=True)
    N_ = np.bincount(iv, alln); W_ = np.bincount(iv, allw)
    big = N_ >= 1000
    P(f"\nmost error-prone states with all signals (pooled, states seen >= 1,000 times): flipping pays only above 50% wrong")
    for t in np.argsort(-(W_ / np.maximum(N_, 1)) * big)[:5]:
        P(f"  wrong {100 * W_[t] / N_[t]:5.1f}% of {int(N_[t]):>9,}   {decode(u[t], [g for g, _ in GROUPS])}")

    # ---------------- C2: per-branch offline table (profile mode)
    P(); P("-" * 100)
    P("C2. PER-BRANCH OFFLINE TABLE (the professors' table, loaded per program)")
    P("    state always includes a 10-bit hash of the branch address; learned on the first half, scored on the second")
    P("-" * 100)
    pairs = []
    for n in names:
        z = np.load(os.path.join(PT, f'{n}.npz'))
        if 'h1_code2' not in z: continue
        pairs.append((z['h1_code2'], z['h1_n2'], z['h1_w2'], z['h2_code2'], z['h2_n2'], z['h2_w2']))
    if not pairs:
        P("  (per-trace files predate this version: delete results/classify/analysis/per_trace and rerun)")
    else:
        def mask2(gs):
            mm = 0
            for g in gs:
                o, wd = OFF2[g]; mm |= ((1 << wd) - 1) << o
            return np.uint64(mm)
        def prof2(gs, min_n=20):
            mm = mask2(gs); gain = tot = 0.0
            for c1, n1, w1, c2, n2, w2 in pairs:
                k1, k2 = c1 & mm, c2 & mm
                uu = np.unique(np.r_[k1, k2]); a1 = np.searchsorted(uu, k1); a2 = np.searchsorted(uu, k2)
                N1 = np.bincount(a1, n1, len(uu)); W1 = np.bincount(a1, w1, len(uu))
                N2 = np.bincount(a2, n2, len(uu)); W2 = np.bincount(a2, w2, len(uu))
                flip = (2 * W1 > N1) & (N1 >= min_n)
                gain += ((2 * W2 - N2) * flip).sum(); tot += W2.sum()
            return 100 * gain / max(tot, 1)
        chosen2 = ['pc_hash']
        P(f"  pc_hash only{'':<22} bits 10   profile {prof2(chosen2):+.2f}%")
        cand2 = [g for g, _ in GROUPS2 if g != 'pc_hash']
        best2 = prof2(chosen2)
        while cand2:
            sc = sorted(((prof2(chosen2 + [g]), g) for g in cand2), reverse=True)
            v, g = sc[0]
            if v <= best2 + 0.01: break
            best2 = v; chosen2.append(g); cand2.remove(g)
            if g == 'pc_hist8' and 'pc_hist4' in cand2: cand2.remove('pc_hist4')
            if g == 'pc_hist4' and 'pc_hist8' in cand2: cand2.remove('pc_hist8')
            P(f"  + {g:<30} bits {sum(OFF2[x][1] for x in chosen2):>2}   profile {v:+.2f}%")
        P(f"  table: 2^{sum(OFF2[x][1] for x in chosen2)} one-bit entries (flip / keep)")

    # ---------------- D
    P(); P("=" * 100); P("D. DO MISPREDICTIONS CLUSTER, AND DOES ONE BRANCH HURT ANOTHER?"); P("=" * 100)
    P(f"{'trace':<28}" + ''.join(f"{'k=' + str(k):>7}" for k in [1, 2, 4, 8, 16, 64]) + f"{'P(m|m) same pc':>16}{'P(m|hit)':>10}{'after takeover':>16}{'aliased':>9}")
    for s in S:
        c = s['clustering']; L = c['lift']
        f = lambda v: f"{v:>7.1f}" if v is not None else f"{'-':>7}"
        P(f"{s['trace']:<28}" + ''.join(f(L[str(k)]) for k in [1, 2, 4, 8, 16, 64]) +
          f"{100 * (c['same_pc_miss_after_miss'] or 0):>15.1f}%{100 * (c['same_pc_miss_after_hit'] or 0):>9.2f}%"
          f"{100 * c['misp_after_takeover_share']:>15.2f}%{100 * c['aliased_provider_share']:>8.2f}%")
    P("k columns: P(miss at t | miss at t-k) / P(miss).  'after takeover': share of mispredictions right after another branch took the entry.")

    open(os.path.join(OUT, 'report.txt'), 'w').write('\n'.join(lines) + '\n')

    # ---------------- figures
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(13, 5.5))
        cols = {'cold': '#c9c3b6', 'capacity': '#2f6fb0', 'corrector': '#8fb3dc', 'learnable': '#e8a33d', 'unexplained': '#b4501e'}
        labels = [a['trace'].replace('_s', '') for a in arows]
        bottom = np.zeros(len(arows))
        for c in CATS:
            v = np.array([100 * a[c] / max(a['misp_h2'], 1) for a in arows])
            ax.bar(labels, v, bottom=bottom, color=cols[c], label=c, edgecolor='white', linewidth=0.5); bottom += v
        ax.set_ylabel('% of second-half mispredictions'); ax.set_ylim(0, 100)
        ax.set_title('Why TAGE-SC-L mispredicts, per trace'); ax.legend(ncol=5, loc='upper center', bbox_to_anchor=(0.5, -0.32), frameon=False)
        plt.xticks(rotation=60, ha='right', fontsize=8); plt.tight_layout(); plt.savefig(os.path.join(OUT, 'attribution.png'), dpi=150); plt.close()
        if srows:
            fig, ax = plt.subplots(figsize=(7, 4.2))
            ax.plot([r['bits'] for r in srows], [r['lobo_pct'] for r in srows], 'o-', color='#2f6fb0', label='LOBO (unseen programs)')
            ax.plot([r['bits'] for r in srows], [r['profile_pct'] for r in srows], 's--', color='#b4501e', label='profile (same program)')
            for r in srows: ax.annotate(r['added'], (r['bits'], r['lobo_pct']), fontsize=7, rotation=30, xytext=(3, 4), textcoords='offset points')
            ax.axhline(0, color='#999', lw=0.8); ax.set_xlabel('state bits'); ax.set_ylabel('net mispredictions fixed (%)')
            ax.set_title('Flip-table gain vs state size'); ax.legend(frameon=False); plt.tight_layout()
            plt.savefig(os.path.join(OUT, 'state_search.png'), dpi=150); plt.close()
    except Exception as e:
        print("figures skipped:", e)
    print(f"\nwritten: {OUT}/report.txt, attribution.csv, branches.csv, state_search.csv, *.png")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--report', action='store_true'); ap.add_argument('traces', nargs='*')
    a = ap.parse_args()
    if not a.report:
        names = a.traces or sorted(os.path.basename(p)[:-len('.normal.bin.gz')] for p in glob.glob(os.path.join(RES, '*.normal.bin.gz')))
        todo = [n for n in names if not os.path.exists(os.path.join(PT, f'{n}.json'))]
        print(f"{len(names)} traces, {len(todo)} to analyse")
        if todo:
            with Pool(_PAR) as pool:
                list(pool.imap_unordered(safe_process, todo))
    report()

if __name__ == '__main__':
    main()
