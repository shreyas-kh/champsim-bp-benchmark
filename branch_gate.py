#!/usr/bin/env python3
"""
branch_gate.py: how do we recognise the few branches that cause most of TAGE-SC-L's mispredictions,
using only things a predictor could measure while running and that mean the same in every program?

  PAR=2 python3 branch_gate.py            per-trace features (resumable) + report
  python3 branch_gate.py --report         rebuild the report only

Input : results/classify/<trace>.normal.bin.gz     (probe logs from run_classify.sh)
        results/classify/analysis/branches.csv     (optional: fixable labels from classify_suite.py)
Output: results/classify/gate/
          per_trace/<trace>.csv           one row per branch: features (first half, first K runs) + labels (second half)
          report.txt, features_all.csv, coverage.png

Setup (decide early, judge later):
  features are measured on the FIRST half of each trace (or on a branch's first K executions);
  labels and coverage are measured on the SECOND half. "Hard" = the branches that together cover 90%
  (also 50%) of the trace's second-half mispredictions. Every model is tested leave-one-benchmark-out:
  trained on 9 benchmarks, scored on the 10th, since one fixed classifier must work on unseen programs.

Experiments:
  1. what is common: each feature's power to separate hard from other branches (AUC), with and
     without the features that are just "it mispredicts a lot"; a small readable decision tree
  2. the gate: a table with room for B branches keeps the B highest-scoring ones per trace;
     coverage = share of second-half mispredictions inside them. Scores compared:
     oracle (hindsight), miss counter, miss rate, logistic regression, boosted trees, trees without miss features
  3. detection delay: the same, deciding after only the first K executions of each branch
  4. phase behaviour: how many hard branches are active at once, and how fast the set changes
  5. (if branches.csv exists) among hard branches: can features tell "fixable" from "hopeless"?
"""
import argparse, gzip, os, sys, glob, time
from multiprocessing import Pool
_PAR = int(os.environ.get('PAR', 2))
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, str(max(1, (os.cpu_count() or 2) // _PAR)))
import numpy as np

RES = 'results/classify'
OUT = os.path.join(RES, 'gate')
PT = os.path.join(OUT, 'per_trace')
FULL = np.dtype([('seq', '<u4'), ('instr', '<u4'), ('pc', '<u8'), ('stolen_by', '<u8'), ('victim_pc', '<u8'),
                 ('lsum', '<i2'), ('thres', '<i2'), ('prov_ctr', 'i1'), ('alt_ctr', 'i1'), ('prov_u', 'u1'),
                 ('hitbank', 'u1'), ('altbank', 'u1'), ('n_alloc', 'u1'), ('flags', '<u2')])
OUTCOME, FINAL, TAGE, LONGEST, ALT, INTER, LOOP_USED, LOOP_PRED, HIGH, MED, LOW, LOST, SHARED, SELF = range(14)
MIN_EXEC = 100                 # executions needed in the feature window to describe a branch
KS = [32, 128, 512, 2048]      # detection-delay windows
BUDGETS = [4, 8, 16, 32, 64]   # gate table sizes
MISS_FEATURES = {'miss_rate', 'tage_miss_rate', 'misses_per_kbr', 'miss_rate_highconf', 'misses_at_highconf',
                 'burst_lift', 'glob_miss_context', 'sc_override_acc'}

def bit(a, b): return ((a['flags'] >> b) & 1).astype(bool)

def load(path):
    with gzip.open(path, 'rb') as f:
        raw = f.read()
    if raw[:8] != b'TPV2FULL' or (len(raw) - 8) % FULL.itemsize:
        raise ValueError(f'{path}: not a complete full probe log')
    return np.frombuffer(raw[8:], dtype=FULL)

def cond_entropy(gid, key, out, sel, G, K):
    """H(outcome | key) per branch, over selected instances. key in [0, K)."""
    idx = (gid[sel].astype(np.int64) * K + key[sel]) * 2 + out[sel]
    c = np.bincount(idx, minlength=G * K * 2).reshape(G, K, 2).astype(np.float64)
    n = c.sum(2); tot = n.sum(1)
    p1 = np.divide(c[:, :, 1], n, out=np.zeros_like(n), where=n > 0)
    h = -(np.where(p1 > 0, p1 * np.log2(np.where(p1 > 0, p1, 1)), 0) + np.where(p1 < 1, (1 - p1) * np.log2(np.where(p1 < 1, 1 - p1, 1)), 0))
    return np.divide((n * h).sum(1), tot, out=np.full(G, np.nan), where=tot > 0)

def features(A, sel, G):
    """Per-branch features over the selected instances (arrays in A are in branch-sorted order)."""
    g = A['gid'][sel]
    def S(x): return np.bincount(g, weights=x[sel].astype(np.float64), minlength=G)
    n = np.bincount(g, minlength=G).astype(np.float64)
    nz = np.maximum(n, 1)
    def R(x): return S(x) / nz
    f = {}
    f['exec'] = n
    f['execs_per_kbr'] = 1000 * n / max(sel.sum(), 1)
    f['miss_rate'] = R(A['wrong'])
    f['misses_per_kbr'] = 1000 * S(A['wrong']) / max(sel.sum(), 1)
    f['tage_miss_rate'] = R(A['tagew'])
    tk = R(A['out']); f['taken_rate'] = tk; f['bias'] = np.abs(tk - 0.5) * 2
    fl = R(A['flip']); f['flip_rate'] = fl
    exp = 2 * tk * (1 - tk); f['flip_vs_random'] = np.divide(fl, exp, out=np.full(G, np.nan), where=exp > 1e-6)
    tr = S(A['trun']); nr = S(A['nrun'])
    f['mean_taken_run'] = np.divide(S(A['out']), tr, out=np.zeros(G), where=tr > 0)
    f['mean_nottaken_run'] = np.divide(n - S(A['out']), nr, out=np.zeros(G), where=nr > 0)
    f['H_local4'] = cond_entropy(A['gid'], A['pat4'], A['out'].astype(np.int64), sel, G, 16)
    f['H_local8'] = cond_entropy(A['gid'], A['pat8'], A['out'].astype(np.int64), sel, G, 256)
    f['H_global8'] = cond_entropy(A['gid'], A['g8'], A['out'].astype(np.int64), sel, G, 256)
    hb = 1.0 - (f['bias'] ** 2)  # cheap stand-in for H(outcome) ordering; exact H below
    p = np.clip(tk, 1e-9, 1 - 1e-9); f['H_outcome'] = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    f['local8_gain'] = f['H_outcome'] - f['H_local8']     # how much local history explains
    f['global8_gain'] = f['H_outcome'] - f['H_global8']
    for b, nm in enumerate(['bimodal', 'short', 'medium', 'long']): f[f'provider_{nm}'] = R(A['bank'] == b)
    for c, nm in enumerate(['high', 'med', 'low']): f[f'conf_{nm}'] = R(A['conf'] == c)
    hi = A['conf'] == 0
    f['miss_rate_highconf'] = np.divide(S(hi & A['wrong']), S(hi), out=np.full(G, np.nan), where=S(hi) > 0)
    f['misses_at_highconf'] = np.divide(S(hi & A['wrong']), S(A['wrong']), out=np.full(G, np.nan), where=S(A['wrong']) > 0)
    f['alt_used'] = R(A['alt_used']); f['tage_alt_disagree'] = R(A['disagree'])
    f['provider_weak'] = R(A['weak']); f['provider_useful'] = R(A['useful']); f['mean_abs_ctr'] = R(A['actr'])
    f['sc_override_rate'] = R(A['scflip'])
    so = S(A['scflip'])
    f['sc_override_acc'] = np.divide(S(A['scflip'] & ~A['wrong']), so, out=np.full(G, np.nan), where=so > 0)
    f['sc_margin'] = R(A['margin'])
    f['loop_used'] = R(A['loop'])
    f['allocs_per_exec'] = R(A['nalloc']); f['takeover_rate'] = R(A['lost']); f['aliased_rate'] = R(A['shared'])
    pw = A['prev_wrong']; spw = S(pw)
    pm = np.divide(S(pw & A['wrong']), spw, out=np.full(G, np.nan), where=spw > 0)
    f['burst_lift'] = np.divide(pm, f['miss_rate'], out=np.full(G, np.nan), where=f['miss_rate'] > 0)
    f['glob_miss_context'] = R(A['g16'])
    f['branch_density'] = R(A['gap'])  # mean branches since this branch's previous execution (log2)
    return f

def process(name):
    t0 = time.time()
    r = load(os.path.join(RES, f'{name}.normal.bin.gz'))
    N = len(r)
    if N == 0: return None
    out = bit(r, OUTCOME); fin = bit(r, FINAL); tage = bit(r, TAGE); inter = bit(r, INTER)
    wrong = fin != out
    idx = np.arange(N)
    # global context in sequence order
    g8 = np.zeros(N, np.int64)
    for k in range(1, 9):
        g8[k:] |= out[:-k].astype(np.int64) << (k - 1)
    csw = np.r_[0, np.cumsum(wrong)]
    g16 = (csw[idx] - csw[np.maximum(0, idx - 16)]) / 16.0
    # branch-sorted order
    order = np.argsort(r['pc'], kind='stable')
    ps = r['pc'][order]
    newg = np.r_[True, ps[1:] != ps[:-1]]
    gid = np.cumsum(newg) - 1; G = int(gid[-1]) + 1
    start = np.flatnonzero(newg)[gid]
    i_s = np.arange(N); pos = i_s - start
    upc = ps[newg]
    o_s = out[order]
    def prev(a, k=1):
        res = np.zeros(N, a.dtype); ok = pos >= k; res[ok] = a[i_s[ok] - k]; return res, ok
    p1, h1ok = prev(o_s, 1)
    pat4 = np.zeros(N, np.int64); pat8 = np.zeros(N, np.int64)
    for k in range(1, 9):
        v, _ = prev(o_s, k)
        if k <= 4: pat4 |= v.astype(np.int64) << (k - 1)
        pat8 |= v.astype(np.int64) << (k - 1)
    seq_s = order  # sequence index of each sorted instance
    pseq, _ = prev(seq_s, 1)
    gap = np.where(h1ok, np.log2(np.maximum(seq_s - pseq, 1)), 0.0)
    w_s = wrong[order]
    pw, _ = prev(w_s, 1)
    hb = r['hitbank'].astype(int)[order]
    A = {'gid': gid, 'out': o_s, 'wrong': w_s, 'tagew': (tage != out)[order],
         'flip': h1ok & (o_s != p1), 'trun': o_s & (~h1ok | ~p1), 'nrun': ~o_s & (~h1ok | p1),
         'pat4': pat4, 'pat8': pat8, 'g8': g8[order],
         'bank': np.select([hb == 0, hb <= 8, hb <= 20], [0, 1, 2], 3),
         'conf': np.select([bit(r, HIGH)[order], bit(r, MED)[order], bit(r, LOW)[order]], [0, 1, 2], 3),
         'alt_used': (tage != bit(r, LONGEST))[order] & (hb > 0), 'disagree': (bit(r, LONGEST) != bit(r, ALT))[order],
         'weak': (hb > 0) & (np.abs(2 * r['prov_ctr'].astype(int)[order] + 1) == 1), 'useful': r['prov_u'][order] > 0,
         'actr': np.abs(2 * r['prov_ctr'].astype(int)[order] + 1) * (hb > 0),
         'scflip': (fin != inter)[order],
         'margin': np.minimum(np.abs(r['lsum'].astype(float)) / np.maximum(r['thres'].astype(float), 1), 4)[order],
         'loop': bit(r, LOOP_USED)[order], 'nalloc': r['n_alloc'][order].astype(float),
         'lost': bit(r, LOST)[order], 'shared': bit(r, SHARED)[order], 'prev_wrong': pw & h1ok,
         'g16': g16[order], 'gap': gap}
    h2_s = order >= N // 2
    # labels from the second half
    m2 = np.bincount(gid[h2_s], minlength=G); e2 = np.bincount(gid[h2_s], weights=None, minlength=G)
    m2 = np.bincount(gid[h2_s], weights=w_s[h2_s].astype(float), minlength=G)
    tot2 = max(m2.sum(), 1)
    rank = np.argsort(-m2); cum = np.cumsum(m2[rank]) / tot2
    lab90 = np.zeros(G, bool); lab50 = np.zeros(G, bool)
    lab90[rank[:np.searchsorted(cum, 0.90) + 1]] = True; lab50[rank[:np.searchsorted(cum, 0.50) + 1]] = True
    lab90 &= m2 > 0; lab50 &= m2 > 0
    import pandas as pd
    fh1 = features(A, ~h2_s, G)
    df = pd.DataFrame({k: v for k, v in fh1.items()})
    for K in KS:
        fk = features(A, pos < K, G)
        for k, v in fk.items(): df[f'K{K}__{k}'] = v
    df.insert(0, 'pc', [f'{int(p):x}' for p in upc]); df.insert(0, 'trace', name)
    df['misp_h2'] = m2; df['exec_h2'] = np.bincount(gid[h2_s], minlength=G)
    df['trace_misp_h2'] = tot2; df['hard90'] = lab90; df['hard50'] = lab50
    # phase behaviour: 10 chunks of the whole window
    chunk_sizes, jacc, prev_set = [], [], None
    for c in range(10):
        sel = (order >= c * N // 10) & (order < (c + 1) * N // 10)
        mc = np.bincount(gid[sel], weights=w_s[sel].astype(float), minlength=G)
        if mc.sum() == 0: continue
        rk = np.argsort(-mc); cu = np.cumsum(mc[rk]) / mc.sum()
        sset = set(rk[:np.searchsorted(cu, 0.90) + 1][mc[rk[:np.searchsorted(cu, 0.90) + 1]] > 0].tolist())
        chunk_sizes.append(len(sset))
        if prev_set is not None: jacc.append(len(sset & prev_set) / max(len(sset | prev_set), 1))
        prev_set = sset
    h1hard_m = np.bincount(gid[~h2_s], weights=w_s[~h2_s].astype(float), minlength=G)
    rk = np.argsort(-h1hard_m); cu = np.cumsum(h1hard_m[rk]) / max(h1hard_m.sum(), 1)
    h1set = np.zeros(G, bool); h1set[rk[:np.searchsorted(cu, 0.90) + 1]] = True
    df['hard90_h1'] = h1set & (h1hard_m > 0)
    df['new_in_h2'] = fh1['exec'] == 0
    df.attrs = {}
    os.makedirs(PT, exist_ok=True)
    df.to_csv(os.path.join(PT, f'{name}.csv'), index=False)
    with open(os.path.join(PT, f'{name}.phase'), 'w') as fh:
        fh.write(f"{np.median(chunk_sizes) if chunk_sizes else 0} {max(chunk_sizes) if chunk_sizes else 0} "
                 f"{np.mean(jacc) if jacc else float('nan')}\n")
    print(f"done {name}: {G:,} branches, {int(lab90.sum())} hard (90%), {time.time() - t0:.0f}s", flush=True)
    return name

def safe(name):
    try: return process(name)
    except Exception as e:
        print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True); return None

# ------------------------------------------------------------------------------------------------ report
def bench(t): return t.split('-')[0]

def report():
    import warnings; warnings.filterwarnings('ignore')
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.tree import DecisionTreeClassifier, export_text
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    files = sorted(glob.glob(os.path.join(PT, '*.csv')))
    if not files: sys.exit('no per-trace results')
    D = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    D = D[D.trace_misp_h2 > 1]
    D['bench'] = D.trace.map(bench)
    base = [c for c in D.columns if '__' not in c and c not in ('trace', 'pc', 'misp_h2', 'exec_h2', 'trace_misp_h2', 'hard90', 'hard50',
                                                                 'hard90_h1', 'new_in_h2', 'bench', 'exec')]
    base = base + ['exec']
    lines = []
    def P(s=''): lines.append(s); print(s)
    E = D[D['exec'] >= MIN_EXEC].copy()
    E[base] = E[base].replace([np.inf, -np.inf], np.nan)
    tot_all = D.groupby('trace').trace_misp_h2.first().sum()
    P('=' * 100); P('BRANCH GATE: recognising the branches that cause most mispredictions'); P('=' * 100)
    P(f"{D.trace.nunique()} traces, {D.bench.nunique()} benchmarks, {len(D):,} branches; {len(E):,} with >= {MIN_EXEC} executions in the first half")
    P(f"hard (cover 90% of 2nd-half mispredictions): {int(D.hard90.sum())} branches, {100 * D.hard90.mean():.2f}% of all branches")
    lost_new = D[D.new_in_h2 | (D['exec'] < MIN_EXEC)].misp_h2.sum() / tot_all
    P(f"mispredictions in branches with < {MIN_EXEC} first-half executions (no early features): {100 * lost_new:.1f}%")
    P(f"hard set stability: {100 * D[D.hard90].hard90_h1.mean():.0f}% of 2nd-half hard branches were already hard in the 1st half,")
    P(f"  carrying {100 * D[D.hard90 & D.hard90_h1].misp_h2.sum() / D[D.hard90].misp_h2.sum():.0f}% of the hard mispredictions")

    # 1. univariate separation
    P(); P('-' * 100); P('1. WHAT IS COMMON: how well each feature alone separates hard branches (AUC, 0.5 = useless, 1 = perfect)'); P('-' * 100)
    P("   'direction' says whether hard branches have higher (+) or lower (-) values. Medians: hard vs other branches.")
    y = E.hard90.values
    res = []
    for c in base:
        v = E[c].values
        ok = ~np.isnan(v)
        if ok.sum() < 50 or len(np.unique(y[ok])) < 2: continue
        a = roc_auc_score(y[ok], v[ok])
        res.append((max(a, 1 - a), '+' if a >= 0.5 else '-', c, np.nanmedian(v[ok & y]), np.nanmedian(v[ok & ~y])))
    res.sort(reverse=True)
    P(f"   {'feature':<22}{'AUC':>6}{'dir':>5}{'hard med':>11}{'other med':>11}   {'(miss-related)' }")
    for a, d, c, mh, mo in res:
        P(f"   {c:<22}{a:6.3f}{d:>5}{mh:>11.3f}{mo:>11.3f}   {'*' if c in MISS_FEATURES else ''}")

    feats_all = base
    feats_nomiss = [c for c in base if c not in MISS_FEATURES]
    def model(kind):
        if kind == 'logistic':
            return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced'))
        return HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=15, learning_rate=0.05, class_weight='balanced', random_state=0)
    def lobo_scores(df, cols, kind, label='hard90'):
        X = df[cols].replace([np.inf, -np.inf], np.nan)
        X = X.loc[:, X.notna().any() & (X.nunique() > 1)]      # drop empty / constant columns
        X = X.fillna(X.median())
        cols = list(X.columns); df = df.assign(**{c: X[c] for c in cols})
        s = pd.Series(np.nan, index=df.index)
        for b in df.bench.unique():
            tr, te = df.bench != b, df.bench == b
            if df.loc[tr, label].nunique() < 2: continue
            m = model(kind).fit(df.loc[tr, cols].values, df.loc[tr, label].values)
            s[te] = m.predict_proba(df.loc[te, cols].values)[:, 1]
        return s
    P(); P("   leave-one-benchmark-out AUC of combined models:")
    S = {}
    for nm, cols, kind in [('logistic, all features', feats_all, 'logistic'), ('boosted trees, all features', feats_all, 'trees'),
                           ('boosted trees, NO miss features', feats_nomiss, 'trees')]:
        S[nm] = lobo_scores(E, cols, kind)
        ok = S[nm].notna()
        P(f"   {nm:<34} AUC {roc_auc_score(E.hard90[ok], S[nm][ok]):.3f}")
    P("   (the 'NO miss features' model asks: apart from 'it mispredicts a lot', is anything else typical of hard branches?)")
    dt = DecisionTreeClassifier(max_depth=3, min_samples_leaf=30, class_weight='balanced', random_state=0)
    Xt = E[feats_nomiss]
    Xt = Xt.loc[:, Xt.notna().any() & (Xt.nunique() > 1)]
    Xt = Xt.fillna(Xt.median())
    dt.fit(Xt.values, E.hard90.values)
    P("\n   readable tree WITHOUT miss features (what hard branches look like):")
    for l in export_text(dt, feature_names=list(Xt.columns)).splitlines(): P('   ' + l)

    # 2. gate coverage at a table budget
    P(); P('-' * 100); P('2. THE GATE: a table holding B branches keeps the B highest-scoring per trace. Coverage = share of'); P('   ALL second-half mispredictions inside them (misprediction-weighted over traces)'); P('-' * 100)
    scorers = {'oracle (hindsight)': D.misp_h2, 'miss counter (1st half)': D.misses_per_kbr.fillna(0),
               'miss rate (1st half)': D.miss_rate.where(D['exec'] >= MIN_EXEC, 0).fillna(0)}
    for nm, s in S.items():
        scorers[nm] = pd.Series(0.0, index=D.index); scorers[nm].loc[s.index] = s.fillna(0)
    covrows = {}
    P(f"   {'score':<34}" + ''.join(f"{'B=' + str(b):>8}" for b in BUDGETS))
    for nm, s in scorers.items():
        row = []
        for b in BUDGETS:
            cov = 0.0
            for t, g in D.assign(_s=s).groupby('trace'):
                cov += g.nlargest(b, '_s').misp_h2.sum()
            row.append(100 * cov / tot_all)
        covrows[nm] = row
        P(f"   {nm:<34}" + ''.join(f"{v:>7.1f}%" for v in row))

    # 3. detection delay
    P(); P('-' * 100); P('3. DETECTION DELAY: deciding after only the first K executions of each branch (coverage at B=16)'); P('-' * 100)
    for K in KS:
        cols = [f'K{K}__{c}' for c in base]
        EK = D[D[f'K{K}__exec'] >= min(K, MIN_EXEC) // 2].copy()
        EK[cols] = EK[cols].replace([np.inf, -np.inf], np.nan)
        out_row = []
        for nm, sc in [('miss counter', EK[f'K{K}__miss_rate']), ('boosted trees', lobo_scores(EK, cols, 'trees'))]:
            s = pd.Series(0.0, index=D.index); s.loc[sc.index] = sc.fillna(0)
            cov = sum(g.nlargest(16, '_s').misp_h2.sum() for _, g in D.assign(_s=s).groupby('trace'))
            out_row.append(f"{nm} {100 * cov / tot_all:5.1f}%")
        P(f"   K = {K:>5}:  " + "   ".join(out_row))

    # 4. phase behaviour
    P(); P('-' * 100); P('4. PHASES: how many hard branches are active at once (per 1/10 of the window) and how stable the set is'); P('-' * 100)
    P(f"   {'trace':<26}{'median set':>11}{'max set':>9}{'overlap with previous tenth':>30}")
    for f in sorted(glob.glob(os.path.join(PT, '*.phase'))):
        med, mx, jc = open(f).read().split()
        P(f"   {os.path.basename(f)[:-6]:<26}{float(med):>11.0f}{float(mx):>9.0f}{float(jc) * 100:>29.0f}%")
    P("   set = branches covering 90% of that tenth's mispredictions; overlap = Jaccard similarity with the previous tenth")

    # 5. fixable vs hopeless among hard branches
    bp = os.path.join(RES, 'analysis', 'branches.csv')
    if os.path.exists(bp):
        B = pd.read_csv(bp)
        B = B[B.kind == 'hard']
        if 'learner_net_share' in B.columns:
            B['fixable'] = (B.learner_net_share.fillna(0) >= 0.10) | (B.get('capacity_net', pd.Series(0, index=B.index)).fillna(0) >= 0.30)
            M = B[['trace', 'pc', 'fixable']].merge(E, on=['trace', 'pc'])
            if len(M) > 30 and M.fixable.nunique() == 2:
                P(); P('-' * 100); P(f"5. AMONG HARD BRANCHES ({len(M)} with labels): which features separate 'fixable' from 'history-hopeless'?"); P('-' * 100)
                rr = []
                for c in base:
                    v = M[c].replace([np.inf, -np.inf], np.nan).values; ok = ~np.isnan(v)
                    if ok.sum() < 20 or M.fixable[ok].nunique() < 2: continue
                    a = roc_auc_score(M.fixable[ok], v[ok]); rr.append((max(a, 1 - a), '+' if a >= .5 else '-', c))
                for a, d, c in sorted(rr, reverse=True)[:12]:
                    P(f"   {c:<22}{a:6.3f}{d:>5}")
                P("   fixable = offline trees remove >= 10% of its mispredictions, or a 16x TAGE net-removes >= 30%")

    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, 'report.txt'), 'w').write('\n'.join(lines) + '\n')
    D.to_csv(os.path.join(OUT, 'features_all.csv'), index=False)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for nm, row in covrows.items():
            ax.plot(BUDGETS, row, 'o-' if 'oracle' not in nm else 'k--', label=nm, lw=1.5, ms=4)
        ax.set_xscale('log', base=2); ax.set_xticks(BUDGETS); ax.set_xticklabels(BUDGETS)
        ax.set_xlabel('gate table size B (branches per program)'); ax.set_ylabel('% of all mispredictions covered')
        ax.set_title('Gate coverage vs table size (unseen benchmarks)'); ax.grid(alpha=.3); ax.legend(fontsize=7, frameon=False)
        plt.tight_layout(); plt.savefig(os.path.join(OUT, 'coverage.png'), dpi=150); plt.close()
    except Exception as e:
        print('figure skipped:', e)
    print(f"\nwritten: {OUT}/report.txt, features_all.csv, coverage.png")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--report', action='store_true'); ap.add_argument('traces', nargs='*')
    a = ap.parse_args()
    if not a.report:
        names = a.traces or sorted(os.path.basename(p)[:-len('.normal.bin.gz')] for p in glob.glob(os.path.join(RES, '*.normal.bin.gz')))
        todo = [n for n in names if not os.path.exists(os.path.join(PT, f'{n}.csv'))]
        print(f"{len(names)} traces, {len(todo)} to process")
        if todo:
            with Pool(_PAR) as pool:
                list(pool.imap_unordered(safe, todo))
    report()

if __name__ == '__main__':
    main()
