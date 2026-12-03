#!/usr/bin/env python3
"""
test_bench.py: offline test bench for STAGE-2 predictors, on exactly the executions stage 1 routes.

  PAR=2 python3 test_bench.py           per-trace extraction (resumable) + report
  python3 test_bench.py --report        report only
  (needs gate_sim.py in the same folder; uses the existing probe logs)

Stage 1 (fixed): gate = 32-entry miss-counter table, ageing every 65,536 branches, active at counter >= 2;
                 filter = route an active branch's execution if TAGE is not at high confidence OR that
                 branch mispredicted in its last 8 executions.

Stage 2 candidates = lookup tables. A table's STATE is a set of signals packed into bits; for each state
the table holds one of three actions: DEFER (use TAGE-SC-L's prediction), predict TAKEN, predict NOT-TAKEN.
The table is learned offline as an offline contextual bandit (Q-learning with gamma = 0): for each state,
the action with the highest average reward (+1 correct / -1 wrong) in the training data, deferring unless
an action beats TAGE on at least MIN_N training samples.

Scoring (everything net: mispredictions fixed minus new ones caused):
  LOBO     trained on 9 benchmarks, tested on the 10th: one fixed table for every program (main result)
  profile  trained on the first half of a trace, tested on its second half (a per-program table)
  gain is reported as % of ALL mispredictions (after warm-up), so it adds straight onto the stage-1 picture.
Also: a boosted-tree model on the same signals as an upper bound for what these signals allow.
"""
import argparse, json, os, sys, glob, time
from multiprocessing import Pool
_PAR = int(os.environ.get('PAR', 2))
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, str(max(1, (os.cpu_count() or 2) // _PAR)))
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_sim import load, simulate, bit, OUTCOME, FINAL, TAGE, LONGEST, ALT, INTER, HIGH, MED, LOW, WARM

RES = 'results/classify'
OUT = os.path.join(RES, 'stage2')
PT = os.path.join(OUT, 'per_trace')
N_GATE, D_GATE = 32, 65536
MIN_N_LOBO, MIN_N_PROF = 32, 16
SAMPLE = 200_000

# state signals: (name, bits, family). Members of one family overlap; at most one per family is chosen.
GROUPS = [('final_pred', 1, 'final'), ('tage_raw', 1, 'tage_raw'), ('sc_flip', 1, 'sc_flip'), ('conf', 2, 'conf'),
          ('bank', 2, 'bank'), ('sc_margin', 2, 'sc_margin'), ('alt_used', 1, 'alt_used'), ('disagree', 1, 'disagree'),
          ('weak', 1, 'weak'), ('useful', 1, 'useful'),
          ('local2', 2, 'local'), ('local4', 4, 'local'), ('local8', 8, 'local'),
          ('global2', 2, 'global'), ('global4', 4, 'global'), ('global8', 8, 'global'),
          ('miss_hist4', 4, 'miss_hist'), ('own_miss8', 2, 'own_miss8'), ('glob_miss16', 2, 'glob_miss16'),
          ('own_bias16', 2, 'own_bias'), ('pc_hash', 10, 'pc')]
OFF, _o = {}, 0
for g, w, _ in GROUPS:
    OFF[g] = (_o, w); _o += w
assert _o <= 64
FAMILY = {g: f for g, _, f in GROUPS}
LOBO_CANDIDATES = [g for g, _, _ in GROUPS if g != 'pc_hash']   # a fixed circuit cannot know branch addresses
MODEL_FEATS = ['final_pred', 'tage_raw', 'sc_flip', 'conf', 'bank', 'margin', 'alt_used', 'disagree', 'weak', 'useful',
               'abs_ctr', 'local8', 'global8', 'miss_hist4', 'own_miss8n', 'glob_miss16n', 'own_bias16n']

def bucket4(x): return np.select([x == 0, x == 1, x <= 3], [0, 1, 2], 3)

def process(name):
    t0 = time.time()
    r = load(os.path.join(RES, f'{name}.normal.bin.gz'))
    n = len(r)
    out = bit(r, OUTCOME); fin = bit(r, FINAL); wrong = fin != out
    if not wrong.any():
        json.dump({'trace': name, 'empty': True}, open(os.path.join(PT, f'{name}.json'), 'w')); return name
    pc = r['pc']; M0 = int(WARM * n); idx = np.arange(n)
    # ---- stage 1: gate + filter ----
    midx = np.flatnonzero(wrong)
    _, iv, _, _, _ = simulate(midx.tolist(), pc[midx].tolist(), [1] * len(midx), n, N_GATE, D_GATE, M0)
    order = np.argsort(pc, kind='stable'); ps = pc[order]
    newg = np.r_[True, ps[1:] != ps[:-1]]; starts = np.flatnonzero(newg); ends = np.r_[starts[1:], n]
    span = {int(p): (a, b) for p, a, b in zip(ps[starts], starts, ends)}
    active = np.zeros(n, bool)
    for p, lst in iv.items():
        a, b = span[p]; pos = order[a:b]
        for s0, s1 in lst:
            active[pos[np.searchsorted(pos, s0):np.searchsorted(pos, s1)]] = True
    active[:M0] = False
    # ---- signals ----
    hb = r['hitbank'].astype(int)
    conf = np.select([bit(r, HIGH), bit(r, MED), bit(r, LOW)], [0, 1, 2], 3)
    bank = np.select([hb == 0, hb <= 8, hb <= 20], [0, 1, 2], 3)
    inter = bit(r, INTER); tage = bit(r, TAGE)
    sc_flip = fin != inter
    margin = np.minimum(np.abs(r['lsum'].astype(float)) / np.maximum(r['thres'].astype(float), 1), 4)
    mb = np.select([margin < 0.25, margin < 0.5, margin < 1], [0, 1, 2], 3)
    alt_used = (tage != bit(r, LONGEST)) & (hb > 0); disagree = bit(r, LONGEST) != bit(r, ALT)
    pctr = r['prov_ctr'].astype(int)
    weak = (hb > 0) & (np.abs(2 * pctr + 1) == 1); useful = r['prov_u'] > 0; abs_ctr = np.abs(2 * pctr + 1) * (hb > 0)
    gid = np.cumsum(newg) - 1; start = starts[gid]; i_s = np.arange(n); posg = i_s - start
    o_s = out[order].astype(np.int64); w_s = wrong[order].astype(np.int64)
    inv = np.empty(n, np.int64); inv[order] = i_s
    def own_hist(a, k):
        h = np.zeros(n, np.int64)
        for j in range(1, k + 1):
            ok = posg >= j; v = np.zeros(n, np.int64); v[ok] = a[i_s[ok] - j]; h |= v << (j - 1)
        return h[inv]
    local8 = own_hist(o_s, 8); miss_hist8 = own_hist(w_s, 8); bias16h = own_hist(o_s, 16)
    own_miss8n = np.array([bin(x).count('1') for x in range(256)])[miss_hist8]
    own_bias16n = np.zeros(n, np.int64)
    for j in range(16): own_bias16n += (bias16h >> j) & 1
    g8 = np.zeros(n, np.int64)
    for k in range(1, 9): g8[k:] |= out[:-k].astype(np.int64) << (k - 1)
    cw = np.r_[0, np.cumsum(wrong)]; glob_miss16n = cw[idx] - cw[np.maximum(0, idx - 16)]
    route = active & ((conf != 0) | (own_miss8n > 0))
    pchash = ((pc >> 2) ^ (pc >> 12)) & 0x3ff
    vals = {'final_pred': fin, 'tage_raw': tage, 'sc_flip': sc_flip, 'conf': conf, 'bank': bank, 'sc_margin': mb,
            'alt_used': alt_used, 'disagree': disagree, 'weak': weak, 'useful': useful,
            'local2': local8 & 3, 'local4': local8 & 15, 'local8': local8,
            'global2': g8 & 3, 'global4': g8 & 15, 'global8': g8,
            'miss_hist4': miss_hist8 & 15, 'own_miss8': bucket4(own_miss8n), 'glob_miss16': bucket4(glob_miss16n),
            'own_bias16': np.select([own_bias16n <= 2, own_bias16n <= 7, own_bias16n <= 13], [0, 1, 2], 3),
            'pc_hash': pchash}
    R = np.flatnonzero(route)
    code = np.zeros(len(R), np.uint64)
    for g, (o, w) in OFF.items():
        code |= (vals[g][R].astype(np.uint64) & np.uint64((1 << w) - 1)) << np.uint64(o)
    tk = out[R]; tc = ~wrong[R]
    h2 = R >= (M0 + n) // 2      # second half of the measured region
    tables = {}
    for hn, m in (('h1', ~h2), ('h2', h2)):
        u, ivx = np.unique(code[m], return_inverse=True)
        tables[f'{hn}_code'] = u
        tables[f'{hn}_n'] = np.bincount(ivx, minlength=len(u)).astype(np.int64)
        tables[f'{hn}_tk'] = np.bincount(ivx, weights=tk[m], minlength=len(u)).astype(np.int64)
        tables[f'{hn}_tc'] = np.bincount(ivx, weights=tc[m], minlength=len(u)).astype(np.int64)
        tables[f'{hn}_ctw'] = np.bincount(ivx, weights=(tk & ~tc)[m], minlength=len(u)).astype(np.int64)
    os.makedirs(PT, exist_ok=True)
    np.savez_compressed(os.path.join(PT, f'{name}.npz'), **tables)
    feat = {'final_pred': fin, 'tage_raw': tage, 'sc_flip': sc_flip, 'conf': conf, 'bank': bank, 'margin': margin,
            'alt_used': alt_used, 'disagree': disagree, 'weak': weak, 'useful': useful, 'abs_ctr': abs_ctr,
            'local8': local8, 'global8': g8, 'miss_hist4': miss_hist8 & 15, 'own_miss8n': own_miss8n,
            'glob_miss16n': glob_miss16n, 'own_bias16n': own_bias16n}
    rng = np.random.default_rng(0)
    S = R if len(R) <= SAMPLE else np.sort(rng.choice(R, SAMPLE, replace=False))
    np.savez_compressed(os.path.join(PT, f'{name}.sample.npz'), X=np.column_stack([feat[f][S].astype(np.float32) for f in MODEL_FEATS]),
                        y=out[S], tc=~wrong[S], w=np.full(len(S), len(R) / max(len(S), 1)))
    meas = idx >= M0
    json.dump({'trace': name, 'exec': int(meas.sum()), 'misses': int((wrong & meas).sum()),
               'misses_h2': int((wrong & (idx >= (M0 + n) // 2)).sum()),
               'routed': int(len(R)), 'routed_misses': int((~tc).sum())}, open(os.path.join(PT, f'{name}.json'), 'w'))
    print(f"done {name}: routed {100 * len(R) / max(meas.sum(), 1):.1f}% of executions, "
          f"{100 * (~tc).sum() / max((wrong & meas).sum(), 1):.1f}% of mispredictions, {time.time() - t0:.0f}s", flush=True)
    return name

def safe(name):
    try: return process(name)
    except Exception as e:
        print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True); return None

# ------------------------------------------------------------------------------------------------ evaluation
def mask_of(gs):
    m = 0
    for g in gs:
        o, w = OFF[g]; m |= ((1 << w) - 1) << o
    return np.uint64(m)

def decide(n, tk, tc, min_n):
    """action per state: 0 defer, 1 taken, 2 not-taken (highest training accuracy, if it beats TAGE)."""
    gT, gN = tk - tc, (n - tk) - tc
    act = np.where((gT >= gN) & (gT > 0), 1, np.where(gN > 0, 2, 0))
    act[n < min_n] = 0
    return act

def score(act, n, tk, tc, ctw):
    """fixed / broken mispredictions on test counts for the chosen actions."""
    tw = n - tc; tw_nt = tw - ctw
    fixed = np.where(act == 1, ctw, np.where(act == 2, tw_nt, 0))
    broken = np.where(act == 1, (n - tk) - tw_nt, np.where(act == 2, tk - ctw, 0))
    return fixed.sum(), broken.sum()

def agg(keys, cols):
    u, iv = np.unique(keys, return_inverse=True)
    return u, [np.bincount(iv, weights=c, minlength=len(u)) for c in cols]

def evaluate(T, gs):
    """T: list of dicts (bench id, h1/h2 arrays). Returns LOBO and profile (fixed, broken)."""
    m = mask_of(gs)
    keys, bids, cols = [], [], [[], [], [], []]
    for t in T:
        for h in ('h1', 'h2'):
            keys.append(t[f'{h}_code'] & m); bids.append(np.full(len(t[f'{h}_code']), t['bid']))
            for i, c in enumerate(('n', 'tk', 'tc', 'ctw')): cols[i].append(t[f'{h}_{c}'])
    k = np.concatenate(keys); b = np.concatenate(bids); C = [np.concatenate(c).astype(float) for c in cols]
    B = int(b.max()) + 1
    big = k.astype(np.uint64) * np.uint64(0)  # placeholder to keep dtype
    uk, ik = np.unique(k, return_inverse=True)
    K = len(uk)
    tab = np.zeros((4, B, K))
    for i in range(4): np.add.at(tab[i], (b, ik), C[i])
    tot = tab.sum(1)
    lf = lb = 0.0
    per_bench = {}
    for bi in range(B):
        tr = tot - tab[:, bi]
        act = decide(tr[0], tr[1], tr[2], MIN_N_LOBO)
        f_, b_ = score(act, tab[0, bi], tab[1, bi], tab[2, bi], tab[3, bi])
        lf += f_; lb += b_; per_bench[bi] = (f_, b_)
    pf = pb = 0.0
    for t in T:
        k1, k2 = t['h1_code'] & m, t['h2_code'] & m
        u, c1 = agg(k1, [t['h1_n'], t['h1_tk'], t['h1_tc'], t['h1_ctw']])
        act1 = decide(c1[0], c1[1], c1[2], MIN_N_PROF)
        u2, c2 = agg(k2, [t['h2_n'], t['h2_tk'], t['h2_tc'], t['h2_ctw']])
        pos = np.searchsorted(u, u2); ok = (pos < len(u)) & (u[np.minimum(pos, len(u) - 1)] == u2)
        act2 = np.where(ok, act1[np.minimum(pos, len(u) - 1)], 0)
        f_, b_ = score(act2, *c2); pf += f_; pb += b_
    return lf, lb, pf, pb, per_bench

def report():
    import warnings; warnings.filterwarnings('ignore')
    J = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(PT, '*.json')))]
    J = [j for j in J if not j.get('empty')]
    if not J: sys.exit('no results')
    benches = sorted({j['trace'].split('-')[0] for j in J}); bid = {b: i for i, b in enumerate(benches)}
    T = []
    for j in J:
        z = dict(np.load(os.path.join(PT, f"{j['trace']}.npz"))); z['bid'] = bid[j['trace'].split('-')[0]]; T.append(z)
    M = sum(j['misses'] for j in J); E = sum(j['exec'] for j in J)
    RM = sum(j['routed_misses'] for j in J); RE = sum(j['routed'] for j in J)
    Mh2 = sum(int(t['h2_n'].sum() - t['h2_tc'].sum()) for t in T)  # routed mispredictions in 2nd halves (profile base)
    Mall_h2 = sum(j.get('misses_h2', j['misses'] / 2) for j in J)  # all mispredictions in second halves
    lines = []
    def P(x=''): lines.append(x); print(x)
    P('=' * 100); P('STAGE-2 TEST BENCH (on the executions stage 1 routes)'); P('=' * 100)
    P(f"{len(J)} traces, {len(benches)} benchmarks. Routed: {100 * RE / E:.1f}% of executions, carrying {100 * RM / M:.1f}% of all mispredictions;")
    P(f"TAGE-SC-L accuracy on routed executions: {100 * (1 - RM / RE):.1f}%")
    P("gain = (mispredictions fixed - new ones caused), as % of ALL mispredictions. LOBO = one table for unseen programs.")

    # upper bound: boosted trees
    from sklearn.ensemble import HistGradientBoostingClassifier
    Xs, ys, tcs, ws, bs = [], [], [], [], []
    for j in J:
        z = np.load(os.path.join(PT, f"{j['trace']}.sample.npz"))
        Xs.append(z['X']); ys.append(z['y']); tcs.append(z['tc']); ws.append(z['w']); bs += [bid[j['trace'].split('-')[0]]] * len(z['y'])
    X = np.vstack(Xs); y = np.concatenate(ys); tcv = np.concatenate(tcs); w = np.concatenate(ws); bb = np.array(bs)
    pred = np.zeros(len(y), bool)
    for bi in range(len(benches)):
        tr, te = bb != bi, bb == bi
        if te.sum() == 0: continue
        mdl = HistGradientBoostingClassifier(max_iter=300, max_leaf_nodes=63, learning_rate=0.05, random_state=0)
        mdl.fit(X[tr], y[tr]); pred[te] = mdl.predict(X[te]).astype(bool)
    ok = pred == y
    fixed = (w * (ok & ~tcv)).sum(); broken = (w * (~ok & tcv)).sum()
    P(f"\nupper bound, boosted trees on {len(MODEL_FEATS)} signals (LOBO): fixed {100 * fixed / M:.2f}%  broken {100 * broken / M:.2f}%"
      f"  NET {100 * (fixed - broken) / M:+.2f}% of all mispredictions")

    P(f"\n{'table state':<52}{'bits':>5}{'LOBO net':>10}{'fixed':>8}{'broken':>8}{'profile':>9}")
    def row(lbl, gs):
        lf, lb, pf, pb, pbn = evaluate(T, gs)
        bits = sum(OFF[g][1] for g in gs)
        P(f"{lbl:<52}{bits:>5}{100 * (lf - lb) / M:>+9.2f}%{100 * lf / M:>7.2f}%{100 * lb / M:>7.2f}%{100 * (pf - pb) / Mall_h2:>+8.2f}%")
        return lf - lb, pbn
    presets = [('TAGE prediction + confidence', ['final_pred', 'conf']),
               ('+ own last 4 outcomes', ['final_pred', 'conf', 'local4']),
               ('+ own last 8 outcomes', ['final_pred', 'conf', 'local8']),
               ('+ own miss history (4)', ['final_pred', 'conf', 'miss_hist4']),
               ('pred + conf + SC flip + margin + local4', ['final_pred', 'conf', 'sc_flip', 'sc_margin', 'local4']),
               ('pred + global 8', ['final_pred', 'global8']),
               ('pred + local 8 + global 4', ['final_pred', 'local8', 'global4'])]
    for lbl, gs in presets: row(lbl, gs)

    P("\ngreedy search (LOBO, no branch addresses):")
    chosen, best, fams = [], 0.0, set()
    cand = list(LOBO_CANDIDATES)
    best_pbn = None
    while cand:
        sc = []
        for g in cand:
            lf, lb, _, _, pbn = evaluate(T, chosen + [g]); sc.append((lf - lb, g, pbn))
        v, g, pbn = max(sc, key=lambda x: x[0])
        if v <= best + 1e-9 * M or sum(OFF[x][1] for x in chosen + [g]) > 24: break
        best = v; chosen.append(g); best_pbn = pbn
        fams.add(FAMILY[g]); cand = [c for c in cand if FAMILY[c] not in fams]
        row('  + ' + g, list(chosen))
    if chosen:
        bits = sum(OFF[x][1] for x in chosen)
        size = 2 ** bits * 2 / 8
        P(f"best fixed table: {', '.join(chosen)}  ->  2^{bits} states x 2-bit action = " + (f"{size / 1024:.1f} KB" if size >= 1024 else f"{size:.0f} bytes"))
        P("per benchmark (held out), best fixed table:")
        for b_, i in bid.items():
            f_, br = best_pbn[i]
            mb = sum(j['misses'] for j in J if j['trace'].split('-')[0] == b_)
            P(f"   {b_:<16} fixed {100 * f_ / max(mb, 1):6.2f}%  broken {100 * br / max(mb, 1):6.2f}%  net {100 * (f_ - br) / max(mb, 1):+6.2f}%")

    P("\nper-program tables (profile mode, branch-address hash allowed):")
    pchosen, pbest = ['pc_hash'], -1e18
    _, _, pf, pb, _ = evaluate(T, pchosen); pbest = pf - pb
    P(f"  pc_hash only{'':<38}{10:>5}{'':>26}{100 * pbest / Mall_h2:>+8.2f}%")
    cand = [c for c in LOBO_CANDIDATES]; fams = {'pc'}
    while cand:
        sc = []
        for g in cand:
            _, _, pf, pb, _ = evaluate(T, pchosen + [g]); sc.append((pf - pb, g))
        v, g = max(sc)
        if v <= pbest or sum(OFF[x][1] for x in pchosen + [g]) > 30: break
        pbest = v; pchosen.append(g); fams.add(FAMILY[g]); cand = [c for c in cand if FAMILY[c] not in fams]
        P(f"  + {g:<48}{sum(OFF[x][1] for x in pchosen):>5}{'':>26}{100 * v / Mall_h2:>+8.2f}%")
    P("\nprofile % is of the second-half mispredictions; LOBO % of all mispredictions.")
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, 'test_bench.txt'), 'w').write('\n'.join(lines) + '\n')
    print(f"\nwritten: {OUT}/test_bench.txt")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--report', action='store_true'); ap.add_argument('traces', nargs='*')
    a = ap.parse_args()
    os.makedirs(PT, exist_ok=True)
    if not a.report:
        names = a.traces or sorted(os.path.basename(p)[:-len('.normal.bin.gz')] for p in glob.glob(os.path.join(RES, '*.normal.bin.gz')))
        todo = [x for x in names if not os.path.exists(os.path.join(PT, f'{x}.json'))]
        print(f"{len(names)} traces, {len(todo)} to process")
        if todo:
            with Pool(_PAR) as pool:
                list(pool.imap_unordered(safe, todo))
    report()

if __name__ == '__main__':
    main()
