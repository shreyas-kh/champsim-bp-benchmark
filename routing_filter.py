#!/usr/bin/env python3
"""
routing_filter.py: inside branches the gate has made ACTIVE, can we route only the risky executions
to stage 2 (fewer executions, most of the mispredictions kept)?

  PAR=2 python3 routing_filter.py          (needs gate_sim.py in the same folder; uses the same logs)
  python3 routing_filter.py --report

Gate: counter version, N=32 entries, ageing every 65,536 branches (the chosen stage-1 design).
Filters are checked per execution, using only what is known before the outcome:
  hand-made rules (TAGE not confident, SC overrode, alternate used, branch missed recently, ...)
  and a learned filter (boosted trees on all those signals, trained leave-one-benchmark-out),
  swept over thresholds to give the best routed-vs-kept curve these signals allow.

  routed   = share of ALL branch executions sent to stage 2
  coverage = share of ALL mispredictions among them (what stage 2 can act on)
  precision= TAGE-SC-L miss rate on the routed executions
Verdict: worth keeping if a filter halves the routed executions while keeping >= 90% of the gate's coverage.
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
OUT = os.path.join(RES, 'gate', 'routing')
N_GATE, D_GATE = int(os.environ.get('GATE_N', 32)), int(os.environ.get('GATE_D', 65536))
SAMPLE = 200_000
FEATS = ['conf', 'bank', 'sc_flip', 'margin', 'alt_used', 'disagree', 'weak', 'useful', 'abs_ctr', 'missed_last',
         'own_miss4', 'own_miss8', 'glob_miss4', 'glob_miss16', 'last2', 'final_pred']

def process(name):
    t0 = time.time()
    r = load(os.path.join(RES, f'{name}.normal.bin.gz'))
    n = len(r)
    out = bit(r, OUTCOME); fin = bit(r, FINAL); wrong = fin != out
    if not wrong.any():
        json.dump({'trace': name, 'empty': True}, open(os.path.join(OUT, f'{name}.json'), 'w')); return name
    pc = r['pc']; M0 = int(WARM * n)
    midx = np.flatnonzero(wrong)
    _, iv, _, _, _ = simulate(midx.tolist(), pc[midx].tolist(), [1] * len(midx), n, N_GATE, D_GATE, M0)
    order = np.argsort(pc, kind='stable'); ps = pc[order]
    newg = np.r_[True, ps[1:] != ps[:-1]]; starts = np.flatnonzero(newg); ends = np.r_[starts[1:], n]
    span = {int(p): (a, b) for p, a, b in zip(ps[starts], starts, ends)}
    active = np.zeros(n, bool)
    for p, lst in iv.items():
        a, b = span[p]; pos = order[a:b]
        for s0, s1 in lst:
            i0, i1 = np.searchsorted(pos, s0), np.searchsorted(pos, s1)
            active[pos[i0:i1]] = True
    active[:M0] = False
    # ---- per-execution signals (known before the outcome) ----
    hb = r['hitbank'].astype(int)
    conf = np.select([bit(r, HIGH), bit(r, MED), bit(r, LOW)], [0, 1, 2], 3)
    bank = np.select([hb == 0, hb <= 8, hb <= 20], [0, 1, 2], 3)
    sc_flip = fin != bit(r, INTER)
    margin = np.minimum(np.abs(r['lsum'].astype(float)) / np.maximum(r['thres'].astype(float), 1), 4)
    alt_used = (bit(r, TAGE) != bit(r, LONGEST)) & (hb > 0)
    disagree = bit(r, LONGEST) != bit(r, ALT)
    pctr = r['prov_ctr'].astype(int)
    weak = (hb > 0) & (np.abs(2 * pctr + 1) == 1); useful = r['prov_u'] > 0; abs_ctr = np.abs(2 * pctr + 1) * (hb > 0)
    gid = np.cumsum(newg) - 1; start = starts[gid]; i_s = np.arange(n); posg = i_s - start
    w_s = wrong[order].astype(np.int64); o_s = out[order].astype(np.int64)
    csx = np.r_[0, np.cumsum(w_s)]
    def own_window(k): return csx[i_s] - csx[np.maximum(start, i_s - k)]
    inv = np.empty(n, np.int64); inv[order] = i_s
    ml = np.zeros(n, np.int64); ml[posg >= 1] = w_s[i_s[posg >= 1] - 1]
    l1 = np.zeros(n, np.int64); l1[posg >= 1] = o_s[i_s[posg >= 1] - 1]
    l2 = np.zeros(n, np.int64); l2[posg >= 2] = o_s[i_s[posg >= 2] - 2]
    missed_last = ml[inv].astype(bool); own_miss4 = own_window(4)[inv]; own_miss8 = own_window(8)[inv]
    last2 = ((l1 << 1) | l2)[inv]
    cw = np.r_[0, np.cumsum(wrong)]; idx = np.arange(n)
    glob_miss4 = cw[idx] - cw[np.maximum(0, idx - 4)]; glob_miss16 = cw[idx] - cw[np.maximum(0, idx - 16)]
    F = dict(conf=conf, bank=bank, sc_flip=sc_flip, margin=margin, alt_used=alt_used, disagree=disagree, weak=weak,
             useful=useful, abs_ctr=abs_ctr, missed_last=missed_last, own_miss4=own_miss4, own_miss8=own_miss8,
             glob_miss4=glob_miss4, glob_miss16=glob_miss16, last2=last2, final_pred=fin)
    unsure = conf != 0
    unsettled = unsure | sc_flip | alt_used
    rules = {
        'all active executions (gate only)': np.ones(n, bool),
        'TAGE not high confidence': unsure,
        'SC overrode': sc_flip,
        'alternate prediction used': alt_used,
        'SC margin below threshold': margin < 1,
        'provider weak': weak,
        'branch missed last time': missed_last,
        'branch missed in last 4': own_miss4 > 0,
        'branch missed in last 8': own_miss8 > 0,
        'any miss in last 16 branches': glob_miss16 > 0,
        'unsettled (not conf | SC | alt)': unsettled,
        'unsettled or missed in last 4': unsettled | (own_miss4 > 0),
        'unsettled or missed in last 8': unsettled | (own_miss8 > 0),
        'not conf or missed in last 8': unsure | (own_miss8 > 0),
        'SC margin < 1 or missed in last 8': (margin < 1) | (own_miss8 > 0),
    }
    meas = idx >= M0
    res = {'trace': name, 'exec': int(meas.sum()), 'misses': int((wrong & meas).sum()), 'rules': {}}
    for k, m in rules.items():
        sel = active & m
        res['rules'][k] = [int(sel.sum()), int((sel & wrong).sum())]
    # sample of active executions for the learned filter
    act = np.flatnonzero(active)
    rng = np.random.default_rng(0)
    smp = act if len(act) <= SAMPLE else np.sort(rng.choice(act, SAMPLE, replace=False))
    X = np.column_stack([F[f][smp].astype(np.float32) for f in FEATS])
    np.savez_compressed(os.path.join(OUT, f'{name}.npz'), X=X, y=wrong[smp], weight=np.full(len(smp), len(act) / max(len(smp), 1)))
    json.dump(res, open(os.path.join(OUT, f'{name}.json'), 'w'), indent=1)
    print(f"done {name}: active {100 * len(act) / max(meas.sum(), 1):.1f}% of executions, {time.time() - t0:.0f}s", flush=True)
    return name

def safe(name):
    try: return process(name)
    except Exception as e:
        print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True); return None

def report():
    import warnings; warnings.filterwarnings('ignore')
    S = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT, '*.json')))]
    S = [s for s in S if not s.get('empty')]
    if not S: sys.exit('no results')
    E = sum(s['exec'] for s in S); M = sum(s['misses'] for s in S)
    lines = []
    def P(x=''): lines.append(x); print(x)
    P('=' * 100); P(f'ROUTING FILTER inside active gated branches  (gate: counter, N={N_GATE}, ageing {D_GATE:,})'); P('=' * 100)
    P(f"{len(S)} traces, pooled over all executions and mispredictions after warm-up")
    P(f"{'filter':<40}{'routed':>9}{'coverage':>10}{'kept':>8}{'precision':>11}")
    base_r, base_c = [sum(s['rules']['all active executions (gate only)'][i] for s in S) for i in (0, 1)]
    rows = []
    for k in S[0]['rules']:
        rt = sum(s['rules'][k][0] for s in S); cv = sum(s['rules'][k][1] for s in S)
        rows.append((k, rt / E, cv / M, cv / max(base_c, 1), cv / max(rt, 1)))
        P(f"{k:<40}{100 * rt / E:>8.1f}%{100 * cv / M:>9.1f}%{100 * cv / max(base_c, 1):>7.0f}%{100 * cv / max(rt, 1):>10.1f}%")
    P("routed = of all executions; coverage = of all mispredictions; kept = of the gate's own coverage; precision = TAGE miss rate on routed")

    # learned filter, leave-one-benchmark-out
    from sklearn.ensemble import HistGradientBoostingClassifier
    Xs, ys, ws, bs = [], [], [], []
    for s in S:
        z = np.load(os.path.join(OUT, f"{s['trace']}.npz"))
        Xs.append(z['X']); ys.append(z['y']); ws.append(z['weight']); bs += [s['trace'].split('-')[0]] * len(z['y'])
    X = np.vstack(Xs); y = np.concatenate(ys); w = np.concatenate(ws); b = np.array(bs)
    score = np.zeros(len(y))
    for bench in np.unique(b):
        tr, te = b != bench, b == bench
        m = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=31, learning_rate=0.05, random_state=0)
        m.fit(X[tr], y[tr]); score[te] = m.predict_proba(X[te])[:, 1]
    from sklearn.metrics import roc_auc_score
    P(f"\nlearned filter (boosted trees on {len(FEATS)} signals, leave-one-benchmark-out): AUC {roc_auc_score(y, score):.3f}")
    P(f"{'keep top share of active executions':<40}{'routed':>9}{'coverage':>10}{'kept':>8}{'precision':>11}")
    o = np.argsort(-score); cw = np.cumsum(w[o]); cm = np.cumsum((w * y)[o])
    curve = []
    for frac in [1.0, 0.75, 0.5, 0.35, 0.25, 0.15, 0.10, 0.05]:
        j = np.searchsorted(cw, frac * cw[-1]); j = min(j, len(cw) - 1)
        rt, cv = cw[j], cm[j]
        curve.append((frac, rt / E, cv / M, cv / cm[-1]))
        P(f"{'top ' + str(int(frac * 100)) + '%':<40}{100 * rt / E:>8.1f}%{100 * cv / M:>9.1f}%{100 * cv / cm[-1]:>7.0f}%{100 * cv / max(rt, 1):>10.1f}%")
    half = [c for c in curve if c[0] == 0.5][0]
    P()
    if half[3] >= 0.90:
        P(f"VERDICT: KEEP a filter. Routing half the active executions keeps {100 * half[3]:.0f}% of the gate's mispredictions.")
    else:
        P(f"VERDICT: SKIP. Even the best learned filter keeps only {100 * half[3]:.0f}% of the gate's mispredictions when routing half;")
        P("         the gate alone (route every execution of an active branch) stays the design, and stage 2 takes TAGE's prediction as input.")
    open(os.path.join(OUT, '..', 'routing_filter.txt'), 'w').write('\n'.join(lines) + '\n')
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot([100 * c[1] for c in curve], [100 * c[2] for c in curve], 'o-', color='#2f6fb0', label='learned filter (sweep)')
        for k, rt, cv, kp, pr in rows:
            ax.plot(100 * rt, 100 * cv, 'x', color='#b4501e')
        ax.plot(100 * rows[0][1], 100 * rows[0][2], 'ks', label='gate only')
        ax.set_xlabel('% of all executions routed to stage 2'); ax.set_ylabel('% of all mispredictions covered')
        ax.set_title('Routing filter: workload vs coverage (x = hand-made rules)'); ax.grid(alpha=.3); ax.legend(frameon=False)
        plt.tight_layout(); plt.savefig(os.path.join(OUT, '..', 'routing_filter.png'), dpi=150); plt.close()
    except Exception as e:
        print('figure skipped:', e)
    print(f"\nwritten: {os.path.normpath(os.path.join(OUT, '..'))}/routing_filter.txt and routing_filter.png")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--report', action='store_true'); ap.add_argument('traces', nargs='*')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if not a.report:
        names = a.traces or sorted(os.path.basename(p)[:-len('.normal.bin.gz')] for p in glob.glob(os.path.join(RES, '*.normal.bin.gz')))
        todo = [x for x in names if not os.path.exists(os.path.join(OUT, f'{x}.json'))]
        print(f"{len(names)} traces, {len(todo)} to process")
        if todo:
            with Pool(_PAR) as pool:
                list(pool.imap_unordered(safe, todo))
    report()

if __name__ == '__main__':
    main()
