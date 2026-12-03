#!/usr/bin/env python3
"""
gate_sim.py: simulate the stage-1 gate as hardware would run it, over time, on every trace.

  PAR=2 python3 gate_sim.py             per-trace simulation (resumable) + report
  python3 gate_sim.py --report          report only

The gate (program-independent, no branch addresses learned offline):
  * a table of N entries: {branch tag, 8-bit saturating miss counter}
  * a candidate filter of 4N entries that counts misses of branches not yet in the table
  * on every TAGE-SC-L misprediction of branch b:
        b in table      -> its counter += w
        table not full  -> insert b
        otherwise       -> b's candidate counter += w; if it now exceeds the smallest table counter,
                           b replaces that entry (the victim drops back into the candidate filter)
  * every D conditional branches all counters are halved (ageing, so the set follows phases)
  * a table entry is ACTIVE (its executions go to our stage-2 predictor) while its counter >= T
  * w = 1 per miss ("counter"), or w = 2 when the miss comes with the TAGE-unsettled signature
    found by branch_gate.py: TAGE not at high confidence, SC overrode, or TAGE used its alternate ("signature")

Measured (after the first 5% of each trace, so the gate has warmed up):
  coverage       share of all mispredictions that hit an ACTIVE branch at that moment (what stage 2 can act on)
  routed         share of all branch executions sent to stage 2 (its workload)
  TAGE miss rate on routed executions (how bad TAGE is where stage 2 takes over)
  churn          table replacements per million branches; re-admissions of evicted branches
  admission      misses a hard branch suffers before it first becomes active
  oracles        best fixed N branches in hindsight, and best N per tenth of the run (upper bounds)

Outputs: results/classify/gate/sim/<trace>.json, results/classify/gate/gate_sim.txt, gate_sim.csv, gate_sim.png
"""
import argparse, gzip, json, os, sys, glob, time
from multiprocessing import Pool
import numpy as np

RES = 'results/classify'
OUT = os.path.join(RES, 'gate')
SIM = os.path.join(OUT, 'sim')
FULL = np.dtype([('seq', '<u4'), ('instr', '<u4'), ('pc', '<u8'), ('stolen_by', '<u8'), ('victim_pc', '<u8'),
                 ('lsum', '<i2'), ('thres', '<i2'), ('prov_ctr', 'i1'), ('alt_ctr', 'i1'), ('prov_u', 'u1'),
                 ('hitbank', 'u1'), ('altbank', 'u1'), ('n_alloc', 'u1'), ('flags', '<u2')])
OUTCOME, FINAL, TAGE, LONGEST, ALT, INTER, LOOP_USED, LOOP_PRED, HIGH, MED, LOW = range(11)
NS = [8, 16, 32, 64]
DS = [65536, 262144, 1048576]
VARIANTS = ['counter', 'signature']
T_ACTIVE, CMAX, WARM = 2, 255, 0.05

def bit(a, b): return ((a['flags'] >> b) & 1).astype(bool)

def load(path):
    with gzip.open(path, 'rb') as f:
        raw = f.read()
    if raw[:8] != b'TPV2FULL' or (len(raw) - 8) % FULL.itemsize:
        raise ValueError(f'{path}: not a complete full probe log')
    return np.frombuffer(raw[8:], dtype=FULL)

def simulate(mseq, mpc, mw, total, N, D, M0):
    """Event-driven over mispredictions only (counters change only on misses and at ageing epochs)."""
    table, cand = {}, {}
    active = {}            # pc -> activation start seq
    intervals = {}         # pc -> list of (start, end)
    first_active = {}
    covered = repl = readmit = 0
    evicted = set()
    epoch = 0
    def close(pc, s):
        intervals.setdefault(pc, []).append((active.pop(pc), s))
    for s, pc, w in zip(mseq, mpc, mw):
        e = s // D
        if e > epoch:
            if not table and not cand:
                epoch = e
            while epoch < e:
                epoch += 1
                bound = epoch * D
                for p in list(table):
                    table[p] >>= 1
                    if p in active and table[p] < T_ACTIVE: close(p, bound)
                for p in list(cand):
                    cand[p] >>= 1
                    if cand[p] == 0: del cand[p]
                if all(v == 0 for v in table.values()) and not cand:
                    epoch = e
        if pc in active and s >= M0:
            covered += 1
        if pc in table:
            table[pc] = min(table[pc] + w, CMAX)
        elif len(table) < N:
            table[pc] = w
            if pc in evicted: readmit += 1
        else:
            c = min(cand.get(pc, 0) + w, CMAX)
            victim = min(table, key=table.get)
            if c > table[victim]:
                vc = table.pop(victim)
                if victim in active: close(victim, s)
                cand.pop(pc, None)
                if vc > 0: cand[victim] = vc
                evicted.add(victim)
                table[pc] = c
                repl += 1
                if pc in evicted: readmit += 1
            else:
                cand[pc] = c
            if len(cand) > 4 * N:
                del cand[min(cand, key=cand.get)]
        if pc in table and table[pc] >= T_ACTIVE and pc not in active:
            active[pc] = s
            first_active.setdefault(pc, s)
    for pc in list(active): close(pc, total)
    return covered, intervals, first_active, repl, readmit

def process(name):
    t0 = time.time()
    r = load(os.path.join(RES, f'{name}.normal.bin.gz'))
    n = len(r)
    out = bit(r, OUTCOME); wrong = bit(r, FINAL) != out
    if not wrong.any():
        json.dump({'trace': name, 'empty': True}, open(os.path.join(SIM, f'{name}.json'), 'w')); return name
    pc = r['pc']
    hb = r['hitbank']
    unsettled = (~bit(r, HIGH)) | (bit(r, FINAL) != bit(r, INTER)) | ((bit(r, TAGE) != bit(r, LONGEST)) & (hb > 0))
    M0 = int(WARM * n)
    midx = np.flatnonzero(wrong)
    mpc = pc[midx]
    meas = midx >= M0
    total_m = int(meas.sum())
    measured_exec = n - M0
    # per-branch execution positions (for routed workload)
    order = np.argsort(pc, kind='stable'); ps = pc[order]
    newg = np.r_[True, ps[1:] != ps[:-1]]; starts = np.flatnonzero(newg); ends = np.r_[starts[1:], n]
    span = {int(p): (a, b) for p, a, b in zip(ps[starts], starts, ends)}
    # hindsight sets over the measured region
    up, inv = np.unique(mpc[meas], return_inverse=True)
    cnt = np.bincount(inv)
    rank = np.argsort(-cnt)
    cum = np.cumsum(cnt[rank]) / max(total_m, 1)
    hard = set(up[rank[:np.searchsorted(cum, 0.90) + 1]].tolist())
    hard_misses = {int(p): int(c) for p, c in zip(up, cnt) if int(p) in hard}
    res = {'trace': name, 'branches': n, 'mispredictions': total_m, 'configs': {}, 'oracle_static': {}, 'oracle_tenth': {}}
    for N in NS:
        res['oracle_static'][N] = float(cnt[rank[:N]].sum() / max(total_m, 1))
        o = 0
        for c in range(10):
            lo, hi = M0 + c * (n - M0) // 10, M0 + (c + 1) * (n - M0) // 10
            sel = (midx >= lo) & (midx < hi)
            if sel.any():
                _, cc = np.unique(mpc[sel], return_counts=True)
                o += np.sort(cc)[::-1][:N].sum()
        res['oracle_tenth'][N] = float(o / max(total_m, 1))
    # miss positions per pc, for admission latency
    mpos_by_pc = {}
    mo = np.argsort(mpc, kind='stable'); mps = mpc[mo]
    mg = np.r_[True, mps[1:] != mps[:-1]]; ms = np.flatnonzero(mg); me = np.r_[ms[1:], len(mps)]
    for p, a, b in zip(mps[ms], ms, me):
        if int(p) in hard: mpos_by_pc[int(p)] = midx[mo[a:b]]
    for var in VARIANTS:
        mw = np.where(unsettled[midx], 2, 1) if var == 'signature' else np.ones(len(midx), np.int64)
        for N in NS:
            for D in DS:
                cov, iv, first, repl, readm = simulate(midx.tolist(), mpc.tolist(), mw.tolist(), n, N, D, M0)
                routed = routed_miss = 0
                for p, lst in iv.items():
                    a, b = span[p]
                    pos = order[a:b]  # sorted sequence positions of this branch
                    for s0, s1 in lst:
                        s0 = max(s0, M0)
                        if s1 <= s0: continue
                        routed += int(np.searchsorted(pos, s1) - np.searchsorted(pos, s0))
                lat = []
                for p, mp in mpos_by_pc.items():
                    fa = first.get(p)
                    lat.append(int(np.searchsorted(mp, fa)) if fa is not None else len(mp))
                res['configs'][f'{var}|{N}|{D}'] = {
                    'coverage': cov / max(total_m, 1), 'routed': routed / max(measured_exec, 1),
                    'routed_tage_miss_rate': cov / max(routed, 1),
                    'churn_per_M': 1e6 * repl / n, 'readmits_per_M': 1e6 * readm / n,
                    'hard_never_active': int(sum(1 for p in hard if p not in first)), 'hard_count': len(hard),
                    'median_admission_misses': float(np.median(lat)) if lat else None}
    os.makedirs(SIM, exist_ok=True)
    json.dump(res, open(os.path.join(SIM, f'{name}.json'), 'w'), indent=1)
    print(f"done {name}: {total_m:,} mispredictions, {time.time() - t0:.0f}s", flush=True)
    return name

def safe(name):
    try: return process(name)
    except Exception as e:
        print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True); return None

def report():
    S = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(SIM, '*.json')))]
    S = [s for s in S if not s.get('empty')]
    if not S: sys.exit('no results')
    W = np.array([s['mispredictions'] for s in S], float); W /= W.sum()
    lines = []
    def P(x=''): lines.append(x); print(x)
    def wavg(key, cfg=None, field=None):
        if cfg is None: return float(sum(w * s[key][str(field)] if str(field) in s[key] else w * s[key][field] for w, s in zip(W, S)))
        return float(sum(w * s['configs'][cfg][key] for w, s in zip(W, S)))
    P('=' * 100); P('STAGE-1 GATE, SIMULATED OVER TIME (misprediction-weighted over traces)'); P('=' * 100)
    P(f"{len(S)} traces. Active threshold T={T_ACTIVE}, 8-bit counters, candidate filter 4N, first {int(WARM * 100)}% of each trace is gate warm-up.")
    P()
    P(f"{'variant':<10}{'N':>4}{'ageing D':>10}{'coverage':>10}{'routed':>9}{'TAGE miss':>11}{'churn/M':>9}{'readmit/M':>11}{'adm. misses':>13}")
    rows = []
    best = {}
    for var in VARIANTS:
        for N in NS:
            for D in DS:
                cfg = f'{var}|{N}|{D}'
                cov = wavg('coverage', cfg); rt = wavg('routed', cfg)
                mr = float(sum(w * s['configs'][cfg]['routed_tage_miss_rate'] for w, s in zip(W, S)))
                ch = wavg('churn_per_M', cfg); ra = wavg('readmits_per_M', cfg)
                adm = np.median([s['configs'][cfg]['median_admission_misses'] for s in S if s['configs'][cfg]['median_admission_misses'] is not None])
                rows.append(dict(variant=var, N=N, D=D, coverage=cov, routed=rt, routed_tage_miss_rate=mr, churn=ch, readmit=ra, admission=adm))
                P(f"{var:<10}{N:>4}{D:>10,}{100 * cov:>9.1f}%{100 * rt:>8.2f}%{100 * mr:>10.1f}%{ch:>9.1f}{ra:>11.1f}{adm:>13.0f}")
                if cov > best.get((var, N), (-1,))[0]: best[(var, N)] = (cov, D)
        P()
    P("oracles (hindsight upper bounds):")
    for N in NS:
        P(f"  N={N:>2}   best fixed set {100 * sum(w * s['oracle_static'][str(N)] for w, s in zip(W, S)):5.1f}%"
          f"   best set per tenth {100 * sum(w * s['oracle_tenth'][str(N)] for w, s in zip(W, S)):5.1f}%")
    P("\ncoverage = mispredictions that hit an ACTIVE gated branch; routed = executions sent to stage 2;")
    P("TAGE miss = TAGE-SC-L's miss rate on those routed executions; adm. misses = median misses a hard branch suffers before admission")

    # per-trace view at the best counter config for N=32
    D32 = best[('counter', 32)][1]
    P(f"\nper trace, N=32, ageing D={D32:,}: counter vs signature, and the per-tenth oracle")
    P(f"{'trace':<26}{'misp':>10}{'counter':>9}{'signat.':>9}{'oracle':>8}{'routed':>8}{'hard':>6}{'never':>7}")
    for s in S:
        c = s['configs'][f'counter|32|{D32}']; g = s['configs'][f'signature|32|{D32}']
        P(f"{s['trace']:<26}{s['mispredictions']:>10,}{100 * c['coverage']:>8.1f}%{100 * g['coverage']:>8.1f}%"
          f"{100 * s['oracle_tenth']['32']:>7.1f}%{100 * c['routed']:>7.2f}%{c['hard_count']:>6}{c['hard_never_active']:>7}")
    P("hard = branches covering 90% of the trace's mispredictions; never = of those, never activated")
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, 'gate_sim.txt'), 'w').write('\n'.join(lines) + '\n')
    import csv
    with open(os.path.join(OUT, 'gate_sim.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for var, st in [('counter', 'o-'), ('signature', 's-')]:
            ax.plot(NS, [100 * best[(var, N)][0] for N in NS], st, label=f'{var} (best ageing)')
        ax.plot(NS, [100 * sum(w * s['oracle_tenth'][str(N)] for w, s in zip(W, S)) for N in NS], 'k--', label='oracle per tenth')
        ax.plot(NS, [100 * sum(w * s['oracle_static'][str(N)] for w, s in zip(W, S)) for N in NS], 'k:', label='oracle fixed set')
        ax.set_xscale('log', base=2); ax.set_xticks(NS); ax.set_xticklabels(NS)
        ax.set_xlabel('gate table entries N'); ax.set_ylabel('% of mispredictions on active gated branches')
        ax.set_title('Online gate coverage'); ax.grid(alpha=.3); ax.legend(frameon=False, fontsize=8)
        plt.tight_layout(); plt.savefig(os.path.join(OUT, 'gate_sim.png'), dpi=150); plt.close()
    except Exception as e:
        print('figure skipped:', e)
    print(f"\nwritten: {OUT}/gate_sim.txt, gate_sim.csv, gate_sim.png")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--report', action='store_true'); ap.add_argument('traces', nargs='*')
    a = ap.parse_args()
    os.makedirs(SIM, exist_ok=True)
    if not a.report:
        names = a.traces or sorted(os.path.basename(p)[:-len('.normal.bin.gz')] for p in glob.glob(os.path.join(RES, '*.normal.bin.gz')))
        todo = [x for x in names if not os.path.exists(os.path.join(SIM, f'{x}.json'))]
        print(f"{len(names)} traces, {len(todo)} to simulate")
        if todo:
            with Pool(int(os.environ.get('PAR', 2))) as pool:
                list(pool.imap_unordered(safe, todo))
    report()

if __name__ == '__main__':
    main()
