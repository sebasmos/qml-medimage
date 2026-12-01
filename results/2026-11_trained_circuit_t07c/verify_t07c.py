"""Independent recomputation of the T07c selection and stage-2 classes from the per-run aggregate rows.

Does not import aggregate_t07c.py or aggregate_r4.py. Reads parts_stage1/, parts_stage2/, selection.json,
t07c_cells.csv, t07c_movement.csv and the stored reference rows (rbf_cv, fid_cv, pqk_cv) of
../2026-11_method_hybrid_kernels_pqk/parts_b. Prints only aggregates. Exit code 0 if everything agrees.
"""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
HK = os.path.join(os.path.dirname(HERE), '2026-11_method_hybrid_kernels_pqk')
ENC = ['medsiglip-448-v2', 'rad-dino']
bad = 0

# ---- stage 1: selection
R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_stage1', 's1_*.csv')))], ignore_index=True)
R = R[R.seed.isin([0, 1])]
R['dk'] = R.kta_end - R.kta_start
sel = json.load(open(os.path.join(HERE, 'selection.json')))['cells']
print(f'stage 1 rows: {len(R)} (expected 96)')
passed = {'fid': [], 'pqk': []}
for (k, q), g in R.groupby(['kernel', 'q']):
    t = g.groupby('gain').agg(n=('dk', 'size'), mean=('dk', 'mean'), med=('dk', 'median'), norm=('norm', 'median')).reset_index().sort_values('gain')
    c = sel[f'{k}_q{q}']
    if (t.n != 4).any():
        st = 'incomplete'; ok = c['status'] == 'incomplete'
    else:
        best = t[t['mean'] >= t['mean'].max() - 1e-9].iloc[0]
        st = 'passed' if (best.norm >= 0.5 and best.med >= 0.01) else 'not_moved'
        ok = (c['status'] == st and abs(c['gain'] - best.gain) < 1e-12 and abs(c['mean_kta_gain'] - best['mean']) < 1e-9
              and abs(c['median_kta_gain'] - best.med) < 1e-9 and abs(c['median_norm'] - best.norm) < 1e-9)
        if st == 'passed':
            passed[k].append(int(q))
        print(f'  {k} q{q}: gain {best.gain} mean gain {best["mean"]:+.4f} median gain {best.med:+.4f} median norm {best.norm:.3f} {st} | selection.json agrees: {ok}')
    if (t.n != 4).any():
        print(f'  {k} q{q}: incomplete | selection.json agrees: {ok}')
    bad += (not ok)

# ---- stage 2: contrasts
def auc_table(folder, methods):
    rows = []
    for f in glob.glob(os.path.join(folder, 'res_*_insurance_none_n0_d0_s*.csv')):
        d = pd.read_csv(f)
        d = d[d.method.isin(methods) & d.model.isin(ENC)]
        rows.append(d[['model', 'q', 'seed', 'method', 'auc']])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=['model', 'q', 'seed', 'method', 'auc'])

T = auc_table(os.path.join(HERE, 'parts_stage2'), ['fidT', 'fidU', 'pqkT', 'pqkU'])
B = auc_table(os.path.join(HK, 'parts_b'), ['rbf_cv', 'fid_cv', 'pqk_cv'])
A = pd.concat([T, B], ignore_index=True)
A = A[A.seed.isin(range(10))].drop_duplicates(['model', 'q', 'seed', 'method'])
W = A.pivot_table(index=['model', 'q', 'seed'], columns='method', values='auc')
nrun = T[T.seed.isin(range(10))].groupby(['model', 'q', 'seed']).ngroups
qrun = sorted(set(passed['fid']) | set(passed['pqk']))
print(f'stage 2 runs: {nrun} of {len(qrun) * 20} (q that passed: {qrun})')
bad += (nrun != len(qrun) * 20)
C = pd.read_csv(os.path.join(HERE, 't07c_cells.csv'))
out = []
for k in ['fid', 'pqk']:
    for a, b in [(f'{k}T', f'{k}U'), (f'{k}T', 'rbf_cv'), (f'{k}T', f'{k}_cv'), (f'{k}U', 'rbf_cv')]:
        cells = []
        for m in ENC:
            for q in passed[k]:
                try:
                    d = (W.loc[(m, q)][a] - W.loc[(m, q)][b]).dropna().values
                except KeyError:
                    d = np.array([])
                if len(d) < 2:
                    cells.append([m, q, len(d), np.nan, np.nan, np.nan, np.nan]); continue
                mean = d.mean(); se = d.std(ddof=1) / np.sqrt(len(d)); h = stats.t.ppf(0.975, len(d) - 1) * se
                p = 2 * stats.t.sf(abs(mean / se), len(d) - 1) if se > 0 else (1.0 if mean == 0 else 0.0)
                cells.append([m, q, len(d), mean, mean - h, mean + h, p])
        ps = np.array([c[6] for c in cells]); idx = [i for i in np.argsort(ps) if not np.isnan(ps[i])]
        ph = np.full(len(ps), np.nan); run = 0.0
        for r, i in enumerate(idx):
            run = max(run, min(1.0, (len(idx) - r) * ps[i])); ph[i] = run
        for c, h in zip(cells, ph):
            m, q, n, mean, lo, hi, p = c
            cl = 'missing' if np.isnan(p) else ('ahead' if (mean >= 0.002 and lo > 0 and h < 0.05) else 'behind' if (mean <= -0.002 and hi < 0 and h < 0.05) else 'tied')
            ref = C[(C.contrast == f'{a} minus {b}') & (C.model == m) & (C.cell == f'q{q}')]
            ok = len(ref) == 1 and ref.cls.iloc[0] == cl and (cl == 'missing' or (abs(ref['mean'].iloc[0] - mean) < 1e-9 and abs(ref.lo.iloc[0] - lo) < 1e-9 and abs(ref.p_holm.iloc[0] - h) < 1e-9 and int(ref.n.iloc[0]) == n))
            bad += (not ok)
            out.append(f'  {a} minus {b} | {m} q{q} | n {n} | mean {mean:+.4f} [{lo:+.4f}, {hi:+.4f}] | Holm p {h:.4f} | {cl} | t07c_cells.csv agrees: {ok}')
print('\n'.join(out))

# ---- movement over the stage-2 runs
M = pd.read_csv(os.path.join(HERE, 't07c_movement.csv'))
for k in ['fid', 'pqk']:
    for q in passed[k]:
        ds = []
        for f in glob.glob(os.path.join(HERE, 'parts_stage2', f'res_*_q{q}_insurance_none_n0_d0_s*.csv')):
            d = pd.read_csv(f); d = d[d.method == f'{k}T']
            ds += [json.loads(x) for x in d.detail if isinstance(x, str) and x]
        if not ds:
            print(f'  movement {k} q{q}: no runs'); bad += 1; continue
        norm = float(np.median([x['norm'] for x in ds])); gain = float(np.median([x['kta_end'] - x['kta_start'] for x in ds]))
        ref = M[(M.kernel == k) & (M.q == q)]
        ok = len(ref) == 1 and abs(ref.median_norm.iloc[0] - norm) < 1e-9 and abs(ref.median_kta_gain.iloc[0] - gain) < 1e-9 and bool(ref.moved.iloc[0]) == (norm >= 0.5 and gain >= 0.01) and int(ref.runs.iloc[0]) == len(ds)
        bad += (not ok)
        print(f'  movement {k} q{q}: runs {len(ds)} median norm {norm:.3f} median alignment gain {gain:+.4f} moved {norm >= 0.5 and gain >= 0.01} | t07c_movement.csv agrees: {ok}')
print('ALL AGREE' if bad == 0 else f'DISAGREEMENTS OR GAPS: {bad}')
sys.exit(0 if bad == 0 else 1)
