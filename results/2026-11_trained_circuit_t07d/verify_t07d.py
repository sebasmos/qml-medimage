"""Independent recomputation of the T07d tables from the per-run aggregate rows.

Does not import aggregate_t07d.py or aggregate_r4.py. Reads parts_stageA/, parts_stageB/, the T07c rows of
../2026-11_trained_circuit_t07c/parts_stage2 and the stored reference rows (rbf_cv, fid_cv, pqk_cv) of
../2026-11_method_hybrid_kernels_pqk/parts_b, and compares with t07d_A_cells.csv, t07d_B_cells.csv, t07d_A_validity.csv,
t07d_A_artefact.csv and t07d_B_training.csv. Prints only aggregates. Exit code 0 if everything agrees.
The patient-clustered intervals need the private per-row scores and are not recomputed here.
"""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
HK = os.path.join(RES, '2026-11_method_hybrid_kernels_pqk')
T7C = os.path.join(RES, '2026-11_trained_circuit_t07c', 'parts_stage2')
ENC = ['medsiglip-448-v2', 'rad-dino']
QS = [4, 8, 12, 64]
SEEDS = list(range(10))
bad = 0


def rows(pattern, methods=None):
    out = []
    for f in sorted(glob.glob(pattern)):
        d = pd.read_csv(f)
        d = d[d.model.isin(ENC) & d.seed.isin(SEEDS) & d.q.isin(QS)]
        if methods:
            d = d[d.method.isin(methods)]
        out.append(d[['model', 'q', 'seed', 'method', 'auc', 'detail']])
    return pd.concat(out, ignore_index=True).drop_duplicates(['model', 'q', 'seed', 'method']) if out else pd.DataFrame(columns=['model', 'q', 'seed', 'method', 'auc', 'detail'])


NA = rows(os.path.join(HERE, 'parts_stageA', 'res_*.csv'))
NB = rows(os.path.join(HERE, 'parts_stageB', 'res_*.csv'))
RB = pd.concat([rows(os.path.join(HK, 'parts_b', f'res_{m}_q{q}_insurance_none_n0_d0_s*.csv'), ['rbf_cv', 'fid_cv', 'pqk_cv']) for m in ENC for q in QS], ignore_index=True)
OLD = rows(os.path.join(T7C, 'res_*.csv'))
print(f'stage A runs: {NA.groupby(["model", "q", "seed"]).ngroups} of 80, rows {len(NA)} (expected 640); stage B runs with both kernel types: '
      f'{int((NB.groupby(["model", "q", "seed"]).method.nunique() == 2).sum())} of 80, rows {len(NB)} (expected 160)')
bad += (len(NA) != 640) + (len(NB) != 160)
W = pd.concat([NA, NB, RB], ignore_index=True).pivot_table(index=['model', 'q', 'seed'], columns='method', values='auc')


def check_cells(name, primary):
    """Every contrast of the cells file: mean, interval, Holm over its 8 cells, class; the 16-cell Holm for the primary kinds."""
    global bad
    C = pd.read_csv(os.path.join(HERE, name))
    nbad = 0
    comp = {}
    for cn in C.contrast.unique():
        a, b = cn.split(' minus ')
        cells = []
        for m in ENC:
            for q in QS:
                try:
                    d = (W.loc[(m, q)][a] - W.loc[(m, q)][b]).dropna().values
                except KeyError:
                    d = np.array([])
                if len(d) < 3:
                    cells.append([m, q, len(d), np.nan, np.nan, np.nan, np.nan]); continue
                mean = d.mean(); se = d.std(ddof=1) / np.sqrt(len(d)); h = stats.t.ppf(0.975, len(d) - 1) * se
                p = 2 * stats.t.sf(abs(mean / se), len(d) - 1) if se > 0 else 1.0
                cells.append([m, q, len(d), mean, mean - h, mean + h, p])
        comp[cn] = cells
        ph = holm([c[6] for c in cells])
        for c, h in zip(cells, ph):
            m, q, n, mean, lo, hi, p = c
            cl = klass(mean, lo, hi, h)
            ref = C[(C.contrast == cn) & (C.model == m) & (C.cell == f'q{q}')]
            ok = len(ref) == 1 and ref.cls.iloc[0] == cl and (cl == 'missing' or (abs(ref['mean'].iloc[0] - mean) < 1e-9 and abs(ref.lo.iloc[0] - lo) < 1e-9 and abs(ref.hi.iloc[0] - hi) < 1e-9
                                                                         and abs(ref.p_holm.iloc[0] - h) < 1e-9 and int(ref.n.iloc[0]) == n))
            nbad += (not ok)
            if not ok or cn in primary:
                print(f'  {cn} | {m} q{q} | n {n} | mean {mean:+.4f} [{lo:+.4f}, {hi:+.4f}] | Holm p {h:.4f} | {cl} | {name} agrees: {ok}')
    for fa, fb in (('T', 'U'), ('T', 'rbf_cv')):
        fam = [cn for cn in primary if (cn.endswith('rbf_cv') if fb == 'rbf_cv' else not cn.endswith('rbf_cv'))]
        allc = [(cn, c) for cn in fam for c in comp[cn]]
        ph = holm([c[6] for _, c in allc])
        for (cn, c), h in zip(allc, ph):
            m, q, n, mean, lo, hi, p = c
            ref = C[(C.contrast == cn) & (C.model == m) & (C.cell == f'q{q}')]
            ok = len(ref) == 1 and (np.isnan(h) or (abs(ref.p_holm16.iloc[0] - h) < 1e-9 and ref.cls16.iloc[0] == klass(mean, lo, hi, h)))
            nbad += (not ok)
            if not ok:
                print(f'  16-cell Holm of {cn} | {m} q{q}: recomputed {h:.4f} | {name} agrees: {ok}')
    print(f'{name}: {len(C)} cells, {C.contrast.nunique()} contrasts, disagreements {nbad}')
    bad += nbad


def holm(ps):
    ps = np.array(ps, float)
    idx = [i for i in np.argsort(ps) if not np.isnan(ps[i])]
    ph = np.full(len(ps), np.nan); run = 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (len(idx) - r) * ps[i])); ph[i] = run
    return ph


def klass(mean, lo, hi, h):
    return 'missing' if np.isnan(h) else ('ahead' if (mean >= 0.002 and lo > 0 and h < 0.05) else 'behind' if (mean <= -0.002 and hi < 0 and h < 0.05) else 'tied')


check_cells('t07d_A_cells.csv', ['fidT200w minus fidUw', 'pqkT200w minus pqkUw', 'fidT200w minus rbf_cv', 'pqkT200w minus rbf_cv'])
check_cells('t07d_B_cells.csv', ['fidT800w minus fidUw', 'pqkT800w minus pqkUw', 'fidT800w minus rbf_cv', 'pqkT800w minus rbf_cv'])

# ---- validity of stage A: the narrow-grid replicas against the T07c rows
V = pd.read_csv(os.path.join(HERE, 't07d_A_validity.csv'))
for i, (arm, old) in enumerate((('Un', 'U'), ('T200n', 'T'))):
    ds = []
    for k in ('fid', 'pqk'):
        m = NA[NA.method == k + arm].merge(OLD[OLD.method == k + old], on=['model', 'q', 'seed'], suffixes=('', '_old'))
        ds += list((m.auc - m.auc_old).abs())
    mean, mx = float(np.mean(ds)), float(np.max(ds))
    valid = bool(mean <= 1e-4 and mx <= 0.003)
    ok = abs(V.mean_abs_auc_diff.iloc[i] - mean) < 1e-12 and abs(V.max_abs_auc_diff.iloc[i] - mx) < 1e-12 and int(V.entries.iloc[i]) == len(ds) and bool(V.valid.iloc[i]) == valid
    bad += (not ok)
    print(f'validity {arm} against T07c {old}: mean {mean:.1e} largest {mx:.4f} entries {len(ds)} valid {valid} | t07d_A_validity.csv agrees: {ok}')

# ---- the stage-A rule for the fidelity kernel at q = 64
AR = pd.read_csv(os.path.join(HERE, 't07d_A_artefact.csv'))
for m in ENC:
    d = (W.loc[(m, 64)]['fidT200w'] - W.loc[(m, 64)]['fidUw']).dropna().values
    ref = AR[AR.model == m]
    ok = len(ref) == 1 and abs(ref.mean_wide_grid.iloc[0] - d.mean()) < 1e-9 and bool(ref.within_margin.iloc[0]) == bool(abs(d.mean()) <= 0.005)
    bad += (not ok)
    print(f'stage-A rule, fidelity q64 {m}: trained minus untrained on the wider grid {d.mean():+.4f}, within 0.005: {abs(d.mean()) <= 0.005} | t07d_A_artefact.csv agrees: {ok}')

# ---- training table of stage B
TR = pd.read_csv(os.path.join(HERE, 't07d_B_training.csv'))
for k in ('fid', 'pqk'):
    for q in QS:
        ds = [json.loads(x) for x in NB[(NB.method == f'{k}T800w') & (NB.q == q)].detail]
        ref = TR[(TR.kernel == k) & (TR.q == q)]
        if not ds or len(ref) != 1:
            print(f'  training {k} q{q}: missing'); bad += 1; continue
        nf = sum(bool(d['fired']) for d in ds)
        assert all((d['stop_iter'] is not None) == bool(d['fired']) and d['iters_run'] <= 800 and (d['fired'] or d['iters_run'] == 800) for d in ds)
        sub = float(np.median([d['kta_end'] - d['kta_start'] for d in ds])); hold = float(np.median([d['hold_kept'] - d['hold_start'] for d in ds])); norm = float(np.median([d['norm'] for d in ds]))
        tr = 'transfers' if (sub > 0 and hold >= 0.5 * sub) else 'partly' if hold > 0 else 'does not transfer'
        ok = (int(ref.runs.iloc[0]) == len(ds) and int(ref.stop_rule_fired.iloc[0]) == nf and bool(ref.converged.iloc[0]) == (nf >= 15) and abs(ref.median_kta_gain.iloc[0] - sub) < 1e-9
              and abs(ref.median_hold_gain.iloc[0] - hold) < 1e-9 and abs(ref.median_norm.iloc[0] - norm) < 1e-9 and ref.transfer.iloc[0] == tr and bool(ref.moved.iloc[0]) == (norm >= 0.5 and sub >= 0.01))
        bad += (not ok)
        print(f'  training {k} q{q}: runs {len(ds)} stop rule fired {nf} converged {nf >= 15} median alignment gain {sub:+.4f} held-out {hold:+.4f} ({tr}) | t07d_B_training.csv agrees: {ok}')
print('ALL AGREE' if bad == 0 else f'DISAGREEMENTS OR GAPS: {bad}')
sys.exit(0 if bad == 0 else 1)
