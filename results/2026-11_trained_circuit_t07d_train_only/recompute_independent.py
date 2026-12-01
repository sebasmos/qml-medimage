#!/usr/bin/env python
"""
Independent zero-repo-import recomputation of results/2026-11_trained_circuit_t07d_train_only.

Imports ONLY stdlib + numpy, pandas, scipy. Reads raw parts_stageA/, parts_stageB/,
../2026-11_trained_circuit_t07c_train_only/parts_stage2/,
../2026-11_method_hybrid_kernels_pqk/parts_m22b/, and stored T files in
../2026-11_trained_circuit_t07d/. Asserts max numeric diff < 1e-12 and 0 verdict mismatches.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
HK = os.path.join(RES, '2026-11_method_hybrid_kernels_pqk')
T7C_TO = os.path.join(RES, '2026-11_trained_circuit_t07c_train_only')
T7D_T = os.path.join(RES, '2026-11_trained_circuit_t07d')
ENC = ['medsiglip-448-v2', 'rad-dino']
QS = [4, 8, 12, 64]
KERNELS = ['fid', 'pqk']
TOL = 1e-12


def holm(ps):
    ps = np.asarray(ps, dtype=float)
    idx = [i for i in np.argsort(ps) if not np.isnan(ps[i])]
    ph = np.full(len(ps), np.nan)
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (len(idx) - r) * ps[i]))
        ph[i] = run
    return ph


def klass(mean, lo, hi, h):
    if np.isnan(h):
        return 'missing'
    if mean >= 0.002 and lo > 0 and h < 0.05:
        return 'ahead'
    if mean <= -0.002 and hi < 0 and h < 0.05:
        return 'behind'
    return 'tied'


def load_parts(folder, detail=False):
    cols = ['model', 'q', 'seed', 'label', 'planted', 'ntrain', 'method', 'auc'] + (['detail'] if detail else [])
    rows = []
    for f in sorted(glob.glob(os.path.join(folder, 'res_*_insurance_none_n0_d0_s*.csv'))):
        d = pd.read_csv(f, usecols=lambda c: c in cols)
        d = d[(d['planted'].astype(str) == 'none') & (d['label'] == 'insurance') & (d['ntrain'] > 1000)]
        d = d[d['model'].isin(ENC) & d['q'].isin(QS) & d['seed'].isin(range(10))]
        rows.append(d)
    return pd.concat(rows, ignore_index=True).drop_duplicates(['model', 'q', 'seed', 'method'])


def main():
    max_diff = 0.0
    bad = 0

    NA = load_parts(os.path.join(HERE, 'parts_stageA'), detail=True)
    NB = load_parts(os.path.join(HERE, 'parts_stageB'), detail=True)
    B_to = load_parts(os.path.join(HK, 'parts_m22b'))
    B_to = B_to[B_to['method'].isin(['rbf_cv', 'fid_cv', 'pqk_cv'])]
    OLD_C = load_parts(os.path.join(T7C_TO, 'parts_stage2'))

    W_to = pd.concat([NA[['model', 'q', 'seed', 'method', 'auc']], NB[['model', 'q', 'seed', 'method', 'auc']], B_to[['model', 'q', 'seed', 'method', 'auc']]], ignore_index=True)
    W_to = W_to.drop_duplicates(['model', 'q', 'seed', 'method']).pivot(index=['model', 'q', 'seed'], columns='method', values='auc')

    NA_t = load_parts(os.path.join(T7D_T, 'parts_stageA'))
    NB_t = load_parts(os.path.join(T7D_T, 'parts_stageB'))
    B_t = load_parts(os.path.join(HK, 'parts_b'))
    B_t = B_t[B_t['method'].isin(['rbf_cv', 'fid_cv', 'pqk_cv'])]
    W_t = pd.concat([NA_t[['model', 'q', 'seed', 'method', 'auc']], NB_t[['model', 'q', 'seed', 'method', 'auc']], B_t[['model', 'q', 'seed', 'method', 'auc']]], ignore_index=True)
    W_t = W_t.drop_duplicates(['model', 'q', 'seed', 'method']).pivot(index=['model', 'q', 'seed'], columns='method', values='auc')

    CMP = pd.read_csv(os.path.join(HERE, 't07d_to_vs_t.csv'))
    assert len(CMP) == 176, f'Expected 176 rows in t07d_to_vs_t.csv, got {len(CMP)}'

    for stage, fname, primary in [
        ('A', 't07d_A_cells.csv', ['fidT200w minus fidUw', 'pqkT200w minus pqkUw', 'fidT200w minus rbf_cv', 'pqkT200w minus rbf_cv']),
        ('B', 't07d_B_cells.csv', ['fidT800w minus fidUw', 'pqkT800w minus pqkUw', 'fidT800w minus rbf_cv', 'pqkT800w minus rbf_cv']),
    ]:
        C = pd.read_csv(os.path.join(HERE, fname))
        C_t = pd.read_csv(os.path.join(T7D_T, fname))
        comp = {}
        for cn in C['contrast'].unique():
            a, b = cn.split(' minus ')
            cells = []
            for m in ENC:
                for q in QS:
                    d = (W_to.loc[(m, q)][a] - W_to.loc[(m, q)][b]).dropna().sort_index()
                    dt = (W_t.loc[(m, q)][a] - W_t.loc[(m, q)][b]).dropna().sort_index()
                    arr = d.values
                    mean = float(arr.mean())
                    se = float(arr.std(ddof=1) / np.sqrt(len(arr)))
                    h = float(stats.t.ppf(0.975, len(arr) - 1) * se)
                    p = float(2 * stats.t.sf(abs(mean / se), len(arr) - 1)) if se > 0 else 1.0
                    cells.append((m, q, len(arr), mean, mean - h, mean + h, p, float(d.min()), float(d.max()), float((d - dt).min()), float((d - dt).max())))
            comp[cn] = cells
            ph = holm([x[6] for x in cells])
            for c, hv in zip(cells, ph):
                m, q, n, mean, lo, hi, p, mn_to, mx_to, mn_d, mx_d = c
                cl = klass(mean, lo, hi, hv)
                r = C[(C.contrast == cn) & (C.model == m) & (C.cell == f'q{q}')].iloc[0]
                diffs = [abs(r['mean'] - mean), abs(r['lo'] - lo), abs(r['hi'] - hi), abs(r['p'] - p), abs(r['p_holm'] - hv)]
                max_diff = max(max_diff, max(diffs))
                if r['cls'] != cl or int(r['n']) != n or max(diffs) >= TOL:
                    print(f'MISMATCH {fname} {cn} {m} q{q}')
                    bad += 1
                rc = CMP[(CMP.stage == stage) & (CMP.contrast == cn) & (CMP.model == m) & (CMP.cell == f'q{q}')].iloc[0]
                rt = C_t[(C_t.contrast == cn) & (C_t.model == m) & (C_t.cell == f'q{q}')].iloc[0]
                cdiffs = [
                    abs(rc['diff_TO_minus_T'] - (mean - float(rt['mean']))),
                    abs(rc['min_seed_TO'] - mn_to),
                    abs(rc['max_seed_TO'] - mx_to),
                    abs(rc['min_seed_diff'] - mn_d),
                    abs(rc['max_seed_diff'] - mx_d),
                ]
                max_diff = max(max_diff, max(cdiffs))
                if rc['verdict'] != ('SAME' if cl == rt['cls'] else 'CHANGED') or max(cdiffs) >= TOL:
                    print(f'MISMATCH to_vs_t {stage} {cn} {m} q{q}')
                    bad += 1
        # 16-cell Holm check
        for fb in ('U', 'rbf_cv'):
            fam = [cn for cn in primary if (cn.endswith('rbf_cv') if fb == 'rbf_cv' else not cn.endswith('rbf_cv'))]
            allc = [(cn, c) for cn in fam for c in comp[cn]]
            ph16 = holm([c[6] for _, c in allc])
            for (cn, c), hv in zip(allc, ph16):
                m, q, n, mean, lo, hi, p = c[:7]
                r = C[(C.contrast == cn) & (C.model == m) & (C.cell == f'q{q}')].iloc[0]
                d16 = abs(r['p_holm16'] - hv)
                max_diff = max(max_diff, d16)
                if r['cls16'] != klass(mean, lo, hi, hv) or d16 >= TOL:
                    print(f'MISMATCH holm16 {fname} {cn} {m} q{q}')
                    bad += 1

    # Stage A validity vs t07c_train_only
    V = pd.read_csv(os.path.join(HERE, 't07d_A_validity.csv'))
    for i, (arm, old) in enumerate((('Un', 'U'), ('T200n', 'T'))):
        ds = []
        for k in KERNELS:
            m = NA[NA.method == k + arm].merge(OLD_C[OLD_C.method == k + old], on=['model', 'q', 'seed'], suffixes=('', '_old'))
            ds += list((m.auc - m.auc_old).abs())
        mean, mx = float(np.mean(ds)), float(np.max(ds))
        valid = bool(mean <= 1e-4 and mx <= 0.003)
        diffs = [abs(V.mean_abs_auc_diff.iloc[i] - mean), abs(V.max_abs_auc_diff.iloc[i] - mx)]
        max_diff = max(max_diff, max(diffs))
        if int(V.entries.iloc[i]) != len(ds) or bool(V.valid.iloc[i]) != valid or max(diffs) >= TOL:
            print(f'MISMATCH validity {arm}')
            bad += 1

    # Stage A artefact rule
    AR = pd.read_csv(os.path.join(HERE, 't07d_A_artefact.csv'))
    for m in ENC:
        d = (W_to.loc[(m, 64)]['fidT200w'] - W_to.loc[(m, 64)]['fidUw']).dropna().values
        ref = AR[AR.model == m].iloc[0]
        diff = abs(ref['mean_wide_grid'] - float(d.mean()))
        max_diff = max(max_diff, diff)
        if bool(ref['within_margin']) != bool(abs(d.mean()) <= 0.005) or diff >= TOL:
            print(f'MISMATCH artefact {m}')
            bad += 1

    # Stage B training/convergence/transfer
    TR = pd.read_csv(os.path.join(HERE, 't07d_B_training.csv'))
    for k in KERNELS:
        for q in QS:
            ds = [json.loads(x) for x in NB[(NB.method == f'{k}T800w') & (NB.q == q)]['detail']]
            ref = TR[(TR.kernel == k) & (TR.q == q)].iloc[0]
            nf = sum(bool(d['fired']) for d in ds)
            sub = float(np.median([d['kta_end'] - d['kta_start'] for d in ds]))
            hold = float(np.median([d['hold_kept'] - d['hold_start'] for d in ds]))
            norm = float(np.median([d['norm'] for d in ds]))
            tr = 'transfers' if (sub > 0 and hold >= 0.5 * sub) else 'partly' if hold > 0 else 'does not transfer'
            diffs = [abs(ref['median_kta_gain'] - sub), abs(ref['median_hold_gain'] - hold), abs(ref['median_norm'] - norm)]
            max_diff = max(max_diff, max(diffs))
            if (int(ref['runs']) != len(ds) or int(ref['stop_rule_fired']) != nf or bool(ref['converged']) != (nf >= 15)
                    or ref['transfer'] != tr or bool(ref['moved']) != (norm >= 0.5 and sub >= 0.01) or max(diffs) >= TOL):
                print(f'MISMATCH training {k} q{q}')
                bad += 1

    # Strict 14-cell T07c-gated subset (Amendment 2)
    SUB14 = pd.read_csv(os.path.join(HERE, 't07d_14cell_subset.csv'))
    assert len(SUB14) == 56, f'Expected 56 rows in t07d_14cell_subset.csv, got {len(SUB14)}'
    passed14 = {'fid': [4, 8, 12], 'pqk': [4, 8, 12, 64]}
    for stage, pairs in [('A', [('T200w', 'Uw'), ('T200w', 'rbf_cv')]), ('B', [('T800w', 'Uw'), ('T800w', 'rbf_cv')])]:
        for fa, fb in pairs:
            for k in KERNELS:
                a_col = f'{k}{fa}'
                b_col = 'rbf_cv' if fb == 'rbf_cv' else f'{k}{fb}'
                cn = f'{a_col} minus {b_col}'
                items = []
                for m in ENC:
                    for q in passed14[k]:
                        arr = (W_to.loc[(m, q)][a_col] - W_to.loc[(m, q)][b_col]).dropna().values
                        mean = float(arr.mean())
                        se = float(arr.std(ddof=1) / np.sqrt(len(arr)))
                        h = float(stats.t.ppf(0.975, len(arr) - 1) * se)
                        p = float(2 * stats.t.sf(abs(mean / se), len(arr) - 1)) if se > 0 else 1.0
                        items.append((m, q, len(arr), mean, mean - h, mean + h, p))
                ph = holm([x[6] for x in items])
                for (m, q, n, mean, lo, hi, p), hv in zip(items, ph):
                    r = SUB14[(SUB14.stage == stage) & (SUB14.contrast == cn) & (SUB14.model == m) & (SUB14.cell == f'q{q}')].iloc[0]
                    diffs = [abs(r['mean'] - mean), abs(r['lo'] - lo), abs(r['hi'] - hi), abs(r['p'] - p), abs(r['p_holm'] - hv)]
                    max_diff = max(max_diff, max(diffs))
                    if r['cls'] != klass(mean, lo, hi, hv) or int(r['n']) != n or max(diffs) >= TOL:
                        print(f'MISMATCH sub14 {stage} {cn} {m} q{q}')
                        bad += 1

    print(f'INDEPENDENT_RECOMPUTE rows={len(CMP)} max_diff={max_diff:.3e} mismatches={bad}')
    sys.exit(0 if bad == 0 else 1)


if __name__ == '__main__':
    main()
