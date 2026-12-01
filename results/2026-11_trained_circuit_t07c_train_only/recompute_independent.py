#!/usr/bin/env python
"""
Independent zero-repo-import recomputation of results/2026-11_trained_circuit_t07c_train_only.

Imports ONLY stdlib + numpy, pandas, scipy. Reads raw parts_stage1/, parts_stage2/,
../2026-11_method_hybrid_kernels_pqk/parts_m22b/, and stored T tables in
../2026-11_trained_circuit_t07c/. Asserts max numeric diff < 1e-12 and 0 verdict mismatches.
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
T7C_T = os.path.join(RES, '2026-11_trained_circuit_t07c')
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


def classify(mean, lo, hi, p_holm):
    if np.isnan(p_holm):
        return 'missing'
    if mean >= 0.002 and lo > 0 and p_holm < 0.05:
        return 'ahead'
    if mean <= -0.002 and hi < 0 and p_holm < 0.05:
        return 'behind'
    return 'tied'


def load_auc(folder, methods):
    rows = []
    for f in sorted(glob.glob(os.path.join(folder, 'res_*_insurance_none_n0_d0_s*.csv'))):
        d = pd.read_csv(f)
        d = d[(d['planted'].astype(str) == 'none') & (d['label'] == 'insurance') & (d['ntrain'] > 1000)]
        d = d[d['method'].isin(methods) & d['model'].isin(ENC) & d['q'].isin(QS) & d['seed'].isin(range(10))]
        rows.append(d[['model', 'q', 'seed', 'method', 'auc']])
    return pd.concat(rows, ignore_index=True).drop_duplicates(['model', 'q', 'seed', 'method'])


def main():
    max_diff = 0.0
    bad = 0

    # Stage 1 selection
    s1_files = sorted(glob.glob(os.path.join(HERE, 'parts_stage1', 's1_*.csv')))
    R1 = pd.concat([pd.read_csv(f) for f in s1_files], ignore_index=True)
    R1 = R1[R1['model'].isin(ENC) & R1['seed'].isin([0, 1])].drop_duplicates(['model', 'q', 'seed', 'kernel', 'gain'])
    R1['dk'] = R1['kta_end'] - R1['kta_start']
    sel = json.load(open(os.path.join(HERE, 'selection.json')))['cells']
    passed = {'fid': [], 'pqk': []}
    for k in KERNELS:
        for q in QS:
            g = R1[(R1['kernel'] == k) & (R1['q'] == q)]
            t = g.groupby('gain').agg(n=('dk', 'size'), mean=('dk', 'mean'), med=('dk', 'median'), norm=('norm', 'median')).reset_index().sort_values('gain')
            assert (t['n'] == 4).all(), f'Stage 1 incomplete for {k} q{q}'
            best = t[t['mean'] >= t['mean'].max() - 1e-9].iloc[0]
            st = 'passed' if (best['norm'] >= 0.5 and best['med'] >= 0.01) else 'not_moved'
            c = sel[f'{k}_q{q}']
            diffs = [
                abs(c['gain'] - float(best['gain'])),
                abs(c['mean_kta_gain'] - float(best['mean'])),
                abs(c['median_kta_gain'] - float(best['med'])),
                abs(c['median_norm'] - float(best['norm'])),
            ]
            max_diff = max(max_diff, max(diffs))
            if c['status'] != st or max(diffs) >= TOL:
                print(f'MISMATCH stage1 {k} q{q}: {c} vs {best.to_dict()}')
                bad += 1
            if st == 'passed':
                passed[k].append(q)

    # Stage 2 contrasts
    N_to = load_auc(os.path.join(HERE, 'parts_stage2'), ['fidT', 'fidU', 'pqkT', 'pqkU'])
    B_to = load_auc(os.path.join(HK, 'parts_m22b'), ['rbf_cv', 'fid_cv', 'pqk_cv'])
    W_to = pd.concat([N_to, B_to], ignore_index=True).pivot(index=['model', 'q', 'seed'], columns='method', values='auc')

    N_t = load_auc(os.path.join(T7C_T, 'parts_stage2'), ['fidT', 'fidU', 'pqkT', 'pqkU'])
    B_t = load_auc(os.path.join(HK, 'parts_b'), ['rbf_cv', 'fid_cv', 'pqk_cv'])
    W_t = pd.concat([N_t, B_t], ignore_index=True).pivot(index=['model', 'q', 'seed'], columns='method', values='auc')

    C_to = pd.read_csv(os.path.join(HERE, 't07c_cells.csv'))
    CMP = pd.read_csv(os.path.join(HERE, 't07c_to_vs_t.csv'))
    C_t = pd.read_csv(os.path.join(T7C_T, 't07c_cells.csv'))
    assert len(CMP) == len(C_t) == 64, f'Expected 64 rows in t07c_to_vs_t.csv, got {len(CMP)}'

    seen_cmp = set()
    for k in KERNELS:
        for a, b in [(f'{k}T', f'{k}U'), (f'{k}T', 'rbf_cv'), (f'{k}T', f'{k}_cv'), (f'{k}U', 'rbf_cv')]:
            cn = f'{a} minus {b}'
            rows = []
            for m in ENC:
                for q in passed[k]:
                    d = (W_to.loc[(m, q)][a] - W_to.loc[(m, q)][b]).dropna().sort_index()
                    dt = (W_t.loc[(m, q)][a] - W_t.loc[(m, q)][b]).dropna().sort_index()
                    arr = d.values
                    mean = float(arr.mean())
                    se = float(arr.std(ddof=1) / np.sqrt(len(arr)))
                    h = float(stats.t.ppf(0.975, len(arr) - 1) * se)
                    p = float(2 * stats.t.sf(abs(mean / se), len(arr) - 1)) if se > 0 else 1.0
                    rows.append((m, q, len(arr), mean, mean - h, mean + h, p, float(d.min()), float(d.max()), float((d - dt).min()), float((d - dt).max())))
            ph = holm([x[6] for x in rows])
            for row, hval in zip(rows, ph):
                m, q, n, mean, lo, hi, p, mn_to, mx_to, mn_d, mx_d = row
                cl = classify(mean, lo, hi, hval)
                ref = C_to[(C_to.contrast == cn) & (C_to.model == m) & (C_to.cell == f'q{q}')]
                assert len(ref) == 1, f'Missing cell {cn} {m} q{q}'
                r = ref.iloc[0]
                diffs = [abs(r['mean'] - mean), abs(r['lo'] - lo), abs(r['hi'] - hi), abs(r['p'] - p), abs(r['p_holm'] - hval)]
                max_diff = max(max_diff, max(diffs))
                if r['cls'] != cl or int(r['n']) != n or max(diffs) >= TOL:
                    print(f'MISMATCH cell {cn} {m} q{q}: max_d={max(diffs)} cls={r["cls"]} vs {cl}')
                    bad += 1
                ref_cmp = CMP[(CMP.contrast == cn) & (CMP.model == m) & (CMP.cell == f'q{q}')]
                ref_t = C_t[(C_t.contrast == cn) & (C_t.model == m) & (C_t.cell == f'q{q}')]
                assert len(ref_cmp) == 1 and len(ref_t) == 1
                rc, rt = ref_cmp.iloc[0], ref_t.iloc[0]
                want_v = 'SAME' if cl == rt['cls'] else 'CHANGED'
                cdiffs = [
                    abs(rc['diff_TO_minus_T'] - (mean - float(rt['mean']))),
                    abs(rc['min_seed_TO'] - mn_to),
                    abs(rc['max_seed_TO'] - mx_to),
                    abs(rc['min_seed_diff'] - mn_d),
                    abs(rc['max_seed_diff'] - mx_d),
                ]
                max_diff = max(max_diff, max(cdiffs))
                if rc['verdict'] != want_v or max(cdiffs) >= TOL:
                    print(f'MISMATCH to_vs_t {cn} {m} q{q}')
                    bad += 1
                seen_cmp.add((cn, m, f'q{q}'))

    # Verify any non-passing cells are explicitly marked not_run / CHANGED in t07c_to_vs_t.csv
    for r in CMP.itertuples():
        key = (r.contrast, r.model, r.cell)
        if key not in seen_cmp:
            if r.cls_TO != 'not_run' or r.verdict != 'CHANGED':
                print(f'MISMATCH not_run row {key}: cls_TO={r.cls_TO} verdict={r.verdict}')
                bad += 1

    # Stage 2 movement
    MV = pd.read_csv(os.path.join(HERE, 't07c_movement.csv'))
    raw_s2 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, 'parts_stage2', 'res_*.csv')))], ignore_index=True)
    raw_s2 = raw_s2[raw_s2.model.isin(ENC) & raw_s2.seed.isin(range(10))].drop_duplicates(['model', 'q', 'seed', 'method'])
    for k in KERNELS:
        for q in passed[k]:
            g = raw_s2[(raw_s2['method'] == f'{k}T') & (raw_s2['q'] == q)]
            ds = [json.loads(x) for x in g['detail']]
            norm = float(np.median([d['norm'] for d in ds]))
            gain = float(np.median([d['kta_end'] - d['kta_start'] for d in ds]))
            ref = MV[(MV['kernel'] == k) & (MV['q'] == q)].iloc[0]
            diffs = [abs(ref['median_norm'] - norm), abs(ref['median_kta_gain'] - gain)]
            max_diff = max(max_diff, max(diffs))
            if bool(ref['moved']) != bool(norm >= 0.5 and gain >= 0.01) or max(diffs) >= TOL:
                print(f'MISMATCH movement {k} q{q}')
                bad += 1

    print(f'INDEPENDENT_RECOMPUTE cells={len(C_to)} cmp_rows={len(CMP)} max_diff={max_diff:.3e} mismatches={bad}')
    sys.exit(0 if bad == 0 else 1)


if __name__ == '__main__':
    main()
