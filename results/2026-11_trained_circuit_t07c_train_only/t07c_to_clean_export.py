#!/usr/bin/env python
"""
t07c_to_clean_export.py -- Evaluate the 10% clean-export cross-node check (8 of 80 Stage 2 runs:
seed 0 across 2 encoders x 4 q, respecting Stage 1 selection.json) for
results/2026-11_trained_circuit_t07c_train_only (RUNBOOK Section 6).
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
HK = os.path.join(RES, '2026-11_method_hybrid_kernels_pqk')
ENC = ['medsiglip-448-v2', 'rad-dino']
QS = [4, 8, 12, 64]
KERNELS = ['fid', 'pqk']
CHECK_SEED = 0
TOLERANCE = 0.0042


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


def load_parts(folder):
    fs = sorted(glob.glob(os.path.join(folder, 'res_*_insurance_none_n0_d0_s*.csv')))
    if not fs:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return df[df.model.isin(ENC) & df.q.isin(QS)].drop_duplicates(['model', 'q', 'seed', 'method'])


def build_cells(stage2_df, refs_df, passed):
    W = pd.concat([stage2_df[['model', 'q', 'seed', 'method', 'auc']], refs_df[['model', 'q', 'seed', 'method', 'auc']]], ignore_index=True)
    W = W.drop_duplicates(['model', 'q', 'seed', 'method']).pivot(index=['model', 'q', 'seed'], columns='method', values='auc')
    out = {}
    for k in KERNELS:
        if not passed[k]:
            continue
        for a, b in [(f'{k}T', f'{k}U'), (f'{k}T', 'rbf_cv'), (f'{k}T', f'{k}_cv'), (f'{k}U', 'rbf_cv')]:
            cn = f'{a} minus {b}'
            items = []
            for m in ENC:
                for q in passed[k]:
                    d = (W.loc[(m, q)][a] - W.loc[(m, q)][b]).dropna().values
                    mean = float(d.mean())
                    se = float(d.std(ddof=1) / np.sqrt(len(d)))
                    h = float(stats.t.ppf(0.975, len(d) - 1) * se)
                    p = float(2 * stats.t.sf(abs(mean / se), len(d) - 1)) if se > 0 else 1.0
                    items.append((m, q, mean, mean - h, mean + h, p))
            ph = holm([x[5] for x in items])
            for (m, q, mean, lo, hi, p), hv in zip(items, ph):
                out[(cn, m, f'q{q}')] = classify(mean, lo, hi, hv)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prod-parts', default=os.path.join(HERE, 'parts_stage2'))
    ap.add_argument('--clean-parts', required=True)
    ap.add_argument('--export-commit', required=True)
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()

    sel = json.load(open(os.path.join(HERE, 'selection.json')))['cells']
    passed = {k: [q for q in QS if sel.get(f'{k}_q{q}', {}).get('status') == 'passed'] for k in KERNELS}
    qrun = sorted(set(passed['fid']) | set(passed['pqk']))

    prod_df = load_parts(a.prod_parts)
    clean_df = load_parts(a.clean_parts)
    refs_df = load_parts(os.path.join(HK, 'parts_m22b'))
    refs_df = refs_df[refs_df.seed.isin(range(10)) & refs_df.method.isin(['rbf_cv', 'fid_cv', 'pqk_cv'])]

    pw = prod_df[prod_df.seed == CHECK_SEED].pivot(index=['model', 'q', 'seed'], columns='method', values='auc')
    cw = clean_df[clean_df.seed == CHECK_SEED].pivot(index=['model', 'q', 'seed'], columns='method', values='auc')
    rw = refs_df[refs_df.seed == CHECK_SEED].pivot(index=['model', 'q', 'seed'], columns='method', values='auc')
    pnodes = prod_df[prod_df.seed == CHECK_SEED].groupby(['model', 'q', 'seed'])['slurm_node'].first().to_dict()
    cnodes = clean_df[clean_df.seed == CHECK_SEED].groupby(['model', 'q', 'seed'])['slurm_node'].first().to_dict()

    expected = [(m, q, CHECK_SEED) for m in ENC for q in qrun]
    rows = []
    for key in expected:
        assert key in pw.index, f'Missing prod key {key}'
        assert key in cw.index, f'Missing clean key {key}'
        pn, cn_node = str(pnodes[key]), str(cnodes[key])
        pr, cr, rr = pw.loc[key], cw.loc[key], rw.loc[key]
        row = {
            'model': key[0],
            'q': int(key[1]),
            'seed': int(key[2]),
            'prod_node': pn,
            'clean_node': cn_node,
            'different_node': int(pn != cn_node),
        }
        for k in KERNELS:
            if key[1] in passed[k]:
                row[f'abs_diff_{k}T'] = abs(float(cr[f'{k}T']) - float(pr[f'{k}T']))
                row[f'abs_diff_{k}U'] = abs(float(cr[f'{k}U']) - float(pr[f'{k}U']))
                row[f'abs_diff_{k}T_minus_{k}U'] = abs((float(cr[f'{k}T']) - float(cr[f'{k}U'])) - (float(pr[f'{k}T']) - float(pr[f'{k}U'])))
                row[f'abs_diff_{k}T_minus_rbf_cv'] = abs((float(cr[f'{k}T']) - float(rr['rbf_cv'])) - (float(pr[f'{k}T']) - float(rr['rbf_cv'])))
            else:
                row[f'abs_diff_{k}T'] = np.nan
                row[f'abs_diff_{k}U'] = np.nan
                row[f'abs_diff_{k}T_minus_{k}U'] = np.nan
                row[f'abs_diff_{k}T_minus_rbf_cv'] = np.nan
        rows.append(row)

    chk = pd.DataFrame(rows)
    chk.to_csv(os.path.join(a.out, 'clean_export_check.csv'), index=False)

    n_diff = int(chk['different_node'].sum())
    if n_diff != len(expected):
        raise SystemExit(f'Cross-node check failed: only {n_diff}/{len(expected)} ran on different nodes')

    sub_df = pd.concat([prod_df[prod_df.seed != CHECK_SEED], clean_df[clean_df.seed == CHECK_SEED]], ignore_index=True)
    cls_prod = build_cells(prod_df[prod_df.seed.isin(range(10))], refs_df, passed)
    cls_sub = build_cells(sub_df[sub_df.seed.isin(range(10))], refs_df, passed)
    vchanges = [
        {'cell': list(k), 'prod': cls_prod[k], 'clean_sub': cls_sub[k]}
        for k in sorted(cls_prod)
        if cls_prod[k] != cls_sub[k]
    ]

    metric_cols = [c for c in chk.columns if c.startswith('abs_diff_')]
    mean_diffs = {c: float(chk[c].dropna().mean()) for c in metric_cols}
    max_diffs = {c: float(chk[c].dropna().max()) for c in metric_cols}
    max_mean_diff = max(mean_diffs.values())

    if len(vchanges) > 0:
        verdict = 'NOT REPRODUCED'
    elif max_mean_diff > TOLERANCE:
        verdict = 'VERDICTS REPRODUCED, TOLERANCE EXCEEDED'
    else:
        verdict = 'REPRODUCED'

    summary = {
        'export_commit': a.export_commit,
        'check_seed': CHECK_SEED,
        'passed_cells': passed,
        'n_runs_checked': int(len(chk)),
        'n_different_nodes': n_diff,
        'prod_nodes': sorted(chk['prod_node'].unique().tolist()),
        'clean_nodes': sorted(chk['clean_node'].unique().tolist()),
        'tolerance': TOLERANCE,
        'mean_abs_diffs': mean_diffs,
        'max_abs_diffs': max_diffs,
        'max_mean_abs_diff': float(max_mean_diff),
        'substituted_verdict_changes': len(vchanges),
        'verdict_changes_detail': vchanges,
        'verdict': verdict,
    }
    with open(os.path.join(a.out, 'clean_export_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(a.out, 'export_commit.txt'), 'w', encoding='utf-8') as f:
        f.write(a.export_commit + '\n')
    print(f'clean_export_verdict={verdict} diff_nodes={n_diff}/{len(chk)} max_mean_abs_diff={max_mean_diff:.6f} vchanges={len(vchanges)}')


if __name__ == '__main__':
    main()
