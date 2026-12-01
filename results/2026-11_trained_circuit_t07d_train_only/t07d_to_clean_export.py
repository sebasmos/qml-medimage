#!/usr/bin/env python
"""
t07d_to_clean_export.py -- Evaluate the 10% clean-export cross-node check (8 of 80 Stage A and
8 of 80 Stage B runs = seed 0 across 2 encoders x 4 q, both kernels) for
results/2026-11_trained_circuit_t07d_train_only (RUNBOOK Section 6).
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


def klass(mean, lo, hi, h):
    if np.isnan(h):
        return 'missing'
    if mean >= 0.002 and lo > 0 and h < 0.05:
        return 'ahead'
    if mean <= -0.002 and hi < 0 and h < 0.05:
        return 'behind'
    return 'tied'


def load_parts(folder):
    fs = sorted(glob.glob(os.path.join(folder, 'res_*_insurance_none_n0_d0_s*.csv')))
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return df[df.model.isin(ENC) & df.q.isin(QS)].drop_duplicates(['model', 'q', 'seed', 'method'])


def build_verdicts(dfA, dfB, refs):
    W = pd.concat([dfA[['model', 'q', 'seed', 'method', 'auc']], dfB[['model', 'q', 'seed', 'method', 'auc']], refs[['model', 'q', 'seed', 'method', 'auc']]], ignore_index=True)
    W = W.drop_duplicates(['model', 'q', 'seed', 'method']).pivot(index=['model', 'q', 'seed'], columns='method', values='auc')
    out = {}
    all_pairs = []
    for k in KERNELS:
        all_pairs += [
            ('A', f'{k}T200w', f'{k}Uw'), ('A', f'{k}T200w', 'rbf_cv'), ('A', f'{k}T200w', f'{k}_cv'), ('A', f'{k}Uw', 'rbf_cv'),
            ('A', f'{k}T200w', f'{k}T200n'), ('A', f'{k}Uw', f'{k}Un'), ('A', f'{k}T200n', f'{k}Un'),
            ('B', f'{k}T800w', f'{k}Uw'), ('B', f'{k}T800w', 'rbf_cv'), ('B', f'{k}T800w', f'{k}T200w'), ('B', f'{k}T800w', f'{k}_cv'),
        ]
    for stage, a, b in all_pairs:
        cn = f'{a} minus {b}'
        items = []
        for m in ENC:
            for q in QS:
                d = (W.loc[(m, q)][a] - W.loc[(m, q)][b]).dropna().values
                mean = float(d.mean())
                se = float(d.std(ddof=1) / np.sqrt(len(d)))
                h = float(stats.t.ppf(0.975, len(d) - 1) * se)
                p = float(2 * stats.t.sf(abs(mean / se), len(d) - 1)) if se > 0 else 1.0
                items.append((m, q, mean, mean - h, mean + h, p))
        ph = holm([x[5] for x in items])
        for (m, q, mean, lo, hi, p), hv in zip(items, ph):
            out[(stage, cn, m, f'q{q}')] = klass(mean, lo, hi, hv)
    # Artefact rule
    ar_flags = [abs(float((W.loc[(m, 64)]['fidT200w'] - W.loc[(m, 64)]['fidUw']).dropna().mean())) <= 0.005 for m in ENC]
    out[('A', 'ARTEFACT_RULE', 'both', 'q64')] = 'grid_artefact' if all(ar_flags) else 'not_grid_artefact' if not any(ar_flags) else 'mixed'
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prod-root', default=HERE)
    ap.add_argument('--clean-root', required=True)
    ap.add_argument('--export-commit', required=True)
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()

    pA = load_parts(os.path.join(a.prod_root, 'parts_stageA'))
    pB = load_parts(os.path.join(a.prod_root, 'parts_stageB'))
    cA = load_parts(os.path.join(a.clean_root, 'parts_stageA'))
    cB = load_parts(os.path.join(a.clean_root, 'parts_stageB'))
    refs = load_parts(os.path.join(HK, 'parts_m22b'))
    refs = refs[refs.seed.isin(range(10)) & refs.method.isin(['rbf_cv', 'fid_cv', 'pqk_cv'])]

    pW = pd.concat([pA, pB], ignore_index=True)
    cW = pd.concat([cA, cB], ignore_index=True)
    pw = pW[pW.seed == CHECK_SEED].pivot(index=['model', 'q', 'seed'], columns='method', values='auc')
    cw = cW[cW.seed == CHECK_SEED].pivot(index=['model', 'q', 'seed'], columns='method', values='auc')
    rw = refs[refs.seed == CHECK_SEED].pivot(index=['model', 'q', 'seed'], columns='method', values='auc')

    pA_nodes = pA[pA.seed == CHECK_SEED].groupby(['model', 'q', 'seed'])['slurm_node'].first().to_dict()
    cA_nodes = cA[cA.seed == CHECK_SEED].groupby(['model', 'q', 'seed'])['slurm_node'].first().to_dict()
    pB_nodes = pB[pB.seed == CHECK_SEED].groupby(['model', 'q', 'seed', 'method'])['slurm_node'].first().to_dict()
    cB_nodes = cB[cB.seed == CHECK_SEED].groupby(['model', 'q', 'seed', 'method'])['slurm_node'].first().to_dict()

    expected = [(m, q, CHECK_SEED) for m in ENC for q in QS]
    rows = []
    n_diff_A = 0
    n_diff_B = 0
    for key in expected:
        pr, cr, rr = pw.loc[key], cw.loc[key], rw.loc[key]
        pnA, cnA = str(pA_nodes[key]), str(cA_nodes[key])
        pnB_f, cnB_f = str(pB_nodes[(*key, 'fidT800w')]), str(cB_nodes[(*key, 'fidT800w')])
        pnB_p, cnB_p = str(pB_nodes[(*key, 'pqkT800w')]), str(cB_nodes[(*key, 'pqkT800w')])
        dA = int(pnA != cnA)
        dBf = int(pnB_f != cnB_f)
        dBp = int(pnB_p != cnB_p)
        n_diff_A += dA
        n_diff_B += dBf + dBp
        row = {
            'model': key[0], 'q': int(key[1]), 'seed': int(key[2]),
            'prod_node_A': pnA, 'clean_node_A': cnA, 'diff_node_A': dA,
            'prod_node_B_fid': pnB_f, 'clean_node_B_fid': cnB_f, 'diff_node_B_fid': dBf,
            'prod_node_B_pqk': pnB_p, 'clean_node_B_pqk': cnB_p, 'diff_node_B_pqk': dBp,
        }
        for meth in ('fidT200w', 'fidUw', 'pqkT200w', 'pqkUw', 'fidT800w', 'pqkT800w'):
            row[f'abs_diff_{meth}'] = abs(float(cr[meth]) - float(pr[meth]))
        for cname, am, bm in [
            ('fidT200w_minus_fidUw', 'fidT200w', 'fidUw'),
            ('pqkT200w_minus_pqkUw', 'pqkT200w', 'pqkUw'),
            ('fidT200w_minus_rbf_cv', 'fidT200w', 'rbf_cv'),
            ('pqkT200w_minus_rbf_cv', 'pqkT200w', 'rbf_cv'),
            ('fidT800w_minus_fidUw', 'fidT800w', 'fidUw'),
            ('pqkT800w_minus_pqkUw', 'pqkT800w', 'pqkUw'),
            ('fidT800w_minus_rbf_cv', 'fidT800w', 'rbf_cv'),
            ('pqkT800w_minus_rbf_cv', 'pqkT800w', 'rbf_cv'),
        ]:
            bp = float(rr[bm]) if bm == 'rbf_cv' else float(pr[bm])
            bc = float(rr[bm]) if bm == 'rbf_cv' else float(cr[bm])
            row[f'abs_diff_{cname}'] = abs((float(cr[am]) - bc) - (float(pr[am]) - bp))
        rows.append(row)

    chk = pd.DataFrame(rows)
    chk.to_csv(os.path.join(a.out, 'clean_export_check.csv'), index=False)

    if n_diff_A != len(expected) or n_diff_B != 2 * len(expected):
        raise SystemExit(f'Cross-node check failed: A={n_diff_A}/{len(expected)} B={n_diff_B}/{2*len(expected)}')

    subA = pd.concat([pA[pA.seed != CHECK_SEED], cA[cA.seed == CHECK_SEED]], ignore_index=True)
    subB = pd.concat([pB[pB.seed != CHECK_SEED], cB[cB.seed == CHECK_SEED]], ignore_index=True)
    vp = build_verdicts(pA[pA.seed.isin(range(10))], pB[pB.seed.isin(range(10))], refs)
    vs = build_verdicts(subA[subA.seed.isin(range(10))], subB[subB.seed.isin(range(10))], refs)
    vchanges = [{'key': list(k), 'prod': vp[k], 'clean_sub': vs[k]} for k in sorted(vp) if vp[k] != vs[k]]

    metric_cols = [c for c in chk.columns if c.startswith('abs_diff_')]
    mean_diffs = {c: float(chk[c].mean()) for c in metric_cols}
    max_diffs = {c: float(chk[c].max()) for c in metric_cols}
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
        'n_runs_checked': int(len(chk)),
        'n_different_nodes_A': n_diff_A,
        'n_different_nodes_B': n_diff_B,
        'prod_nodes_A': sorted(chk['prod_node_A'].unique().tolist()),
        'clean_nodes_A': sorted(chk['clean_node_A'].unique().tolist()),
        'prod_nodes_B': sorted(set(chk['prod_node_B_fid']).union(chk['prod_node_B_pqk'])),
        'clean_nodes_B': sorted(set(chk['clean_node_B_fid']).union(chk['clean_node_B_pqk'])),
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
    print(f'clean_export_verdict={verdict} diffA={n_diff_A}/8 diffB={n_diff_B}/16 max_mean_abs_diff={max_mean_diff:.6f} vchanges={len(vchanges)}')


if __name__ == '__main__':
    main()
