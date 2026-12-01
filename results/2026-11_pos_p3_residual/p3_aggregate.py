#!/usr/bin/env python
"""p3_aggregate.py -- parts/*.json -> gate_cells.csv, gate_families.csv, gate_arms.csv, gate_geometry.csv, decision.json
(results/2026-11_pos_p3_residual, RUNBOOK.md).  Aggregates only."""
import glob
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
QUANTUM = ('bsp_', 'grid_')


def main():
    cells, fams, arms, geo = [], [], [], []
    for f in sorted(glob.glob(os.path.join(HERE, 'parts', '*.json'))):
        d = json.load(open(f))
        key = {k: d['cell'][k] for k in ('encoder', 'finding', 'rep')}
        cells.append(d['cell'])
        fams += [{**key, **r} for r in d['families']]
        arms += [{**key, **r} for r in d['arms']]
        geo += [{**key, **r} for r in d['geometry']]
    C, F, A, G = (pd.DataFrame(x) for x in (cells, fams, arms, geo))
    C.to_csv(os.path.join(HERE, 'gate_cells.csv'), index=False)
    F.to_csv(os.path.join(HERE, 'gate_families.csv'), index=False)
    A.to_csv(os.path.join(HERE, 'gate_arms.csv'), index=False)
    G.to_csv(os.path.join(HERE, 'gate_geometry.csv'), index=False)
    isq = A.arm.str.startswith(QUANTUM)
    svm = A.arm.isin(['rbf_p12', 'rbf_full', 'poly_p64'])
    dec = {
        'cells': int(len(C)), 'cells_expected': None,
        'cells_passing': int(C.cell_pass.sum()),
        'cells_passing_check1': int(C.check1_pass.sum()),
        'check1_gap_min': float(C.check1_gap.min()), 'check1_gap_median': float(C.check1_gap.median()), 'check1_gap_max': float(C.check1_gap.max()),
        'family_rows': int(len(F)), 'family_rows_passing_check2': int(F.check2_pass.sum()), 'family_rows_passing_check3': int(F.check3_pass.sum()),
        'family_rows_passing_checks_2_and_3': int((F.check2_pass & F.check3_pass).sum()),
        'check3_gap_min': float(F.check3_gap.min()), 'check3_gap_median': float(F.check3_gap.median()), 'check3_gap_max': float(F.check3_gap.max()),
        'check2_corr_min': float(F.check2_corr.min()), 'check2_corr_max': float(F.check2_corr.max()),
        'check2_g_min': float(F.check2_g_rbf_to_q.min()), 'check2_g_max': float(F.check2_g_rbf_to_q.max()),
        'q_minus_rbf_p12_min': float(F.q_minus_rbf_p12.min()), 'q_minus_rbf_p12_median': float(F.q_minus_rbf_p12.median()),
        'q_minus_rbf_p12_max': float(F.q_minus_rbf_p12.max()),
        'q_minus_lr_full_min': float(F.q_minus_lr_full.min()), 'q_minus_lr_full_median': float(F.q_minus_lr_full.median()),
        'q_minus_lr_full_max': float(F.q_minus_lr_full.max()),
        'family_rows_q_above_rbf_p12_interval_excludes_0': int((F.q_minus_rbf_p12_lo > 0).sum()),
        'family_rows_q_below_rbf_p12_interval_excludes_0': int((F.q_minus_rbf_p12_hi < 0).sum()),
        'family_rows_q_above_lr_full_interval_excludes_0': int((F.q_minus_lr_full_lo > 0).sum()),
        'family_rows_q_below_lr_full_interval_excludes_0': int((F.q_minus_lr_full_hi < 0).sum()),
        'edge_pick_share_quantum_entangled': float(A[isq & ~A.arm.str.endswith('_noent')].pick_on_edge.mean()),
        'edge_pick_share_quantum_no_entangler': float(A[isq & A.arm.str.endswith('_noent')].pick_on_edge.mean()),
        'edge_pick_share_rbf_p12': float(A[A.arm == 'rbf_p12'].pick_on_edge.mean()),
        'edge_pick_share_classical_svm': float(A[svm].pick_on_edge.mean()),
        'edge_pick_share_logistic': float(A[A.arm.str.startswith('lr_')].pick_on_edge.mean()),
        'capped_cv_fit_share_quantum': float(A[isq].cv_fits_capped.sum() / A[isq].cv_fits.sum()),
        'capped_cv_fit_share_classical_svm': float(A[svm].cv_fits_capped.sum() / A[svm].cv_fits.sum()),
        'val_auc_age_sex_view_min': float(C.val_auc_age_sex_view.min()), 'val_auc_age_sex_view_max': float(C.val_auc_age_sex_view.max()),
        'status': 'GATE PASSED in at least one cell' if C.cell_pass.sum() else 'SCREENED OUT',
    }
    try:
        cc = pd.read_csv(os.path.join(HERE, 'cohort_counts.csv'))
        dec['cells_expected'] = int(cc.included.sum() * 2 * 2)
    except Exception:
        pass
    json.dump(dec, open(os.path.join(HERE, 'decision.json'), 'w'), indent=1)
    print(json.dumps(dec, indent=1))
    show = C[['encoder', 'finding', 'rep', 'check1_linear_val_auc', 'check1_best_nonlinear', 'check1_best_nonlinear_val_auc', 'check1_gap',
              'check1_lo', 'check1_hi', 'check1_pass', 'families_passing_checks_2_and_3', 'cell_pass', 'val_auc_age_sex_view']]
    print(show.round(4).to_string(index=False))
    piv = F.groupby('family')[['val_auc', 'val_auc_noent', 'check2_corr', 'check2_g_rbf_to_q', 'g_q_to_rbf', 'check2_pass', 'check3_gap',
                               'check3_pass', 'q_minus_rbf_p12', 'q_minus_lr_full', 'q_minus_best_classical']].mean().round(4)
    piv.to_csv(os.path.join(HERE, 'gate_family_means.csv'))
    print(piv.to_string())
    am = A.groupby('arm')[['inner_auc', 'val_auc', 'pick_on_edge', 'pick_capped']].mean().round(4)
    am.to_csv(os.path.join(HERE, 'gate_arm_means.csv'))
    print(am.to_string())


if __name__ == '__main__':
    main()
