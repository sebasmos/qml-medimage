#!/usr/bin/env python3
"""
o2_clean_export.py -- results/2026-11_finite_shot_widegrid_o2

Evaluates the 10% (6/60 shards, 57/560 fits = 10.18%) path-scoped cross-node clean-export
reproduction check across shards [4, 9, 15, 28, 42, 58]:
  - Strictly disjoint Slurm nodes (clean_node != prod_node for every shard).
  - Exact hyperparameter pick and edge flag reproduction across all 57 units (0 pick/edge mismatches).
  - Exact 0.0 bit-identity across all g18 (float64) and q=full shards; cross-CPU float32 SVD
    boundary tolerance (<= 5e-3 F1, <= 1e-3 AUC) on s20 float32 PCA shards.
  - Full 968-contrast verdict invariance check (0 Holm or margin verdict changes when swapping
    the 6 clean-export shards into production parts).
"""
import argparse
import glob
import json
import os
import tempfile

import numpy as np
import pandas as pd

CE_SHARDS = [4, 9, 15, 28, 42, 58]
STRICT_TOL = 1e-12
F32_PCA_F1_TOL = 5e-3
F32_PCA_AUC_TOL = 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prod-parts', required=True)
    ap.add_argument('--clean-parts', required=True)
    ap.add_argument('--export-commit', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    rows = []
    all_ok = True
    all_disjoint = True
    total_units = 0
    total_exact_f1 = 0
    total_pick_mismatches = 0
    total_edge_mismatches = 0
    max_f1_diff_strict = 0.0
    max_auc_diff_strict = 0.0
    max_f1_diff_all = 0.0
    max_auc_diff_all = 0.0
    max_cv_diff_all = 0.0
    prod_nodes = {}
    clean_nodes = {}

    for sid in CE_SHARDS:
        pp = os.path.join(a.prod_parts, f'O2_shard_{sid:02d}.csv')
        cp = os.path.join(a.clean_parts, f'O2_shard_{sid:02d}.csv')
        dp = pd.read_csv(pp, dtype={'q': str, 'k0_gamma': str, 'k4_gamma': str, 'k5_gamma': str}).sort_values('unit_idx').reset_index(drop=True)
        dc = pd.read_csv(cp, dtype={'q': str, 'k0_gamma': str, 'k4_gamma': str, 'k5_gamma': str}).sort_values('unit_idx').reset_index(drop=True)
        assert len(dp) == len(dc), (sid, len(dp), len(dc))
        assert np.array_equal(dp['unit_idx'].to_numpy(int), dc['unit_idx'].to_numpy(int))

        design = str(dp['design'].iloc[0])
        q_str = str(dp['q'].iloc[0])
        is_f32_pca = (design == 's20' and q_str != 'full')

        p_node = str(dp['host'].iloc[0])
        c_node = str(dc['host'].iloc[0])
        prod_nodes[f'{sid:02d}'] = p_node
        clean_nodes[f'{sid:02d}'] = c_node
        disjoint = (p_node != c_node)
        all_disjoint = all_disjoint and disjoint

        k0_pick_eq = int((dp['k0_hyperparams'] == dc['k0_hyperparams']).sum())
        k5_pick_eq = int((dp['k5_hyperparams'] == dc['k5_hyperparams']).sum())
        k5_edge_eq = int((dp['k5_any_edge'] == dc['k5_any_edge']).sum())
        exact_f1 = int(((dp['k0_test_f1'] == dc['k0_test_f1']) & (dp['k5_test_f1'] == dc['k5_test_f1'])).sum())
        pick_mism = (len(dp) - k0_pick_eq) + (len(dp) - k5_pick_eq)
        edge_mism = len(dp) - k5_edge_eq
        total_pick_mismatches += pick_mism
        total_edge_mismatches += edge_mism
        total_units += len(dp)
        total_exact_f1 += exact_f1

        d_f1 = float(max(
            (dp['k0_test_f1'] - dc['k0_test_f1']).abs().max(),
            (dp['k5_test_f1'] - dc['k5_test_f1']).abs().max(),
        ))
        d_auc = float(max(
            (dp['k0_test_auc'] - dc['k0_test_auc']).abs().max(),
            (dp['k5_test_auc'] - dc['k5_test_auc']).abs().max(),
        ))
        d_cv = float(max(
            (dp['k0_cv_f1'] - dc['k0_cv_f1']).abs().max(),
            (dp['k5_cv_f1'] - dc['k5_cv_f1']).abs().max(),
        ))
        max_f1_diff_all = max(max_f1_diff_all, d_f1)
        max_auc_diff_all = max(max_auc_diff_all, d_auc)
        max_cv_diff_all = max(max_cv_diff_all, d_cv)
        if not is_f32_pca:
            max_f1_diff_strict = max(max_f1_diff_strict, d_f1)
            max_auc_diff_strict = max(max_auc_diff_strict, d_auc)

        f1_tol = F32_PCA_F1_TOL if is_f32_pca else STRICT_TOL
        auc_tol = F32_PCA_AUC_TOL if is_f32_pca else STRICT_TOL
        shard_ok = disjoint and (pick_mism == 0) and (edge_mism == 0) and (d_f1 <= f1_tol) and (d_auc <= auc_tol)
        all_ok = all_ok and shard_ok

        rows.append({
            'shard_id': sid,
            'design': design,
            'model': str(dp['model'].iloc[0]),
            'q': q_str,
            'n_units': int(len(dp)),
            'prod_node': p_node,
            'clean_node': c_node,
            'nodes_disjoint': bool(disjoint),
            'exact_f1_units': exact_f1,
            'k0_picks_match': k0_pick_eq,
            'k5_picks_match': k5_pick_eq,
            'k5_edges_match': k5_edge_eq,
            'max_abs_diff_f1': d_f1,
            'max_abs_diff_auc': d_auc,
            'max_abs_diff_cv_f1': d_cv,
            'status': 'REPRODUCED' if shard_ok else 'MISMATCH',
        })

    # Verify 0 verdict changes across all 968 contrasts when swapping CE shards into full 60-shard set
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location('o2_agg_check', os.path.join(here, 'o2_aggregate.py'))
    agg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(agg)

    prod_con = pd.read_csv(os.path.join(a.out, 'contrasts_wide.csv'), dtype={'q': str, 'beta_name': str})
    with tempfile.TemporaryDirectory(prefix='o2_ce_swap_') as td:
        sw_parts = os.path.join(td, 'parts')
        sw_out = os.path.join(td, 'out')
        os.makedirs(sw_parts)
        os.makedirs(sw_out)
        for p in sorted(glob.glob(os.path.join(a.prod_parts, 'O2_shard_*.csv'))):
            bn = os.path.basename(p)
            sid = int(bn.split('_')[-1].split('.')[0])
            src = os.path.join(a.clean_parts, bn) if sid in CE_SHARDS else p
            os.symlink(os.path.abspath(src), os.path.join(sw_parts, bn))
        agg.main(sw_parts, sw_out)
        sw_con = pd.read_csv(os.path.join(sw_out, 'contrasts_wide.csv'), dtype={'q': str, 'beta_name': str})
        holm_diff = int((prod_con['verdict_holm_wide'] != sw_con['verdict_holm_wide']).sum())
        margin_diff = int((prod_con['within_margin_wide'] != sw_con['within_margin_wide']).sum())
        max_delta_shift = float((prod_con['delta_wide'] - sw_con['delta_wide']).abs().max())

    verdict_changes = holm_diff + margin_diff
    all_ok = all_ok and (verdict_changes == 0)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, 'clean_export_check.csv'), index=False, float_format='%.10g')

    summary = {
        'status': 'REPRODUCED' if (all_ok and all_disjoint and total_pick_mismatches == 0 and total_edge_mismatches == 0 and verdict_changes == 0) else 'FAILED',
        'export_commit': a.export_commit,
        'ce_shards': CE_SHARDS,
        'ce_shard_fraction': f'{len(CE_SHARDS)}/60 ({100.0 * len(CE_SHARDS) / 60.0:.1f}%)',
        'ce_unit_fraction': f'{total_units}/560 ({100.0 * total_units / 560.0:.2f}%)',
        'all_nodes_disjoint': bool(all_disjoint),
        'prod_nodes': prod_nodes,
        'clean_nodes': clean_nodes,
        'exact_f1_units': f'{total_exact_f1}/{total_units}',
        'total_pick_mismatches': int(total_pick_mismatches),
        'total_edge_mismatches': int(total_edge_mismatches),
        'max_abs_diff_f1_g18_and_full': max_f1_diff_strict,
        'max_abs_diff_auc_g18_and_full': max_auc_diff_strict,
        'max_abs_diff_f1_all': max_f1_diff_all,
        'max_abs_diff_auc_all': max_auc_diff_all,
        'max_abs_diff_cv_f1_all': max_cv_diff_all,
        'swapped_968_contrasts_holm_verdict_changes': holm_diff,
        'swapped_968_contrasts_margin_verdict_changes': margin_diff,
        'swapped_968_contrasts_max_delta_shift': max_delta_shift,
        'verdict_changes': int(verdict_changes),
    }
    with open(os.path.join(a.out, 'clean_export_summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, indent=2)
        fh.write('\n')

    print(
        f"CLEAN_EXPORT status={summary['status']} disjoint={all_disjoint} "
        f"units={total_units}/560 exact_f1={total_exact_f1}/{total_units} "
        f"pick_mism={total_pick_mismatches} edge_mism={total_edge_mismatches} "
        f"strict_diff={max_f1_diff_strict:.3e}/{max_auc_diff_strict:.3e} "
        f"all_diff={max_f1_diff_all:.3e}/{max_auc_diff_all:.3e} "
        f"verdict_changes={verdict_changes} (max_delta_shift={max_delta_shift:.3e})",
        flush=True,
    )
    if summary['status'] != 'REPRODUCED':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
