#!/usr/bin/env python3
"""Follow-up aggregates for S6b and S6 (infrastructure note of 14 Nov 2026; no reported file is changed).

  tuning_subset_pathology.csv   The worker (../S6/s6_run.py) tunes every model on the first min(N, 4000)
                                training rows. DeepCore with balance=True returns a selection ordered by the
                                selection label (class 0 block, then class 1). This file gives, per selection
                                encoder (S6: RAD-DINO, S6b: MedSigLIP v2), method and N, the share of studies
                                with a pathology finding (the selection label) among the rows used for tuning
                                and in the whole selection, over the five selection seeds; the same for the
                                random arm; and the mean pairwise share of rows that two selection seeds have in
                                common. Reads the selection files and the label file on the cluster disk (outside
                                git); writes shares and counts only.
  followup_facts.csv            Single numbers derived from the tracked files gaps_s6b.csv and all_results.csv:
                                cells whose 90 percent interval excludes zero and their sign, mean change by
                                method, level change by method and size, per-seed range of the gap, and how often
                                each tuned kernel selects the lowest bandwidth of its grid.

    ~/.conda/envs/qml-medimage/bin/python results/2026-11_method_larger_n/S6b_medsiglip/s6b_followup.py

The fixed reading of RUNBOOK_S6b.md is not touched; none of the numbers written here enters it.
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.expanduser('~/orcd/pool/s5_scale')
N_TUNE_MAX = 4000                                   # s6_run.py
BETA_GRID = [0.25, 0.5, 1.0, 2.0]                   # s6_run.py
GAMMA_FACTORS = [0.1, 0.3, 1, 3, 10]                # s6_run.py
NS = [2000, 2370, 8000, 16000]
DRAWS = range(5)


def main():
    pth = np.load(f'{WORK}/labels.npz')['path'].astype(float)
    trp = np.load(f'{WORK}/split.npz')['train_pool']
    rows = []
    for enc_name, folder in (('rad-dino (S6)', 's6'), ('medsiglip-v2 (S6b)', 's6b')):
        for method in ('GradMatch', 'Uncertainty'):
            for N in NS:
                sel = [np.load(f'{WORK}/{folder}/sel_{method}_N{N}_d{d}.npy') for d in DRAWS]
                nt = min(N, N_TUNE_MAX)
                tune = [float(pth[s[:nt]].mean()) for s in sel]
                full = [float(pth[s].mean()) for s in sel]
                pair = [len(np.intersect1d(a, b)) / len(a) for a, b in itertools.combinations(sel, 2)]
                rows.append(dict(selection_encoder=enc_name, arm=method, N=N, selection_seeds=len(sel), n_tune=nt,
                                 pathology_share_tuning_rows_mean=np.mean(tune), pathology_share_tuning_rows_min=min(tune),
                                 pathology_share_tuning_rows_max=max(tune), pathology_share_selection_mean=np.mean(full),
                                 pairwise_share_between_seeds_mean=np.mean(pair), pairwise_share_between_seeds_min=min(pair),
                                 pairwise_share_between_seeds_max=max(pair)))
    for N in NS:                                    # random arm: the rule of s6_run.py (and of the S5 arm it reuses)
        sel = [np.random.RandomState(1000 + d).permutation(trp)[:N] for d in DRAWS]
        nt = min(N, N_TUNE_MAX)
        tune = [float(pth[s[:nt]].mean()) for s in sel]
        full = [float(pth[s].mean()) for s in sel]
        pair = [len(np.intersect1d(a, b)) / len(a) for a, b in itertools.combinations(sel, 2)]
        rows.append(dict(selection_encoder='none', arm='random', N=N, selection_seeds=len(sel), n_tune=nt,
                         pathology_share_tuning_rows_mean=np.mean(tune), pathology_share_tuning_rows_min=min(tune),
                         pathology_share_tuning_rows_max=max(tune), pathology_share_selection_mean=np.mean(full),
                         pairwise_share_between_seeds_mean=np.mean(pair), pairwise_share_between_seeds_min=min(pair),
                         pairwise_share_between_seeds_max=max(pair)))
    T = pd.DataFrame(rows)
    T.to_csv(f'{HERE}/tuning_subset_pathology.csv', index=False, float_format='%.6g')

    G = pd.read_csv(f'{HERE}/gaps_s6b.csv')
    R = pd.read_csv(f'{HERE}/all_results.csv')
    F = []

    def fact(key, value, note):
        F.append(dict(key=key, value=value, note=note))

    assert len(G) == 48
    ex = G[(G.ci90_low > 0) | (G.ci90_high < 0)]
    fact('cells', len(G), 'cells (method, N, encoder, q)')
    fact('cells_interval_excludes_zero', len(ex), 'cells whose 90 percent interval of the change excludes zero')
    fact('cells_interval_excludes_zero_negative', int((ex['diff'] < 0).sum()), 'of these, change negative (against the quantum kernel)')
    fact('cells_interval_excludes_zero_positive', int((ex['diff'] > 0).sum()), 'of these, change positive')
    for m, name in (('gm_msel', 'gradmatch'), ('un_msel', 'uncertainty')):
        e = ex[ex.method == m]
        fact(f'cells_interval_excludes_zero_negative_{name}', int((e['diff'] < 0).sum()), 'negative, this method')
        fact(f'cells_interval_excludes_zero_positive_{name}', int((e['diff'] > 0).sum()), 'positive, this method')
        fact(f'mean_change_{name}', float(G[G.method == m]['diff'].mean()), 'mean change over the 24 cells of this method')
        fact(f'sizes_with_negative_mean_change_{name}', int((G[G.method == m].groupby('N')['diff'].mean() < 0).sum()), 'sizes of 4 with a negative mean change')
    fact('mean_change', float(G['diff'].mean()), 'mean change over the 48 cells')
    fact('max_abs_change', float(G['diff'].abs().max()), 'largest absolute change over the 48 cells')
    small = G[G.N <= 2370]
    fact('cells_small_sizes', len(small), 'cells at 2,000 and 2,370 rows (tuned on all selected rows)')
    fact('cells_small_sizes_matter', int(small.matters.astype(str).isin(['True', 'true', '1']).sum()), 'of these, cells that matter by the fixed rule')
    fact('max_abs_change_small_sizes', float(small['diff'].abs().max()), 'largest absolute change at 2,000 and 2,370 rows')
    G = G.assign(dq=G.auc_quantum_coreset - G.auc_quantum_random, dr=G.auc_rbf_coreset - G.auc_rbf_random)
    fact('level_change_quantum_mean', float(G.dq.mean()), 'mean test AUC of the quantum kernel SVM, coreset minus random, 48 cells')
    fact('level_change_rbf_mean', float(G.dr.mean()), 'the same for the tuned RBF SVM')
    by = G.groupby(['method', 'N']).dq.mean()
    fact('level_change_quantum_by_method_size_min', float(by.min()), 'largest drop over the 8 (method, N) means: ' + ' '.join(map(str, by.idxmin())))
    fact('level_change_quantum_by_method_size_max', float(by.max()), 'smallest drop over the 8 (method, N) means: ' + ' '.join(map(str, by.idxmax())))
    bye = G.groupby(['method', 'encoder']).dq.mean()
    for (m, e), v in bye.items():
        fact(f'level_change_quantum_{m}_{e}', float(v), 'mean over the 12 cells of this method and downstream encoder')
    fact('gap_coreset_min_cell', float(G.gap_coreset.min()), 'smallest quantum minus tuned RBF difference on the selected rows, cell means')
    fact('gap_coreset_max_cell', float(G.gap_coreset.max()), 'largest')
    fact('gap_coreset_min_single_seed', float(G.gap_coreset_min_draw.min()), 'smallest over single selection seeds')
    fact('gap_coreset_max_single_seed', float(G.gap_coreset_max_draw.max()), 'largest over single selection seeds')
    S = R[R.arm.isin(['gm_msel', 'un_msel'])]
    q = S[S.method == 'quantum_tuned'].hyper.str.extract(r'beta=([^;]+)')[0].astype(float)
    r = S[S.method == 'rbf_tuned'].hyper.str.extract(r'gamma_factor=([^;]+)')[0].astype(float)
    assert len(q) == 240 and len(r) == 240
    fact('tasks', len(q), 'downstream tasks on the selected rows')
    fact('quantum_beta_at_lower_edge', int((q == BETA_GRID[0]).sum()), 'tasks whose tuned quantum kernel selects the smallest bandwidth of its grid (%s)' % BETA_GRID)
    fact('quantum_beta_at_upper_edge', int((q == BETA_GRID[-1]).sum()), 'tasks at the largest bandwidth')
    fact('rbf_gamma_at_lower_edge', int((r == GAMMA_FACTORS[0]).sum()), 'tasks whose tuned RBF kernel selects the smallest factor of its grid (%s)' % GAMMA_FACTORS)
    fact('rbf_gamma_at_upper_edge', int((r == GAMMA_FACTORS[-1]).sum()), 'tasks at the largest factor')
    cvq = S[S.method == 'quantum_tuned'].cv_auc.mean() - S[S.method == 'rbf_tuned'].cv_auc.mean()
    fact('inner_cv_auc_quantum_minus_rbf_mean', float(cvq), 'mean inner cross-validation AUC, tuned quantum minus tuned RBF, 240 tasks')
    big = T[(T.N >= 8000) & (T.arm != 'random')]
    fact('coreset_selections_large_sizes', int(big.selection_seeds.sum()), 'coreset selections at 8,000 and 16,000 rows, both selection encoders')
    fact('pathology_share_tuning_rows_large_sizes_max', float(big.pathology_share_tuning_rows_max.max()), 'largest share of studies with a pathology finding among the tuning rows of these selections')
    fact('pathology_share_selection_large_sizes_mean', float(big.pathology_share_selection_mean.mean()), 'mean share in the whole selection')
    fact('pathology_share_tuning_rows_random_large_sizes_mean', float(T[(T.N >= 8000) & (T.arm == 'random')].pathology_share_tuning_rows_mean.mean()), 'mean share among the tuning rows of the random arm at the same sizes')
    pd.DataFrame(F).to_csv(f'{HERE}/followup_facts.csv', index=False)
    print(T.to_string(index=False))
    print(pd.DataFrame(F).to_string(index=False))


if __name__ == '__main__':
    sys.exit(main())
