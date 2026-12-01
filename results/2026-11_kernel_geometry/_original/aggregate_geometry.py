#!/usr/bin/env python
"""
aggregate_geometry.py -- concatenate results/2026-11_kernel_geometry/parts/*.csv
(one set per (model, q) SLURM task) into the final CSVs and seed-aggregated summaries.

Outputs (in results/2026-11_kernel_geometry/):
  geometric_difference.csv, model_complexity.csv, learning_curves.csv, alignment.csv,
  label_variance_topk.csv                      -- per seed, all tasks concatenated
  geometric_difference_summary.csv             -- g mean/sd/min/max over seeds
  model_complexity_summary.csv                 -- s_K, s_simple mean/sd over seeds
  huang_check.csv / huang_check_summary.csv    -- g(C->Q), s_Q, s_C, s_C / (g^2 s_Q) per seed and mean
  learning_curves_summary.csv                  -- f1/accuracy/auc mean/sd over seeds x draws
  learning_curves_crossing.csv                 -- smallest N where a balanced classical SVM's mean F1 > balanced QSVM's
  alignment_summary.csv                        -- KTA mean/sd over seeds
  label_variance_k50.csv                       -- smallest k with v_k >= 0.5 (per seed, and on the mean curve)
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.expanduser('~/orcd/pool/code/QML-MedImage')
OUT = os.path.join(REPO, 'results/2026-11_kernel_geometry')
PARTS = os.path.join(OUT, 'parts')
Q_LIST = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
MODELS = ['medsiglip-448', 'rad-dino', 'vit-patch32-cls']
N_GRID = [50, 100, 200, 400, 800]


def cat(suffix):
    files = sorted(glob.glob(os.path.join(PARTS, f'*_{suffix}.csv')))
    if not files:
        sys.exit(f'no parts for {suffix}')
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df, len(files)


def agg(df, keys, cols):
    g = df.groupby(keys)
    out = g.size().rename('n').reset_index()
    for c in cols:
        s = g[c].agg(['mean', 'std', 'min', 'max']).reset_index()
        s.columns = keys + [f'{c}_mean', f'{c}_sd', f'{c}_min', f'{c}_max']
        out = out.merge(s, on=keys)
    return out


def main():
    gd, n_gd = cat('geometric_difference')
    mc, n_mc = cat('model_complexity')
    lc, n_lc = cat('learning_curves')
    al, n_al = cat('alignment')
    vk, n_vk = cat('label_variance_topk')
    print(f'parts: gd={n_gd} mc={n_mc} lc={n_lc} al={n_al} vk={n_vk} (33 expected)')
    pairs = gd[['model', 'q']].drop_duplicates()
    missing = [(m, q) for m in MODELS for q in Q_LIST if not ((pairs.model == m) & (pairs.q == q)).any()]
    print('missing (model, q):', missing or 'none')

    # ---------------- final per-seed CSVs
    gd = gd.sort_values(['model', 'q', 'seed', 'lambda_rel', 'direction', 'classical_kernel'])
    gd[['model', 'q', 'seed', 'lambda', 'lambda_rel', 'direction', 'classical_kernel', 'g', 'N', 'sqrtN']].to_csv(
        os.path.join(OUT, 'geometric_difference.csv'), index=False)
    mc = mc.sort_values(['model', 'q', 'seed', 'lambda_rel', 'kernel'])
    mc[['model', 'q', 'seed', 'lambda', 'lambda_rel', 'kernel', 's_K', 's_simple', 'N']].to_csv(
        os.path.join(OUT, 'model_complexity.csv'), index=False)
    lc['n_train_label'] = np.where(lc.n_train > 800, 'all', lc.n_train.astype(str))
    lc = lc.sort_values(['model', 'q', 'seed', 'n_train', 'draw', 'classifier'])
    lc.to_csv(os.path.join(OUT, 'learning_curves.csv'), index=False)
    al = al.sort_values(['model', 'q', 'seed', 'kernel'])
    al.to_csv(os.path.join(OUT, 'alignment.csv'), index=False)
    vk = vk.sort_values(['model', 'q', 'seed', 'kernel', 'k'])
    vk.to_csv(os.path.join(OUT, 'label_variance_topk.csv'), index=False)

    # ---------------- D summaries
    gds = agg(gd, ['model', 'q', 'lambda_rel', 'direction', 'classical_kernel'], ['g'])
    gds.to_csv(os.path.join(OUT, 'geometric_difference_summary.csv'), index=False)
    mcs = agg(mc, ['model', 'q', 'lambda_rel', 'kernel'], ['s_K', 's_simple'])
    mcs.to_csv(os.path.join(OUT, 'model_complexity_summary.csv'), index=False)

    # Huang check per seed: g(C->Q), s_Q, s_C, ratio s_C / (g^2 s_Q)
    g_cq = gd[gd.direction == 'C->Q'][['model', 'q', 'seed', 'lambda_rel', 'classical_kernel', 'g', 'N']]
    g_qc = gd[gd.direction == 'Q->C'][['model', 'q', 'seed', 'lambda_rel', 'classical_kernel', 'g']].rename(
        columns={'g': 'g_reverse'})
    sq = mc[mc.kernel == 'quantum'][['model', 'q', 'seed', 'lambda_rel', 's_K', 's_simple']].rename(
        columns={'s_K': 's_Q', 's_simple': 's_Q_simple'})
    sc = mc[mc.kernel != 'quantum'][['model', 'q', 'seed', 'lambda_rel', 'kernel', 's_K', 's_simple']].rename(
        columns={'kernel': 'classical_kernel', 's_K': 's_C', 's_simple': 's_C_simple'})
    hc = g_cq.merge(g_qc, on=['model', 'q', 'seed', 'lambda_rel', 'classical_kernel'])
    hc = hc.merge(sq, on=['model', 'q', 'seed', 'lambda_rel']).merge(
        sc, on=['model', 'q', 'seed', 'lambda_rel', 'classical_kernel'])
    hc['ratio'] = hc.s_C / (hc.g ** 2 * hc.s_Q)
    hc['ratio_simple'] = hc.s_C_simple / (hc.g ** 2 * hc.s_Q_simple)
    hc['g_over_sqrtN'] = hc.g / np.sqrt(hc.N)
    hc = hc.sort_values(['model', 'q', 'seed', 'lambda_rel', 'classical_kernel'])
    hc.to_csv(os.path.join(OUT, 'huang_check.csv'), index=False)
    hcs = agg(hc, ['model', 'q', 'lambda_rel', 'classical_kernel'],
              ['g', 'g_reverse', 's_Q', 's_C', 'ratio', 'ratio_simple'])
    hcs.to_csv(os.path.join(OUT, 'huang_check_summary.csv'), index=False)

    # ---------------- E summaries
    lcs = agg(lc, ['model', 'q', 'n_train_label', 'classifier'], ['f1', 'accuracy', 'auc'])
    lcs['n_order'] = lcs.n_train_label.map({str(n): n for n in N_GRID} | {'all': 10 ** 6})
    lcs = lcs.sort_values(['model', 'q', 'n_order', 'classifier']).drop(columns='n_order')
    lcs.to_csv(os.path.join(OUT, 'learning_curves_summary.csv'), index=False)

    rows = []
    order = [str(n) for n in N_GRID] + ['all']
    for (m, q), sub in lcs.groupby(['model', 'q']):
        piv = sub.pivot(index='n_train_label', columns='classifier', values='f1_mean').reindex(order)
        leads = [n for n in order if piv.loc[n, 'qsvm_bal'] > max(piv.loc[n, 'linear_bal'], piv.loc[n, 'rbf_bal'])]
        for c in ['linear_bal', 'rbf_bal']:
            cross = next((n for n in order if piv.loc[n, c] > piv.loc[n, 'qsvm_bal']), None)
            rows.append({'model': m, 'q': q, 'classical': c, 'crossing_n': cross if cross else 'never',
                         'f1_classical_at_cross': piv.loc[cross, c] if cross else np.nan,
                         'f1_qsvm_bal_at_cross': piv.loc[cross, 'qsvm_bal'] if cross else np.nan,
                         'qsvm_bal_leads_both_at': ';'.join(leads) or 'never',
                         'f1_qsvm_bal_50': piv.loc['50', 'qsvm_bal'], 'f1_classical_50': piv.loc['50', c],
                         'f1_qsvm_bal_all': piv.loc['all', 'qsvm_bal'], 'f1_classical_all': piv.loc['all', c]})
    lcc = pd.DataFrame(rows)
    lcc.to_csv(os.path.join(OUT, 'learning_curves_crossing.csv'), index=False)

    # ---------------- F summaries
    als = agg(al, ['model', 'q', 'kernel'], ['kta'])
    als.to_csv(os.path.join(OUT, 'alignment_summary.csv'), index=False)

    def k50(s):  # s: Series indexed by k (sorted), values v_k
        hit = s[s >= 0.5]
        return int(hit.index.min()) if len(hit) else np.nan
    per_seed = (vk.set_index('k').groupby(['model', 'q', 'seed', 'kernel'])['v_k'].apply(k50)
                .rename('k50').reset_index())
    k50s = agg(per_seed, ['model', 'q', 'kernel'], ['k50'])
    k50s['n_seeds_reaching_0.5_within_50'] = per_seed.groupby(['model', 'q', 'kernel'])['k50'].apply(
        lambda s: int(s.notna().sum())).values
    mean_curve = vk.groupby(['model', 'q', 'kernel', 'k'])['v_k'].mean().reset_index()
    k50_mean = (mean_curve.set_index('k').groupby(['model', 'q', 'kernel'])['v_k'].apply(k50)
                .rename('k50_of_mean_curve').reset_index())
    v_at = mean_curve[mean_curve.k.isin([1, 5, 10, 20, 50])].pivot_table(
        index=['model', 'q', 'kernel'], columns='k', values='v_k').reset_index()
    v_at.columns = ['model', 'q', 'kernel'] + [f'v{k}_mean' for k in [1, 5, 10, 20, 50]]
    k50s = k50s.merge(k50_mean, on=['model', 'q', 'kernel']).merge(v_at, on=['model', 'q', 'kernel'])
    k50s.to_csv(os.path.join(OUT, 'label_variance_k50.csv'), index=False)

    # ---------------- printed headline tables
    pd.set_option('display.width', 250, 'display.max_rows', 500, 'display.max_columns', 40)
    print('\n== D: g (C->Q) and g (Q->C), lambda = 1e-2 N, mean over seeds ==')
    t = hcs[hcs.lambda_rel == 1e-2].pivot_table(index=['model', 'q'], columns='classical_kernel',
                                                values=['g_mean', 'g_sd', 'g_reverse_mean']).round(3)
    print(t.to_string())
    top = hcs[hcs.lambda_rel == 1e-2].sort_values('g_mean', ascending=False).head(5)
    print('\nlargest mean g(C->Q) at 1e-2:\n', top[['model', 'q', 'classical_kernel', 'g_mean', 'g_sd', 'g_max']].to_string(index=False))
    print('\n== D: s_Q, s_C, ratio s_C/(g^2 s_Q), lambda = 1e-2 N, mean over seeds ==')
    t = hcs[hcs.lambda_rel == 1e-2].pivot_table(index=['model', 'q'], columns='classical_kernel',
                                                values=['s_Q_mean', 's_C_mean', 'ratio_mean']).round(4)
    print(t.to_string())
    print('\n== D: g by lambda (C->Q, mean over seeds and q) ==')
    print(hcs.groupby(['lambda_rel', 'classical_kernel'])[['g_mean', 'g_reverse_mean']].mean().round(3).to_string())

    print('\n== E: mean F1 per classifier, q in {4, 6, 11, 16} ==')
    sel = lcs[lcs.q.isin([4, 6, 11, 16])]
    t = sel.pivot_table(index=['model', 'q', 'n_train_label'], columns='classifier', values='f1_mean').round(3)
    t = t.reindex(pd.MultiIndex.from_product([MODELS, [4, 6, 11, 16], order], names=['model', 'q', 'n_train_label']))
    print(t.to_string())
    print('\n== E: crossing N ==')
    print(lcc.round(3).to_string(index=False))

    print('\n== F: KTA mean (sd) per model, q, kernel ==')
    t = als.pivot_table(index=['model', 'q'], columns='kernel', values=['kta_mean', 'kta_sd']).round(4)
    print(t.to_string())
    print('\n== F: k at which v_k reaches 0.5 (q = 11) ==')
    print(k50s[k50s.q == 11].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
