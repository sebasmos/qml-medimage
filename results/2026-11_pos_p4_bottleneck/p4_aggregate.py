#!/usr/bin/env python
"""p4_aggregate.py -- reads parts/*.csv and the per-row validation scores under PRIV, applies the gate of RUNBOOK.md and writes
gate_models.csv, gate_summary.csv, gate_contrasts.csv, gate_edges.csv and gate_status.json.  Aggregates only."""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import p4_lib as L

GAP_MIN, CORR_MAX, G_MIN, ENT_MIN = 0.03, 0.80, 1.5, 0.015
N_BOOT = 1000
NONLIN = ['rbf_full', 'poly_p32', 'hgb_p32', 'mlp_full']
CLASSICAL = ['lr_full'] + NONLIN + ['dkl_rbf', 'dkl_mlp', 'pls_rbf']
CONTRASTS = [('q_conn', 'q_noent'), ('q_conn', 'dkl_rbf'), ('q_conn', 'dkl_mlp'), ('q_conn', 'lr_full'), ('q_conn', 'q_1rdm'),
             ('q_conn', 'q_conn_pls'), ('q_conn_pls', 'pls_rbf'), ('dkl_rbf', 'pls_rbf'), ('dkl_rbf', 'lr_full')]


def auc(y, s):
    r = rankdata(s)
    n1 = int(y.sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * (len(y) - n1)))


def boot(y, sa, sb, seed):
    """90 percent interval of the mean over draws of AUC(a) - AUC(b); validation cases and controls resampled separately,
    the same resample for every draw (the draws share the validation rows)."""
    rng = np.random.RandomState(seed)
    i1, i0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    out = np.empty(N_BOOT)
    for r in range(N_BOOT):
        i = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]
        out[r] = np.mean([auc(y[i], a[i]) - auc(y[i], b[i]) for a, b in zip(sa, sb)])
    return float(np.percentile(out, 5)), float(np.percentile(out, 95))


def main():
    files = sorted(glob.glob(os.path.join(L.HERE, 'parts', '*.csv')))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[df.smoke == 0]
    df.to_csv(os.path.join(L.HERE, 'gate_models.csv'), index=False)
    cc = pd.read_csv(os.path.join(L.HERE, 'cohort_counts.csv'))
    expected = 2 * int(cc.included.sum()) * len(L.NS) * L.N_DRAWS
    units = df.groupby(['encoder', 'finding', 'n_train', 'draw']).ngroups
    summ, cons = [], []
    for ci, ((enc, f, n), g) in enumerate(df.groupby(['encoder', 'finding', 'n_train'], sort=True)):
        draws = sorted(g.draw.unique())
        m = g.groupby('arm').val_auc.mean()
        co = np.load(f'{L.PRIV}/cohort_{L.slug(f)}.npz')
        y = co['yva']
        sc = [np.load(f'{L.PRIV}/scores/{enc}__{L.slug(f)}__n{n}_d{d}.npz') for d in draws]
        ci90 = lambda a, b: boot(y, [s[a] for s in sc], [s[b] for s in sc], L.SEED + ci)
        best_nl = max(NONLIN, key=lambda a: m[a])
        best_cl = max(CLASSICAL, key=lambda a: m[a])
        qg = g[g.arm == 'q_conn']
        r = {'encoder': enc, 'finding': f, 'n_train': n, 'draws': len(draws)}
        r.update({f'auc_{a}': float(m[a]) for a in m.index})
        r['best_nonlinear'] = best_nl
        r['check1_gap'] = float(m[best_nl] - m['lr_full'])
        r['check1_lo90'], r['check1_hi90'] = ci90(best_nl, 'lr_full')
        r['check1_pass'] = int(r['check1_gap'] >= GAP_MIN)
        r['check2_corr'] = float(qg.corr_neglogk_sqdist.mean())
        r['check2_g_rbf_to_q'] = float(qg.g_rbf_to_q.mean())
        r['check2_g_q_to_rbf'] = float(qg.g_q_to_rbf.mean())
        r['check2_kta_q_conn'] = float(qg.kta.mean())
        r['check2_pass'] = int(r['check2_corr'] < CORR_MAX and r['check2_g_rbf_to_q'] >= G_MIN)
        r['check3_gap'] = float(m['q_conn'] - m['q_noent'])
        r['check3_lo90'], r['check3_hi90'] = ci90('q_conn', 'q_noent')
        r['check3_pass'] = int(r['check3_gap'] >= ENT_MIN)
        r['cell_pass'] = int(r['check1_pass'] and r['check2_pass'] and r['check3_pass'])
        r['best_classical'] = best_cl
        r['q_conn_minus_best_classical'] = float(m['q_conn'] - m[best_cl])
        r['q_conn_minus_best_classical_lo90'], r['q_conn_minus_best_classical_hi90'] = ci90('q_conn', best_cl)
        r['share_q_conn_picks_trained'] = float((qg.pick_steps > 0).mean())
        summ.append(r)
        for a, b in CONTRASTS:
            lo, hi = ci90(a, b)
            dd = [float(g[(g.arm == a) & (g.draw == d)].val_auc.iloc[0] - g[(g.arm == b) & (g.draw == d)].val_auc.iloc[0]) for d in draws]
            cons.append({'encoder': enc, 'finding': f, 'n_train': n, 'contrast': f'{a} minus {b}', 'mean': float(np.mean(dd)),
                         'lo90': lo, 'hi90': hi, 'draws_above_0': int(sum(x > 0 for x in dd)), 'draws': len(dd),
                         'reading': 'above 0' if lo > 0 else ('below 0' if hi < 0 else 'contains 0')})
        print(f'{enc} {f} n={n}: pass {r["cell_pass"]}', flush=True)
    S = pd.DataFrame(summ)
    S.to_csv(os.path.join(L.HERE, 'gate_summary.csv'), index=False)
    C = pd.DataFrame(cons)
    C.to_csv(os.path.join(L.HERE, 'gate_contrasts.csv'), index=False)
    ed = df.groupby(['n_train', 'arm']).agg(units=('val_auc', 'size'), share_pick_on_edge=('pick_on_edge', 'mean'),
                                             share_pick_capped=('pick_capped', 'mean'), cv_fits=('cv_fits', 'sum'),
                                             cv_fits_capped=('cv_fits_capped', 'sum'), mean_val_auc=('val_auc', 'mean'),
                                             mean_inner_auc=('inner_auc', 'mean')).reset_index()
    for ax in ('edge_C', 'edge_mult', 'edge_gamma'):
        if ax in df:
            for side in ('low', 'high'):
                ed = ed.merge(df.assign(v=(df[ax] == side).astype(float)).groupby(['n_train', 'arm']).v.mean().rename(f'share_{ax}_{side}').reset_index(),
                              on=['n_train', 'arm'])
    ed.to_csv(os.path.join(L.HERE, 'gate_edges.csv'), index=False)
    cq = C[C.contrast.isin(['q_conn minus dkl_rbf', 'q_conn minus lr_full', 'q_conn minus q_noent', 'q_conn_pls minus pls_rbf'])]
    st = {'cells': int(len(S)), 'units_found': int(units), 'units_expected': int(expected), 'complete': bool(units == expected),
          'check1_pass': int(S.check1_pass.sum()), 'check2_pass': int(S.check2_pass.sum()), 'check3_pass': int(S.check3_pass.sum()),
          'cells_passing': int(S.cell_pass.sum()),
          'status': 'GATE PASSED' if S.cell_pass.sum() else 'SCREENED OUT',
          'check1_gap_max': float(S.check1_gap.max()), 'check1_gap_mean': float(S.check1_gap.mean()),
          'check2_corr_min': float(S.check2_corr.min()), 'check2_corr_mean': float(S.check2_corr.mean()),
          'check2_g_max': float(S.check2_g_rbf_to_q.max()), 'check2_g_mean': float(S.check2_g_rbf_to_q.mean()),
          'check3_gap_max': float(S.check3_gap.max()), 'check3_gap_mean': float(S.check3_gap.mean()),
          'q_conn_minus_best_classical_max': float(S.q_conn_minus_best_classical.max()),
          'q_conn_minus_best_classical_mean': float(S.q_conn_minus_best_classical.mean()),
          'readings': {c: {k: int(v) for k, v in x.reading.value_counts().items()} | {'mean': float(x['mean'].mean())}
                       for c, x in cq.groupby('contrast')},
          'mean_auc_by_n_and_arm': {str(n): {a: round(float(v), 4) for a, v in x.groupby('arm').val_auc.mean().items()}
                                    for n, x in df.groupby('n_train')}}
    json.dump(st, open(os.path.join(L.HERE, 'gate_status.json'), 'w'), indent=1)
    print(json.dumps(st, indent=1))


if __name__ == '__main__':
    main()
