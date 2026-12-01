#!/usr/bin/env python
"""p5_aggregate.py -- joins the per-cell files of stage 1 and applies the gate of RUNBOOK.md (thresholds below are the
ones fixed there).  Writes gate_models.csv, gate_contrasts.csv, gate_geometry.csv, gate_grid.csv, gate_conformal.csv,
gate_edges.csv, gate_summary.csv and gate_status.json."""
import glob
import json
import os

import pandas as pd

import p5_lib as L

T1_AUC, T1_AURC_REL, T1_ECE = 0.03, 0.10, 0.010        # check 1
T2_CORR, T2_G = 0.80, 1.5                              # check 2
T3_AUC, T3_AURC_REL, T3_ECE = 0.015, 0.05, 0.005       # check 3


def cat(name):
    fs = sorted(glob.glob(os.path.join(L.HERE, 'cells', f'*_{name}.csv')))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def main():
    cells = [f'{k}_{t}_{e}' for k, t, e in L.cells()]
    done = [c for c in cells if os.path.exists(os.path.join(L.HERE, 'cells', f'{c}_done.json'))]
    dm, con, geo, grid, cf = (cat(n) for n in ('models', 'contrasts', 'geometry', 'grid', 'conformal'))
    for name, d in (('models', dm), ('contrasts', con), ('geometry', geo), ('grid', grid), ('conformal', cf)):
        d.to_csv(os.path.join(L.HERE, f'gate_{name}.csv'), index=False)
    rows = []
    for (kind, target, enc), cell in zip(L.cells(), cells):
        if cell not in done:
            continue
        m = dm[dm.cell == cell].set_index('arm')
        g = geo[(geo.cell == cell) & (geo.chosen == 1)].set_index('family')
        r = dict(cell=cell, kind=kind, target=target, encoder=enc)
        if kind == 'clf':
            ref = m.loc['lr_full_temp']
            cand = m[m.kind.isin(['nonlinear', 'density'])]
            r.update(reference='lr_full_temp', ref_auc=ref.val_auc, ref_ece=ref.ece, ref_aurc=ref.aurc,
                     best_auc_arm=cand.val_auc.idxmax(), best_auc=cand.val_auc.max(), c1_auc_gap=cand.val_auc.max() - ref.val_auc,
                     best_aurc_arm=cand.aurc.idxmin(), best_aurc=cand.aurc.min(), c1_aurc_rel_reduction=1 - cand.aurc.min() / ref.aurc,
                     best_ece_arm=cand.ece.idxmin(), best_ece=cand.ece.min(), c1_ece_reduction=ref.ece - cand.ece.min())
            r['check1'] = int(r['c1_auc_gap'] >= T1_AUC or r['c1_aurc_rel_reduction'] >= T1_AURC_REL or r['c1_ece_reduction'] >= T1_ECE)
        else:
            ref = m.loc['maha_full']
            cand = m[m.kind == 'density']
            r.update(reference='maha_full', ref_auc=ref.ood_auroc, best_auc_arm=cand.ood_auroc.idxmax(), best_auc=cand.ood_auroc.max(),
                     c1_auc_gap=cand.ood_auroc.max() - ref.ood_auroc)
            r['check1'] = int(r['c1_auc_gap'] >= T1_AUC)
        fam_pass = []
        for fam in L.FAMILIES:
            pre = 'qdmc' if kind == 'clf' else 'qsupport'
            a1, a0 = m.loc[f'{pre}_{fam}_ent1'], m.loc[f'{pre}_{fam}_ent0']
            col = 'val_auc' if kind == 'clf' else 'ood_auroc'
            r[f'{fam}_config'] = a1.config
            r[f'{fam}_auc'], r[f'{fam}_auc_no_entangler'] = a1[col], a0[col]
            r[f'{fam}_c3_auc_gain'] = a1[col] - a0[col]
            c3 = r[f'{fam}_c3_auc_gain'] >= T3_AUC
            if kind == 'clf':
                r[f'{fam}_ece'], r[f'{fam}_aurc'] = a1.ece, a1.aurc
                r[f'{fam}_c3_aurc_rel_reduction'] = 1 - a1.aurc / a0.aurc
                r[f'{fam}_c3_ece_reduction'] = a0.ece - a1.ece
                c3 = c3 or r[f'{fam}_c3_aurc_rel_reduction'] >= T3_AURC_REL or r[f'{fam}_c3_ece_reduction'] >= T3_ECE
            r[f'{fam}_corr'], r[f'{fam}_g_rbf_to_q'], r[f'{fam}_g_q_to_rbf'] = (g.loc[fam, 'corr_neglogk_sqdist'], g.loc[fam, 'g_rbf_to_q'],
                                                                              g.loc[fam, 'g_q_to_rbf'])
            c2 = bool(r[f'{fam}_corr'] < T2_CORR and r[f'{fam}_g_rbf_to_q'] >= T2_G)
            r[f'{fam}_check2'], r[f'{fam}_check3'] = int(c2), int(c3)
            fam_pass.append(c2 and c3)
        r['check2_any_circuit'] = int(any(r[f'{f}_check2'] for f in L.FAMILIES))
        r['check3_any_circuit'] = int(any(r[f'{f}_check3'] for f in L.FAMILIES))
        r['cell_passes'] = int(bool(r['check1']) and any(fam_pass))
        rows.append(r)
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(L.HERE, 'gate_summary.csv'), index=False)
    # shares of picks on a grid edge and of capped SVM fits, quantum against classical
    e = dm[dm.n_configs > 1].copy()
    e['group'] = e.kind.map(lambda k: 'quantum' if k.startswith('quantum') else 'classical')
    e = e[e.arm != 'lr_full_temp']
    agg = {'arms': ('arm', 'size'), 'share_on_grid_edge': ('on_grid_edge', 'mean')}
    if 'capped_share' in e:
        agg['mean_capped_share'] = ('capped_share', 'mean')
    e.assign(cell_kind=e.cell.str.split('_').str[0]).groupby(['cell_kind', 'group']).agg(**agg).reset_index().to_csv(
        os.path.join(L.HERE, 'gate_edges.csv'), index=False)
    st = {'cells_expected': len(cells), 'cells_done': len(done), 'cells_passing': int(s.cell_passes.sum()) if len(s) else 0,
          'check1_passing': int(s.check1.sum()) if len(s) else 0, 'check2_passing': int(s.check2_any_circuit.sum()) if len(s) else 0,
          'check3_passing': int(s.check3_any_circuit.sum()) if len(s) else 0,
          'passing_cells': list(s[s.cell_passes == 1].cell) if len(s) else [],
          'status': ('INCOMPLETE' if len(done) < len(cells) else ('GATE PASSED' if s.cell_passes.sum() else 'SCREENED OUT'))}
    json.dump(st, open(os.path.join(L.HERE, 'gate_status.json'), 'w'), indent=1)
    print(json.dumps(st), flush=True)


if __name__ == '__main__':
    main()
