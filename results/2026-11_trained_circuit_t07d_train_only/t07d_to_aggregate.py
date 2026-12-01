#!/usr/bin/env python
"""
t07d_to_aggregate.py -- Stage A and Stage B aggregation plus TO vs T comparison and dual
16-cell / strict 14-cell T07c-gated reporting (RUNBOOK Amendment 2) for
results/2026-11_trained_circuit_t07d_train_only (GAP-4b, post hoc).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
REPO = os.path.dirname(RES)
T7D = os.path.join(RES, '2026-11_trained_circuit_t07d')
T7C_TO = os.path.join(RES, '2026-11_trained_circuit_t07c_train_only')
HK = os.path.join(RES, '2026-11_method_hybrid_kernels_pqk')

os.environ.setdefault('T07D_ROOT', HERE)
os.environ.setdefault('T07D_PRIV', os.path.join(REPO, 'work', 't07d_to_private'))
os.environ.setdefault('T07D_T7C_PARTS', os.path.join(T7C_TO, 'parts_stage2'))

for p in (REPO, HK, T7D):
    if p not in sys.path:
        sys.path.insert(0, p)

import aggregate_t07d as AD  # noqa: E402

B_TO = AD.A.load(os.path.join(HK, 'parts_m22b'))
AD.A.B = B_TO


def picks_table_to(N, methods):
    P = []
    for me in methods:
        for q in AD.QS:
            ds = [d for (m, qq, s, d) in AD.details(N, me) if qq == q]
            if not ds:
                continue
            n = len(ds)
            cs = [d['c'] for d in ds]
            row = dict(
                method=me.replace('D:', ''),
                q=q,
                runs=n,
                share_scale_smallest=sum(c == AD.C_MIN for c in cs) / n,
                share_scale_largest=sum(c == AD.C_MAX for c in cs) / n,
                scale_counts=' '.join(f'{c:g}:{cs.count(c)}' for c in sorted(set(cs), reverse=True)),
            )
            if 'mult' in ds[0]:
                ms = [d['mult'] for d in ds]
                row.update(
                    share_mult_smallest=sum(x == AD.M_MIN for x in ms) / n,
                    share_mult_largest=sum(x == AD.M_MAX for x in ms) / n,
                    mult_counts=' '.join(f'{x:g}:{ms.count(x)}' for x in sorted(set(ms))),
                    share_any_edge=sum((d['c'] in (AD.C_MIN, AD.C_MAX)) or (d['mult'] in (AD.M_MIN, AD.M_MAX)) for d in ds) / n,
                )
            else:
                row.update(share_any_edge=sum(c in (AD.C_MIN, AD.C_MAX) for c in cs) / n)
            P.append(row)
    Bd = AD.A.load(os.path.join(HK, 'parts_m22b'), detail=True)
    Bd = Bd[(Bd.method == 'rbf_cv') & Bd.seed.isin(AD.SEEDS) & Bd.model.isin(AD.ENC)].drop_duplicates(['model', 'q', 'seed'])
    for q in AD.QS:
        ks = []
        for x in Bd[Bd.q == q].detail:
            if isinstance(x, str) and x:
                d = json.loads(x)
                ks.append(max(d, key=d.get))
        if ks:
            n = len(ks)
            P.append(dict(
                method='rbf_cv (stored TO reference)',
                q=q,
                runs=n,
                share_scale_smallest=ks.count('rbf_g1/256') / n,
                share_scale_largest=ks.count('rbf_g16') / n,
                scale_counts=' '.join(f'{k.replace("rbf_g", "")}:{ks.count(k)}' for k in sorted(set(ks))),
                share_any_edge=(ks.count('rbf_g1/256') + ks.count('rbf_g16')) / n,
            ))
    return pd.DataFrame(P)


AD.picks_table = picks_table_to


def build_14cell_subset(W_to):
    """Amendment 2: strict 14-cell T07c-gated subset (fid q in {4,8,12} 6-cell Holm; pqk q in {4,8,12,64} 8-cell Holm)."""
    A = AD.A
    passed = {'fid': [4, 8, 12], 'pqk': [4, 8, 12, 64]}
    tabs = []
    for stage, pairs in [
        ('A', [('T200w', 'Uw'), ('T200w', 'rbf_cv')]),
        ('B', [('T800w', 'Uw'), ('T800w', 'rbf_cv')]),
    ]:
        for fa, fb in pairs:
            for k in AD.KERNELS:
                a_col = f'D:{k}{fa}'
                b_col = 'rbf_cv' if fb == 'rbf_cv' else f'D:{k}{fb}'
                cn = f'{k}{fa} minus {fb if fb == "rbf_cv" else k + fb}'
                t = A.contrast_tab(W_to, {cn: A.diff(a_col, b_col)}, {f'q{q}': [q] for q in passed[k]})
                t.insert(0, 'stage', stage)
                tabs.append(t)
    sub = pd.concat(tabs, ignore_index=True)
    sub.to_csv(AD.out('t07d_14cell_subset.csv'), index=False)
    print('wrote', AD.out('t07d_14cell_subset.csv'))
    return sub


def build_to_vs_t():
    A = AD.A
    NA_to, NB_to = AD.load('A'), AD.load('B')
    N_to = pd.concat([NA_to, NB_to], ignore_index=True)
    W_to = A.wide(B_TO, N_to)

    sub14 = build_14cell_subset(W_to)

    B_t = A.load(os.path.join(HK, 'parts_b'))
    NA_t = A.load(os.path.join(T7D, 'parts_stageA'), 'D:')
    NB_t = A.load(os.path.join(T7D, 'parts_stageB'), 'D:')
    N_t = pd.concat([NA_t, NB_t], ignore_index=True)
    N_t = N_t[N_t.seed.isin(AD.SEEDS) & N_t.q.isin(AD.QS) & N_t.model.isin(AD.ENC)].drop_duplicates(['model', 'q', 'seed', 'method'])
    W_t = A.wide(B_t, N_t)

    def col_name(x):
        return x if x in ('rbf_cv', 'fid_cv', 'pqk_cv') else ('D:' + x)

    prim_A = {'fidT200w minus fidUw', 'pqkT200w minus pqkUw', 'fidT200w minus rbf_cv', 'pqkT200w minus rbf_cv'}
    prim_B = {'fidT800w minus fidUw', 'pqkT800w minus pqkUw', 'fidT800w minus rbf_cv', 'pqkT800w minus rbf_cv'}

    rows = []
    for stage, fname, prim_set in [
        ('A', 't07d_A_cells.csv', prim_A),
        ('B', 't07d_B_cells.csv', prim_B),
    ]:
        df_to = pd.read_csv(AD.out(fname))
        df_t = pd.read_csv(os.path.join(T7D, fname))
        for rt in df_t.itertuples():
            rto = df_to[(df_to.contrast == rt.contrast) & (df_to.model == rt.model) & (df_to.cell == rt.cell)]
            assert len(rto) == 1, f'Missing TO row {stage} {rt.contrast} {rt.model} {rt.cell}'
            rto = rto.iloc[0]
            q_int = int(rt.cell[1:])
            a_lbl, b_lbl = rt.contrast.split(' minus ')
            ac, bc = col_name(a_lbl), col_name(b_lbl)
            s_to = (W_to.loc[(rt.model, q_int)][ac] - W_to.loc[(rt.model, q_int)][bc]).dropna().sort_index()
            s_t = (W_t.loc[(rt.model, q_int)][ac] - W_t.loc[(rt.model, q_int)][bc]).dropna().sort_index()
            s_diff = (s_to - s_t).dropna()
            cls16_to = '' if pd.isna(rto['cls16']) else str(rto['cls16'])
            cls16_t = '' if pd.isna(rt.cls16) else str(rt.cls16)
            rows.append(dict(
                stage=stage,
                contrast=rt.contrast,
                is_primary=bool(rt.contrast in prim_set),
                model=rt.model,
                cell=rt.cell,
                n=int(rto['n']),
                mean_TO=float(rto['mean']),
                lo_TO=float(rto['lo']),
                hi_TO=float(rto['hi']),
                p_TO=float(rto['p']),
                p_holm_TO=float(rto['p_holm']),
                cls_TO=str(rto['cls']),
                cls16_TO=cls16_to,
                min_seed_TO=float(s_to.min()),
                max_seed_TO=float(s_to.max()),
                mean_T=float(rt.mean),
                lo_T=float(rt.lo),
                hi_T=float(rt.hi),
                p_T=float(rt.p),
                p_holm_T=float(rt.p_holm),
                cls_T=str(rt.cls),
                cls16_T=cls16_t,
                min_seed_T=float(s_t.min()),
                max_seed_T=float(s_t.max()),
                diff_TO_minus_T=float(rto['mean']) - float(rt.mean),
                min_seed_diff=float(s_diff.min()),
                max_seed_diff=float(s_diff.max()),
                verdict='SAME' if str(rto['cls']) == str(rt.cls) else 'CHANGED',
                verdict_16='SAME' if cls16_to == cls16_t else 'CHANGED',
            ))
    CMP = pd.DataFrame(rows)
    assert len(CMP) == 176, f'Expected 176 rows in t07d_to_vs_t.csv, got {len(CMP)}'
    CMP.to_csv(AD.out('t07d_to_vs_t.csv'), index=False)
    print('wrote', AD.out('t07d_to_vs_t.csv'))

    tr_to = pd.read_csv(AD.out('t07d_B_training.csv'))
    tr_t = pd.read_csv(os.path.join(T7D, 't07d_B_training.csv'))
    tm = tr_to.merge(tr_t, on=['kernel', 'q'], suffixes=('_TO', '_T'))
    tm['converged_verdict'] = np.where(tm['converged_TO'] == tm['converged_T'], 'SAME', 'CHANGED')
    tm['transfer_verdict'] = np.where(tm['transfer_TO'] == tm['transfer_T'], 'SAME', 'CHANGED')
    tm['moved_verdict'] = np.where(tm['moved_TO'] == tm['moved_T'], 'SAME', 'CHANGED')
    tm.to_csv(AD.out('t07d_training_to_vs_t.csv'), index=False)
    print('wrote', AD.out('t07d_training_to_vs_t.csv'))

    va = pd.read_csv(AD.out('t07d_A_validity.csv'))
    ar = pd.read_csv(AD.out('t07d_A_artefact.csv'))
    art_to = 'grid_artefact' if ar['within_margin'].all() else 'not_grid_artefact' if (~ar['within_margin']).all() else 'mixed'
    art_verdict = 'SAME' if art_to == 'not_grid_artefact' else 'CHANGED'

    dfA = pd.read_csv(AD.out('t07d_A_cells.csv'))
    dfB = pd.read_csv(AD.out('t07d_B_cells.csv'))

    def cnt(df, names):
        s = df[df.contrast.isin(names)]
        return {c: int((s.cls == c).sum()) for c in ('ahead', 'tied', 'behind')}

    au_to = cnt(dfA, ['fidT200w minus fidUw', 'pqkT200w minus pqkUw'])
    ar_to = cnt(dfA, ['fidT200w minus rbf_cv', 'pqkT200w minus rbf_cv'])
    bu_to = cnt(dfB, ['fidT800w minus fidUw', 'pqkT800w minus pqkUw'])
    br_to = cnt(dfB, ['fidT800w minus rbf_cv', 'pqkT800w minus rbf_cv'])

    # Strict 14-cell T07c-gated subset counts (Amendment 2)
    au14 = cnt(sub14[sub14.stage == 'A'], ['fidT200w minus fidUw', 'pqkT200w minus pqkUw'])
    ar14 = cnt(sub14[sub14.stage == 'A'], ['fidT200w minus rbf_cv', 'pqkT200w minus rbf_cv'])
    bu14 = cnt(sub14[sub14.stage == 'B'], ['fidT800w minus fidUw', 'pqkT800w minus pqkUw'])
    br14 = cnt(sub14[sub14.stage == 'B'], ['fidT800w minus rbf_cv', 'pqkT800w minus rbf_cv'])

    gains = any(
        len(dfB[(dfB.contrast == f'{k}T800w minus {k}Uw') & (dfB.model == m) & (dfB.cell == f'q{q}') & (dfB.cls == 'ahead')])
        and len(dfB[(dfB.contrast == f'{k}T800w minus rbf_cv') & (dfB.model == m) & (dfB.cell == f'q{q}') & (dfB.cls == 'ahead')])
        for k in AD.KERNELS for m in AD.ENC for q in AD.QS
    )
    helps = (bu_to['ahead'] > 0) and not gains
    moved_all = bool(tr_to['moved'].all())
    reading_b_id = 1 if gains else 2 if helps else 3 if bool(tr_to['moved'].any()) else 4
    reading_b_verdict = 'SAME' if (reading_b_id == 3 and moved_all) else 'CHANGED'

    pA_chg = CMP[(CMP.stage == 'A') & CMP.is_primary & (CMP.verdict == 'CHANGED')]
    pB_chg = CMP[(CMP.stage == 'B') & CMP.is_primary & (CMP.verdict == 'CHANGED')]
    all_chg = CMP[CMP.verdict == 'CHANGED']

    dec = dict(
        experiment='2026-11_trained_circuit_t07d_train_only',
        post_hoc=True,
        design='s20',
        amendment2_fid64_initialized_in_t07d=True,
        validity_ok=bool(va['valid'].all()),
        validity_entries_per_check=[int(x) for x in va['entries'].tolist()],
        stageA_artefact_TO=art_to,
        stageA_artefact_T='not_grid_artefact',
        stageA_artefact_verdict=art_verdict,
        stageA_T200w_vs_Uw_TO=au_to,
        stageA_T200w_vs_Uw_T={'ahead': 0, 'tied': 13, 'behind': 3},
        stageA_T200w_vs_rbf_TO=ar_to,
        stageA_T200w_vs_rbf_T={'ahead': 0, 'tied': 14, 'behind': 2},
        stageB_reading_id_TO=reading_b_id,
        stageB_reading_id_T=3,
        stageB_reading_verdict=reading_b_verdict,
        stageB_T800w_vs_Uw_TO=bu_to,
        stageB_T800w_vs_Uw_T={'ahead': 0, 'tied': 14, 'behind': 2},
        stageB_T800w_vs_rbf_TO=br_to,
        stageB_T800w_vs_rbf_T={'ahead': 0, 'tied': 15, 'behind': 1},
        strict_14cell_subset=dict(
            stageA_T200w_vs_Uw_TO=au14,
            stageA_T200w_vs_rbf_TO=ar14,
            stageB_T800w_vs_Uw_TO=bu14,
            stageB_T800w_vs_rbf_TO=br14,
        ),
        stageB_stop_rule_fired_TO=int(tr_to['stop_rule_fired'].sum()),
        stageB_stop_rule_fired_T=158,
        stageB_converged_cells_TO=int(tr_to['converged'].sum()),
        stageA_primary_changed=int(len(pA_chg)),
        stageB_primary_changed=int(len(pB_chg)),
        all_cells_changed=int(len(all_chg)),
        overall_verdict='SAME' if (art_verdict == 'SAME' and reading_b_verdict == 'SAME' and len(pA_chg) == 0 and len(pB_chg) == 0) else 'CHANGED',
        changed_cells_detail=all_chg[['stage', 'contrast', 'is_primary', 'model', 'cell', 'mean_T', 'cls_T', 'mean_TO', 'cls_TO', 'p_holm_TO']].to_dict(orient='records'),
    )
    with open(AD.out('t07d_decision.json'), 'w', encoding='utf-8') as f:
        json.dump(dec, f, indent=2)
    print('wrote', AD.out('t07d_decision.json'))


def main():
    args = sys.argv[1:] or ['stageA', 'stageB', 'compare']
    for w in args:
        if w == 'stageA':
            AD.stageA()
        elif w == 'stageB':
            AD.stageB()
        elif w == 'compare':
            build_to_vs_t()
        else:
            raise SystemExit(f'Unknown command {w}')


if __name__ == '__main__':
    main()
