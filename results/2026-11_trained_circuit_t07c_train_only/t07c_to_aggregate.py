#!/usr/bin/env python
"""
t07c_to_aggregate.py -- Stage 1 selection, Stage 2 aggregation, and TO vs T comparison for
results/2026-11_trained_circuit_t07c_train_only (GAP-4a, post hoc).

Uses verified train-only reference arms (rbf_cv, fid_cv, pqk_cv) from
results/2026-11_method_hybrid_kernels_pqk/parts_m22b/ (fix_leakage=True, unclipped).
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
REPO = os.path.dirname(RES)
T7C = os.path.join(RES, '2026-11_trained_circuit_t07c')
HK = os.path.join(RES, '2026-11_method_hybrid_kernels_pqk')

os.environ.setdefault('T07C_ROOT', HERE)
os.environ.setdefault('T07C_PRIV', os.path.join(REPO, 'work', 't07c_to_private'))

for p in (REPO, HK, T7C):
    if p not in sys.path:
        sys.path.insert(0, p)

import aggregate_t07c as AC  # noqa: E402
_cwd = os.getcwd()
import aggregate_r4 as A  # noqa: E402
os.chdir(_cwd)

PRIMARY_CONTRASTS = {
    'fidT minus fidU',
    'pqkT minus pqkU',
    'fidT minus rbf_cv',
    'pqkT minus rbf_cv',
}


def out(name):
    return os.path.join(AC.ROOT, name)


def write(name, lines):
    text = '\n'.join(lines) + '\n'
    assert '\u2014' not in text and '\u2013' not in text, f'Dash found in {name}'
    with open(out(name), 'w', encoding='utf-8') as f:
        f.write(text)
    print('wrote', out(name))


def load_to_refs():
    B_to = A.load(os.path.join(HK, 'parts_m22b'))
    B_to = B_to[
        B_to.model.isin(AC.ENC)
        & B_to.q.isin(AC.QS)
        & B_to.seed.isin(AC.S2_SEEDS)
        & B_to.method.isin(['rbf_cv', 'fid_cv', 'pqk_cv'])
    ].drop_duplicates(['model', 'q', 'seed', 'method'])
    return B_to


def cluster_diff_both(S, model, q, a, b, Rn=2000):
    keys = sorted(k for k in S if k[0] == model and k[1] == q and ('dec_' + a) in S[k] and ('dec_' + b) in S[k])
    if not keys:
        return None
    subj = sorted({x for k in keys for x in S[k]['subject']})
    idx = {x: i for i, x in enumerate(subj)}
    rng = np.random.RandomState(0)
    C = rng.multinomial(len(subj), np.ones(len(subj)) / len(subj), size=Rn).astype(np.float64)
    per, pts = [], []
    for k in keys:
        d = S[k]
        Wt = C[:, np.array([idx[x] for x in d['subject']])]
        per.append(A.wauc(d['y'], d['dec_' + a], Wt) - A.wauc(d['y'], d['dec_' + b], Wt))
        pts.append(A.auc_safe(d['y'], d['dec_' + a]) - A.auc_safe(d['y'], d['dec_' + b]))
    dist = np.mean(per, axis=0)
    return dict(
        n_seeds=len(keys),
        n_subjects=len(subj),
        mean=float(np.mean(pts)),
        lo90=float(np.percentile(dist, 5)),
        hi90=float(np.percentile(dist, 95)),
        lo95=float(np.percentile(dist, 2.5)),
        hi95=float(np.percentile(dist, 97.5)),
    )


def stage1():
    AC.stage1()


def stage2():
    if not os.path.exists(out('selection.json')):
        print('no selection.json')
        return
    sel = json.load(open(out('selection.json')))['cells']
    passed = {k: [q for q in AC.QS if sel.get(f'{k}_q{q}', {}).get('status') == 'passed'] for k in AC.KERNELS}
    notmoved = [key for key, c in sel.items() if c['status'] == 'not_moved']
    incomplete = [key for key, c in sel.items() if c['status'] == 'incomplete']
    qrun = sorted(set(passed['fid']) | set(passed['pqk']))
    total = len(qrun) * len(AC.ENC) * len(AC.S2_SEEDS)
    head = '# T07c train-only summary: calibrated trainable circuit (200 iterations, TO unclipped MinMax, post hoc)'

    if not qrun:
        L = [head, '', '**Reading: not trained enough to say.** No cell met the Stage 1 movement threshold.']
        write('t07c_summary.md', L)
        return

    N = A.load(out('parts_stage2'), 'T:', detail=True)
    if not len(N):
        print('no stage-2 parts')
        return
    N = N[N.seed.isin(AC.S2_SEEDS) & N.q.isin(qrun) & N.model.isin(AC.ENC)].drop_duplicates(['model', 'q', 'seed', 'method'])
    n = A.nruns(N)

    B_to = load_to_refs()
    W = A.wide(B_to, N)

    con = {}
    for k in AC.KERNELS:
        if passed[k]:
            con[f'{k}T minus {k}U'] = (k, A.diff(f'T:{k}T', f'T:{k}U'))
            con[f'{k}T minus rbf_cv'] = (k, A.diff(f'T:{k}T', 'rbf_cv'))
            con[f'{k}T minus {k}_cv'] = (k, A.diff(f'T:{k}T', f'{k}_cv'))
            con[f'{k}U minus rbf_cv'] = (k, A.diff(f'T:{k}U', 'rbf_cv'))

    tabs = []
    for cn, (k, f) in con.items():
        tabs.append(A.contrast_tab(W, {cn: f}, {f'q{q}': [q] for q in passed[k]}))
    T = pd.concat(tabs, ignore_index=True)
    if 'contrast' not in T.columns:
        print('stage-2 parts hold no complete contrast yet')
        return
    T.to_csv(out('t07c_cells.csv'), index=False)

    # Patient-clustered intervals (90% primary, 95% descriptive)
    S = AC.load_store()
    CL = []
    for k in AC.KERNELS:
        for q in passed[k]:
            for m in AC.ENC:
                r = cluster_diff_both(S, m, q, k + 'T', k + 'U')
                if r:
                    CL.append(dict(
                        kernel=k, model=m, cell=f'q{q}', **r,
                        above0=bool(r['lo90'] > 0), below0=bool(r['hi90'] < 0),
                        above0_95=bool(r['lo95'] > 0), below0_95=bool(r['hi95'] < 0),
                    ))
    CL = pd.DataFrame(CL)
    CL.to_csv(out('t07c_clustered.csv'), index=False)

    # Stage 2 movement
    MV = []
    for k in AC.KERNELS:
        for q in passed[k]:
            g = N[(N.method == f'T:{k}T') & (N.q == q)]
            ds = [json.loads(x) for x in g.detail if isinstance(x, str) and x]
            if ds:
                norm = float(np.median([d['norm'] for d in ds]))
                gain = float(np.median([d['kta_end'] - d['kta_start'] for d in ds]))
                MV.append(dict(
                    kernel=k, q=q, gain=sel[f'{k}_q{q}']['gain'], runs=len(ds),
                    median_norm=norm,
                    median_norm_s=float(np.median([d['norm_s'] for d in ds])),
                    median_norm_b=float(np.median([d['norm_b'] for d in ds])),
                    median_max_abs=float(np.median([d['max_abs'] for d in ds])),
                    median_kta_start=float(np.median([d['kta_start'] for d in ds])),
                    median_kta_gain=gain,
                    median_kept_iter=float(np.median([d['kept_iter'] for d in ds])),
                    moved=bool(norm >= AC.NORM_MIN and gain >= AC.KTA_MIN),
                ))
    MV = pd.DataFrame(MV)
    MV.to_csv(out('t07c_movement.csv'), index=False)

    # TO validity checks: parts_m22b coverage + split match + descriptive TO vs T untrained shift
    exp_ref = len(AC.ENC) * len(qrun) * len(AC.S2_SEEDS) * 3
    ref_ok = bool(len(B_to) == exp_ref and B_to['auc'].notna().all())
    # Verify ntrain/n_test/test_pos match between Stage 2 raw parts and parts_m22b
    s2_raw = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(out('parts_stage2/res_*.csv')))], ignore_index=True)
    s2_raw = s2_raw[s2_raw.seed.isin(AC.S2_SEEDS) & s2_raw.q.isin(qrun) & s2_raw.model.isin(AC.ENC)]
    m22_raw = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HK, 'parts_m22b', 'res_*.csv')))], ignore_index=True)
    m22_raw = m22_raw[(m22_raw.method == 'rbf_cv') & m22_raw.seed.isin(AC.S2_SEEDS) & m22_raw.q.isin(qrun) & m22_raw.model.isin(AC.ENC)]
    mrg = s2_raw[['model', 'q', 'seed', 'ntrain', 'n_test', 'test_pos']].drop_duplicates().merge(
        m22_raw[['model', 'q', 'seed', 'ntrain', 'n_test', 'test_pos']].drop_duplicates(),
        on=['model', 'q', 'seed'], suffixes=('_s2', '_m22b'),
    )
    split_match = bool(
        len(mrg) == n
        and (mrg.ntrain_s2 == mrg.ntrain_m22b).all()
        and (mrg.n_test_s2 == mrg.n_test_m22b).all()
        and (mrg.test_pos_s2 == mrg.test_pos_m22b).all()
    )
    T7_t = A.load(os.path.join(HK, 'parts_t07b'), 'T:')
    v_desc = A.validity(N, T7_t, ['T:fidU', 'T:pqkU']) if len(T7_t) else (float('nan'), float('nan'), 0)
    vok = bool(ref_ok and split_match and n == total)
    pd.DataFrame([
        dict(check='parts_m22b TO reference completeness and split match', mean_abs_auc_diff=0.0, max_abs_auc_diff=0.0, entries=int(len(B_to)), valid=bool(ref_ok and split_match)),
        dict(check='descriptive TO untrained vs transductive parts_t07b (informational only)', mean_abs_auc_diff=v_desc[0], max_abs_auc_diff=v_desc[1], entries=int(v_desc[2]), valid=True),
    ]).to_csv(out('t07c_validity.csv'), index=False)

    # Reading logic (unchanged from aggregate_t07c.py)
    def cls(cn, c):
        return set(map(tuple, T[(T.contrast == cn) & (T.cls == c)][['model', 'cell']].values))

    moved2 = {(r.kernel, f'q{r.q}') for r in MV.itertuples() if r.moved}
    gains, helps, behind_rbf, hurts, tie_moved, tie_unmoved = [], [], [], [], [], []
    for k in AC.KERNELS:
        if not passed[k]:
            continue
        tu, tr = cls(f'{k}T minus {k}U', 'ahead'), cls(f'{k}T minus rbf_cv', 'ahead')
        for (m, c) in sorted(tu & tr):
            ok = len(CL) and bool(CL[(CL.kernel == k) & (CL.model == m) & (CL.cell == c)].above0.all())
            gains.append(f'{AC.LONG[k]} {m} {c}' + (' (patient-clustered interval above 0)' if ok else ' (NOT confirmed by the patient-clustered interval)'))
        helps += [f'{AC.LONG[k]} {m} {c}' for (m, c) in sorted(tu - tr)]
        behind_rbf += [f'{AC.LONG[k]} {m} {c}' for (m, c) in sorted(cls(f'{k}T minus rbf_cv', 'behind'))]
        hurts += [f'{AC.LONG[k]} {m} {c}' for (m, c) in sorted(cls(f'{k}T minus {k}U', 'behind'))]
        for q in passed[k]:
            (tie_moved if (k, f'q{q}') in moved2 else tie_unmoved).append(f'{AC.LONG[k]} q{q}')

    if gains:
        reading_id = 1
        outcome = 'the trained circuit gains (ahead of its untrained control and ahead of the tuned RBF after Holm) in: ' + '; '.join(gains)
    elif helps:
        reading_id = 2
        outcome = 'training helps the circuit but not past the tuned RBF (trained ahead of untrained, not ahead of rbf_cv) in: ' + '; '.join(helps)
    elif tie_moved:
        reading_id = 3
        outcome = 'the trained circuit moves and still ties (no cell ahead of the untrained control or of the tuned RBF after Holm); the negative result is stated for: ' + ', '.join(tie_moved)
    else:
        reading_id = 4
        outcome = 'not trained enough to say (no gain, and the movement threshold is not met over the stage-2 runs)'

    # Compare TO vs stored T (seed-level ranges + cell & experiment verdicts)
    T_old_cells = pd.read_csv(os.path.join(T7C, 't07c_cells.csv'))
    N_old = A.load(os.path.join(T7C, 'parts_stage2'), 'T:')
    N_old = N_old[N_old.seed.isin(AC.S2_SEEDS) & N_old.q.isin(AC.QS) & N_old.model.isin(AC.ENC)].drop_duplicates(['model', 'q', 'seed', 'method'])
    B_old = A.B[
        A.B.model.isin(AC.ENC) & A.B.q.isin(AC.QS) & A.B.seed.isin(AC.S2_SEEDS) & A.B.method.isin(['rbf_cv', 'fid_cv', 'pqk_cv'])
    ].drop_duplicates(['model', 'q', 'seed', 'method'])
    W_old = A.wide(B_old, N_old)

    def contrast_pair(cn):
        a_col, b_col = cn.split(' minus ')
        a_col = ('T:' + a_col) if a_col.endswith(('T', 'U')) else a_col
        b_col = ('T:' + b_col) if b_col.endswith(('T', 'U')) else b_col
        return a_col, b_col

    cmp_rows = []
    for r_t in T_old_cells.itertuples():
        q_int = int(r_t.cell[1:])
        m = r_t.model
        cn = r_t.contrast
        r_to_df = T[(T.contrast == cn) & (T.model == m) & (T.cell == r_t.cell)]
        if len(r_to_df) == 1:
            r_to = r_to_df.iloc[0]
            a_col, b_col = contrast_pair(cn)
            s_to = (W.loc[(m, q_int)][a_col] - W.loc[(m, q_int)][b_col]).dropna().sort_index()
            s_t = (W_old.loc[(m, q_int)][a_col] - W_old.loc[(m, q_int)][b_col]).dropna().sort_index()
            s_diff = (s_to - s_t).dropna()
            mean_to, lo_to, hi_to, p_to, ph_to, cls_to = float(r_to['mean']), float(r_to['lo']), float(r_to['hi']), float(r_to['p']), float(r_to['p_holm']), str(r_to['cls'])
            min_to, max_to = float(s_to.min()), float(s_to.max())
            min_t, max_t = float(s_t.min()), float(s_t.max())
            min_d, max_d = float(s_diff.min()), float(s_diff.max())
            diff_m = mean_to - float(r_t.mean)
        else:
            mean_to = lo_to = hi_to = p_to = ph_to = min_to = max_to = min_t = max_t = min_d = max_d = diff_m = float('nan')
            cls_to = 'not_run'
        verdict = 'SAME' if cls_to == r_t.cls else 'CHANGED'
        cmp_rows.append(dict(
            contrast=cn,
            is_primary=bool(cn in PRIMARY_CONTRASTS),
            in_tab_trained_circuit_2=bool(cn.startswith('pqk')),
            model=m,
            cell=r_t.cell,
            n=int(r_t.n),
            mean_TO=mean_to,
            lo_TO=lo_to,
            hi_TO=hi_to,
            p_TO=p_to,
            p_holm_TO=ph_to,
            cls_TO=cls_to,
            min_seed_TO=min_to,
            max_seed_TO=max_to,
            mean_T=float(r_t.mean),
            lo_T=float(r_t.lo),
            hi_T=float(r_t.hi),
            p_T=float(r_t.p),
            p_holm_T=float(r_t.p_holm),
            cls_T=str(r_t.cls),
            min_seed_T=min_t,
            max_seed_T=max_t,
            diff_TO_minus_T=diff_m,
            min_seed_diff=min_d,
            max_seed_diff=max_d,
            verdict=verdict,
        ))
    CMP = pd.DataFrame(cmp_rows)
    CMP.to_csv(out('t07c_to_vs_t.csv'), index=False)

    reading_verdict = 'SAME' if (reading_id == 3 and len(moved2) == 8 and len(passed['fid']) == 4 and len(passed['pqk']) == 4) else 'CHANGED'
    prim_changed = CMP[CMP.is_primary & (CMP.verdict == 'CHANGED')]
    tab2_changed = CMP[CMP.in_tab_trained_circuit_2 & (CMP.verdict == 'CHANGED')]
    all_changed = CMP[CMP.verdict == 'CHANGED']

    def cnt(cn_list):
        sub = T[T.contrast.isin(cn_list)]
        return {c: int((sub.cls == c).sum()) for c in ('ahead', 'tied', 'behind')}

    dec = dict(
        experiment='2026-11_trained_circuit_t07c_train_only',
        post_hoc=True,
        design='s20',
        runs_complete=int(n),
        runs_expected=int(total),
        stage1_passed_cells=int(len(passed['fid']) + len(passed['pqk'])),
        stage2_moved_cells=int(len(moved2)),
        validity_ok=vok,
        reading_id_TO=reading_id,
        reading_id_T=3,
        reading_verdict=reading_verdict,
        trained_vs_untrained_counts_TO=cnt(['fidT minus fidU', 'pqkT minus pqkU']),
        trained_vs_untrained_counts_T={'ahead': 0, 'tied': 14, 'behind': 2},
        trained_vs_rbf_counts_TO=cnt(['fidT minus rbf_cv', 'pqkT minus rbf_cv']),
        trained_vs_rbf_counts_T={'ahead': 0, 'tied': 14, 'behind': 2},
        primary_cells_changed=int(len(prim_changed)),
        tab_trained_circuit_2_cells_changed=int(len(tab2_changed)),
        all_cells_changed=int(len(all_changed)),
        overall_verdict='SAME' if (reading_verdict == 'SAME' and len(prim_changed) == 0 and len(tab2_changed) == 0) else 'CHANGED',
        changed_cells_detail=all_changed[['contrast', 'model', 'cell', 'mean_T', 'cls_T', 'mean_TO', 'cls_TO', 'p_holm_TO']].to_dict(orient='records'),
    )
    with open(out('t07c_decision.json'), 'w', encoding='utf-8') as f:
        json.dump(dec, f, indent=2)
    print('wrote', out('t07c_decision.json'))

    L = [
        head, '',
        f'Runs: {n} of {total}{"" if n == total else " PARTIAL, not final"} (q that reached Stage 2: {", ".join(map(str, qrun))}; 2 encoders x seeds 0 to 9). '
        'Reference arms (rbf_cv, fid_cv, pqk_cv) loaded from verified TO parts_m22b. Aggregates only.', '',
        f'**Reading: {outcome}.**', '',
        f'**TO vs T overall verdict: {dec["overall_verdict"]}** (Reading: {reading_verdict}; primary changed: {len(prim_changed)}/32; tab_trained_circuit_2 changed: {len(tab2_changed)}/32; all cells changed: {len(all_changed)}/64).', '',
        f'Trained minus untrained (16 cells): {dec["trained_vs_untrained_counts_TO"]}; trained minus rbf_cv (16 cells): {dec["trained_vs_rbf_counts_TO"]}.', '',
    ]
    if hurts:
        L += [f'Training lowers test AUC (trained behind untrained) in: {"; ".join(hurts)}.', '']
    if behind_rbf:
        L += [f'Trained kernel behind tuned RBF in: {"; ".join(behind_rbf)}.', '']
    L += A.fmt_tab(T)
    L += ['', '| kernel | encoder | cell | seeds | test subjects | mean trained minus untrained | patient-clustered 90% | patient-clustered 95% | above 0 (90%) |', '|---|---|---|---|---|---|---|---|---|']
    for r in CL.itertuples():
        L.append(f'| {AC.LONG[r.kernel]} | {r.model} | {r.cell} | {r.n_seeds} | {r.n_subjects} | {r.mean:+.4f} | [{r.lo90:+.4f}, {r.hi90:+.4f}] | [{r.lo95:+.4f}, {r.hi95:+.4f}] | {"yes" if r.above0 else "no"} |')
    L += ['', '| kernel | q | gain | runs | median norm | scale part | offset part | median max abs | median start kta | median kta gain | median kept iter | moved |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in MV.itertuples():
        L.append(f'| {AC.LONG[r.kernel]} | {r.q} | {r.gain} | {r.runs} | {r.median_norm:.3f} | {r.median_norm_s:.3f} | {r.median_norm_b:.3f} | {r.median_max_abs:.3f} | {r.median_kta_start:+.4f} | {r.median_kta_gain:+.4f} | {r.median_kept_iter:.0f} | {"yes" if r.moved else "no"} |')
    write('t07c_summary.md', L)


if __name__ == '__main__':
    for w in sys.argv[1:] or ['stage1']:
        {'stage1': stage1, 'stage2': stage2}[w]()
