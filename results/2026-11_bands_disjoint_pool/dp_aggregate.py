#!/usr/bin/env python
"""dp_aggregate.py: aggregate production part files of results/2026-11_bands_disjoint_pool/.

Reads parts/ ONLY (never smoke/). Checks 100 percent completeness (792 cell + 36 full = 828 units),
verifies step0_partition_check.json (0 patient overlap across 18 subsets), computes exact 2^18
two-sided sign-flip tests, Holm adjustments within each band/group, 90 percent seed-level bootstrap
confidence intervals, and the pre-registered HOLDS/PARTLY decision.

Imports small statistics from stored scripts without modifying them:
  - results/2026-11_bands_holm/analyze.py
  - results/2026-11_bands_tuned_quantum/analyze.py

Aggregates only are read, written, and printed. Zero per-row data or em dashes.
"""
import glob
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
PARTS = os.path.join(HERE, 'parts')

MODELS = ['medsiglip-v2', 'rad-dino']
QS = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
BC_QS = [4, 8, 16]
PREPS = ['train_only', 'transductive']
METRICS = ['f1', 'auc']
K_SUBSETS = 18
SUBSETS = list(range(K_SUBSETS))
BC = ['logreg', 'svm_rbf', 'rf', 'hgb', 'mlp']
CELL_CLASSIFIERS = [
    'qsvm_unbal', 'q_C1_b1', 'q_C1_b0.25', 'q_tuned_base', 'q_tuned_ext',
    'svm_linear_unbal', 'svm_linear_bal', 'svm_rbf_unbal', 'svm_rbf_bal',
    'rbf_tuned_base', 'rbf_tuned_ext',
    'pca:logreg', 'pca:svm_rbf', 'pca:rf', 'pca:hgb', 'pca:mlp',
]
R_BOOT = 2000
ALPHA = 0.05
LEVEL = 0.01

# Pre-registered 11 primary Table 1 and Band families (RUNBOOK.md)
PRIMARY_11 = ['A', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'C-pooled', 'D-b1', 'T-rbf', 'T-pool']
STORED_S0_9 = {
    'A': 'ahead',
    'A-rbf': 'behind',
    'B1': 'not separated',
    'B2': 'not separated',
    'B3': 'not separated',
    'B4': 'not separated',
    'B5': 'not separated',
    'B6': 'not separated',
    'C-pca': 'not separated',
    'C-full': 'behind',
    'C-pooled': 'behind',
    'D-b1': 'not separated',
    'T-rbf': 'behind',
    'T-pool': 'behind',
    'T-pca': 'not separated',
    'T-full': 'behind',
    'D-b025': 'not separated',
    'U-rbf': 'not separated',
    'U-pool': 'behind',
    'U025-rbf': 'not separated',
    'U025-pool': 'behind',
    'Tb-rbf': 'not separated',
    'T-pool-6': 'behind',
    'U-pool-6': 'behind',
}
STORED_S10_19 = {
    'A': 'ahead',
    'A-rbf': 'behind',
    'B1': 'not separated',
    'B2': 'not separated',
    'B3': 'not separated',
    'B4': 'not separated',
    'B5': 'not separated',
    'B6': 'not separated',
    'C-pca': 'not separated',
    'C-full': 'behind',
    'C-pooled': 'behind',
    'D-b1': 'not separated',
    'T-rbf': 'not separated',
    'T-pool': 'behind',
    'T-pca': 'not separated',
}


def load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(RESULTS, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BH = load_script('bands_holm_analyze', '2026-11_bands_holm/analyze.py')
TQ_ANA = load_script('tq_analyze', '2026-11_bands_tuned_quantum/analyze.py')
signflip_two = BH.signflip_two
holm = BH.holm
cell_verdict = BH.verdict
t_p = BH.t_p
nadeau_bengio = BH.nadeau_bengio
md = BH.md
reading_label = TQ_ANA.reading_label


def seed_boot_ci(d, G):
    d = np.asarray(d, dtype=np.float64)
    boot = d[G].mean(axis=1)
    return float(np.percentile(boot, 5)), float(np.percentile(boot, 95))


def load_parts():
    cell_files = sorted(glob.glob(os.path.join(PARTS, 'cell_*.csv')))
    full_files = sorted(glob.glob(os.path.join(PARTS, 'full_*.csv')))
    assert len(cell_files) == 792, f'expected 792 cell part files in parts/, found {len(cell_files)}'
    assert len(full_files) == 36, f'expected 36 full part files in parts/, found {len(full_files)}'
    U = pd.concat([pd.read_csv(f) for f in cell_files], ignore_index=True)
    F = pd.concat([pd.read_csv(f) for f in full_files], ignore_index=True)
    assert not U.duplicated(['prep', 'model', 'q', 'subset', 'classifier']).any(), 'duplicate rows in cell parts'
    assert not F.duplicated(['model', 'subset', 'classifier']).any(), 'duplicate rows in full parts'

    for prep in PREPS:
        sub = U[U.prep == prep]
        n = sub.groupby(['model', 'q']).subset.nunique()
        assert len(n) == 22 and (n == K_SUBSETS).all(), f'{prep}: incomplete cell units'
    assert (U.groupby(['prep', 'model', 'q', 'subset']).classifier.apply(lambda s: sorted(s) == sorted(CELL_CLASSIFIERS))).all(), 'missing classifier in a cell unit'
    nf = F.groupby('model').subset.nunique()
    assert len(nf) == 2 and (nf == K_SUBSETS).all(), f'incomplete full units: {dict(nf)}'
    assert (F.groupby(['model', 'subset']).classifier.count() == 5).all(), 'missing classifier in a full unit'

    fs = U.groupby(['model', 'subset']).fold_sig.nunique()
    assert (fs == 1).all(), 'fold_sig mismatch within (model, subset)'
    return U, F


def verify_partition_json():
    path = os.path.join(HERE, 'step0_partition_check.json')
    assert os.path.exists(path), f'missing {path}'
    with open(path) as f:
        info = json.load(f)
    assert info['n_subsets'] == K_SUBSETS
    assert info['assigned_patients'] == K_SUBSETS * 2370
    assert info['max_pairwise_patient_overlap'] == 0
    assert info['total_pairwise_patient_overlap'] == 0
    return info


def build_family_cells(U, F, prep, metric):
    col = 'test_' + metric
    Up = U[U.prep == prep]
    val = Up.set_index(['model', 'q', 'subset', 'classifier'])[[col, 'cv_f1']].sort_index()
    fval = F.set_index(['model', 'subset', 'classifier'])[[col, 'cv_f1']].sort_index()

    # Best classical selection per (model, q, subset), tie-break: pca before full, then BC order
    best = {}
    for m in MODELS:
        for q in QS:
            for k in SUBSETS:
                pca_c = [(float(val.loc[(m, q, k, 'pca:' + c), 'cv_f1']), ('cell', 'pca:' + c)) for c in BC]
                full_c = [(float(fval.loc[(m, k, 'full:' + c), 'cv_f1']), ('full', 'full:' + c)) for c in BC]
                pool_c = pca_c + full_c
                for tag, lst in (('pca', pca_c), ('full', full_c), ('pool', pool_c)):
                    best[(tag, m, q, k)] = lst[int(np.argmax([x[0] for x in lst]))][1]

    def get_vec(spec, m, q):
        vals, picks = [], []
        for k in SUBSETS:
            if spec.startswith('best:'):
                kind, cname = best[(spec[5:], m, q, k)]
                v = float(fval.loc[(m, k, cname), col]) if kind == 'full' else float(val.loc[(m, q, k, cname), col])
                picks.append(cname)
            else:
                v = float(val.loc[(m, q, k, spec), col])
            vals.append(v)
        pk = ''
        if picks:
            vc = pd.Series(picks).value_counts()
            pk = ' '.join(f'{c}={n}' for c, n in vc.items())
        return np.array(vals, dtype=np.float64), pk

    cells = []
    # 1. Band A and Band A descriptive (22 cells each)
    ab_defs = [
        ('BandA', 'A', 'qsvm_unbal', 'svm_linear_unbal'),
        ('BandA_desc', 'A-rbf', 'qsvm_unbal', 'svm_rbf_unbal'),
        ('BandB', 'B1', 'q_C1_b1', 'svm_linear_bal'),
        ('BandB', 'B2', 'q_C1_b1', 'svm_rbf_bal'),
        ('BandB', 'B3', 'q_C1_b1', 'rbf_tuned_base'),
        ('BandB', 'B4', 'q_C1_b0.25', 'svm_linear_bal'),
        ('BandB', 'B5', 'q_C1_b0.25', 'svm_rbf_bal'),
        ('BandB', 'B6', 'q_C1_b0.25', 'rbf_tuned_base'),
    ]
    for hgrp, fam, fa, fb in ab_defs:
        for m in MODELS:
            for q in QS:
                va, _ = get_vec(fa, m, q)
                vb, pk = get_vec(fb, m, q)
                cells.append(dict(holm_group=hgrp, family=fam, model=m, q=q, first=fa, second=fb, a=va, b=vb, picks=pk))

    # 2. Band C (12 cells = 2 encoders x {4, 8, 16} x {q_C1_b1, q_C1_b0.25}, matching stored bands_holm)
    for fam, fb in (('C-pca', 'best:pca'), ('C-full', 'best:full'), ('C-pooled', 'best:pool')):
        for m in MODELS:
            for q in BC_QS:
                for qa in ('q_C1_b1', 'q_C1_b0.25'):
                    va, _ = get_vec(qa, m, q)
                    vb, pk = get_vec(fb, m, q)
                    cells.append(dict(holm_group='BandC', family=fam, model=m, q=q, first=qa, second=fb, a=va, b=vb, picks=pk))

    # 3. Tuned Quantum headline (m = 3) and secondary (m = 10)
    tq_defs = [
        ('TunedQ_head', 'D-b1', 'q_tuned_ext', 'q_C1_b1', QS),
        ('TunedQ_head', 'T-rbf', 'q_tuned_ext', 'rbf_tuned_base', QS),
        ('TunedQ_head', 'T-pool', 'q_tuned_ext', 'best:pool', QS),
        ('TunedQ_sec', 'T-pca', 'q_tuned_ext', 'best:pca', QS),
        ('TunedQ_sec', 'T-full', 'q_tuned_ext', 'best:full', QS),
        ('TunedQ_sec', 'D-b025', 'q_tuned_ext', 'q_C1_b0.25', QS),
        ('TunedQ_sec', 'U-rbf', 'q_C1_b1', 'rbf_tuned_base', QS),
        ('TunedQ_sec', 'U-pool', 'q_C1_b1', 'best:pool', QS),
        ('TunedQ_sec', 'U025-rbf', 'q_C1_b0.25', 'rbf_tuned_base', QS),
        ('TunedQ_sec', 'U025-pool', 'q_C1_b0.25', 'best:pool', QS),
        ('TunedQ_sec', 'Tb-rbf', 'q_tuned_base', 'rbf_tuned_base', QS),
        ('TunedQ_sec', 'T-pool-6', 'q_tuned_ext', 'best:pool', BC_QS),
        ('TunedQ_sec', 'U-pool-6', 'q_C1_b1', 'best:pool', BC_QS),
    ]
    for hgrp, fam, fa, fb, qlist in tq_defs:
        for m in MODELS:
            for q in qlist:
                va, _ = get_vec(fa, m, q)
                vb, pk = get_vec(fb, m, q)
                cells.append(dict(holm_group=hgrp, family=fam, model=m, q=q, first=fa, second=fb, a=va, b=vb, picks=pk))
    return cells


def main():
    pinfo = verify_partition_json()
    U, F = load_parts()
    ratio = float(U.n_test.mean() / U.n_train.mean())
    G = np.random.RandomState(0).randint(0, K_SUBSETS, size=(R_BOOT, K_SUBSETS))

    keep = [
        'prep', 'model', 'q', 'subset', 'classifier', 'test_f1', 'test_auc',
        'test_precision', 'test_recall', 'test_accuracy', 'n_pred_pos', 'collapse',
        'cv_f1', 'C', 'bw', 'bw_label', 'hyperparams', 'n_sv', 'gamma_scale',
        'test_abs_angle_max', 'test_frac_outside_unit', 'n_train', 'n_test',
        'train_pos', 'test_pos', 'fold_sig',
    ]
    A = pd.concat([U[[c for c in keep if c in U.columns]], F[[c for c in keep if c in F.columns]]], ignore_index=True)
    A['q'] = A['q'].astype(str)
    A.sort_values(['prep', 'model', 'q', 'subset', 'classifier']).to_csv(os.path.join(HERE, 'all_results.csv'), index=False)

    Ts, CNTs, FLs, RDs = [], [], [], []
    fam_vecs = {}  # (prep, metric, family) -> np.ndarray of length 18

    for prep in PREPS:
        for metric in METRICS:
            cells = build_family_cells(U, F, prep, metric)
            rows, Pfam, Hgrp = [], {}, {}
            for c in cells:
                d = c['a'] - c['b']
                Pfam.setdefault(c['family'], []).append(d)
                Hgrp[c['family']] = c['holm_group']
                blo, bhi = seed_boot_ci(d, G)
                nlo, nhi, _ = nadeau_bengio(d, ratio)
                rows.append(dict(
                    prep=prep, metric=metric, holm_group=c['holm_group'], family=c['family'],
                    primary_11=c['family'] in PRIMARY_11, model=c['model'], q=c['q'],
                    first=c['first'], second=c['second'], n_subsets=len(d),
                    first_mean=float(c['a'].mean()), second_mean=float(c['b'].mean()),
                    delta_mean=float(d.mean()), delta_sd=float(d.std(ddof=1)),
                    wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
                    p_signflip_two_sided=signflip_two(d), p_t=t_p(d),
                    boot_lo90=blo, boot_hi90=bhi, nb_lo90=nlo, nb_hi90=nhi, picks=c['picks'],
                ))
            T = pd.DataFrame(rows)
            T['p_holm_family'] = T.groupby('family').p_signflip_two_sided.transform(lambda s: holm(s.to_numpy()))
            T['p_t_holm_family'] = T.groupby('family').p_t.transform(lambda s: holm(s.to_numpy()))
            T['verdict_raw'] = [cell_verdict(d, p) for d, p in zip(T.delta_mean, T.p_signflip_two_sided)]
            T['verdict_holm'] = [cell_verdict(d, p) for d, p in zip(T.delta_mean, T.p_holm_family)]
            T['verdict_t_holm'] = [cell_verdict(d, p) for d, p in zip(T.delta_mean, T.p_t_holm_family)]
            Ts.append(T)

            for fam, g in T.groupby('family', sort=False):
                r = dict(
                    prep=prep, metric=metric, holm_group=g.holm_group.iloc[0], family=fam,
                    primary_11=fam in PRIMARY_11, n_cells=len(g), n_subsets=K_SUBSETS,
                    mean_first=float(g.first_mean.mean()), mean_second=float(g.second_mean.mean()),
                    mean_delta=float(g.delta_mean.mean()),
                    positive=int((g.delta_mean > 0).sum()), negative=int((g.delta_mean < 0).sum()),
                    zero=int((g.delta_mean == 0).sum()),
                )
                for colv, tag in (('verdict_raw', 'raw'), ('verdict_holm', 'holm_family'), ('verdict_t_holm', 't_holm_family')):
                    r[f'ahead_{tag}'] = int((g[colv] == 'ahead').sum())
                    r[f'behind_{tag}'] = int((g[colv] == 'behind').sum())
                r.update(
                    boot90_above=int((g.boot_lo90 > 0).sum()),
                    boot90_below=int((g.boot_hi90 < 0).sum()),
                    min_p_raw=float(g.p_signflip_two_sided.min()),
                    min_p_holm_family=float(g.p_holm_family.min()),
                    floor_p_holm_family=min(1.0, len(g) * 2.0 / (2 ** K_SUBSETS)),
                )
                CNTs.append(r)

            fl = []
            for fam, dlist in Pfam.items():
                d = np.mean(dlist, axis=0)
                fam_vecs[(prep, metric, fam)] = d
                blo, bhi = seed_boot_ci(d, G)
                nlo, nhi, _ = nadeau_bengio(d, ratio)
                g = T[T.family == fam]
                first_lbl = 'q_C1_b1 / q_C1_b0.25' if fam.startswith('C-') else str(g['first'].iloc[0])
                fl.append(dict(
                    prep=prep, metric=metric, holm_group=Hgrp[fam], family=fam,
                    primary_11=fam in PRIMARY_11, first=first_lbl, second=str(g['second'].iloc[0]),
                    n_cells=len(g), n_subsets=len(d),
                    mean_first=float(g.first_mean.mean()), mean_second=float(g.second_mean.mean()),
                    mean_delta=float(d.mean()), sd_over_subsets=float(d.std(ddof=1)),
                    wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
                    p_signflip_two_sided=signflip_two(d), p_t=t_p(d),
                    boot_lo90=blo, boot_hi90=bhi, nb_lo90=nlo, nb_hi90=nhi,
                    stored_s0_9_f1_verdict=STORED_S0_9.get(fam, ''),
                    stored_s10_19_f1_verdict=STORED_S10_19.get(fam, ''),
                ))
            FL = pd.DataFrame(fl)
            FL['p_holm'] = FL.groupby('holm_group').p_signflip_two_sided.transform(lambda s: holm(s.to_numpy()))
            FL['verdict'] = [
                'ahead' if (p < ALPHA and lo > 0) else 'behind' if (p < ALPHA and hi < 0) else 'not separated'
                for p, lo, hi in zip(FL.p_holm, FL.boot_lo90, FL.boot_hi90)
            ]
            FL['level_within_0.01'] = [
                (v == 'not separated') and (lo > -LEVEL) and (hi < LEVEL) if metric == 'f1' else ''
                for v, lo, hi in zip(FL.verdict, FL.boot_lo90, FL.boot_hi90)
            ]
            FL['matches_stored_s0_9_f1'] = [
                (v == sv) if (metric == 'f1' and sv) else ''
                for v, sv in zip(FL.verdict, FL.stored_s0_9_f1_verdict)
            ]
            FLs.append(FL)

            V = FL.set_index('family')
            for ref, dfam, pfx in (('q_C1_b1', 'D-b1', 'U'), ('q_C1_b0.25', 'D-b025', 'U025')):
                for Kkey, kname in (('rbf', 'tuned RBF SVM, same PCA features'), ('pool', 'best classical, pooled (10 tuned candidates)')):
                    u, t, dd = V.loc[f'{pfx}-{Kkey}'], V.loc[f'T-{Kkey}'], V.loc[dfam]
                    RDs.append(dict(
                        prep=prep, metric=metric, untuned_reference=ref, comparator=kname,
                        untuned_minus_comparator=float(u.mean_delta), untuned_lo90=float(u.boot_lo90),
                        untuned_hi90=float(u.boot_hi90), untuned_verdict=u.verdict,
                        tuned_minus_comparator=float(t.mean_delta), tuned_lo90=float(t.boot_lo90),
                        tuned_hi90=float(t.boot_hi90), tuned_p_holm=float(t.p_holm), tuned_verdict=t.verdict,
                        tuned_level_within_0_01=t['level_within_0.01'],
                        tuned_minus_untuned=float(dd.mean_delta), tuning_lo90=float(dd.boot_lo90),
                        tuning_hi90=float(dd.boot_hi90), tuning_p_holm=float(dd.p_holm), tuning_verdict=dd.verdict,
                        reading=reading_label(u.verdict, t.verdict, dd.verdict),
                        role='primary' if (prep == 'train_only' and metric == 'f1' and ref == 'q_C1_b1') else 'sensitivity',
                    ))

    T_all = pd.concat(Ts, ignore_index=True)
    CNT_all = pd.DataFrame(CNTs)
    FL_all = pd.concat(FLs, ignore_index=True)
    RD_all = pd.DataFrame(RDs)

    # Variant comparison: train_only minus transductive per family and metric
    vc_rows = []
    fam_order = list(FL_all[(FL_all.prep == 'train_only') & (FL_all.metric == 'f1')].family)
    for metric in METRICS:
        for fam in fam_order:
            d_to = fam_vecs[('train_only', metric, fam)]
            d_tr = fam_vecs[('transductive', metric, fam)]
            diff = d_to - d_tr
            blo, bhi = seed_boot_ci(diff, G)
            v_to = FL_all[(FL_all.prep == 'train_only') & (FL_all.metric == metric) & (FL_all.family == fam)].iloc[0]
            v_tr = FL_all[(FL_all.prep == 'transductive') & (FL_all.metric == metric) & (FL_all.family == fam)].iloc[0]
            vc_rows.append(dict(
                metric=metric, family=fam, primary_11=fam in PRIMARY_11,
                train_only_delta=float(d_to.mean()), transductive_delta=float(d_tr.mean()),
                diff_train_only_minus_transductive=float(diff.mean()),
                boot_lo90=blo, boot_hi90=bhi, p_signflip_two_sided=signflip_two(diff),
                verdict_train_only=v_to.verdict, verdict_transductive=v_tr.verdict,
                same_verdict=bool(v_to.verdict == v_tr.verdict),
            ))
    VC = pd.DataFrame(vc_rows)

    # Pre-registered HOLDS / PARTLY decision on train_only test F1, PRIMARY_11
    prim = FL_all[(FL_all.prep == 'train_only') & (FL_all.metric == 'f1') & (FL_all.family.isin(PRIMARY_11))].copy()
    changed = []
    for r in prim.itertuples():
        if r.verdict != STORED_S0_9[r.family]:
            changed.append(dict(
                family=r.family,
                holm_group=r.holm_group,
                disjoint_verdict=r.verdict,
                stored_s0_9_verdict=STORED_S0_9[r.family],
                stored_s10_19_verdict=STORED_S10_19.get(r.family, ''),
                mean_delta=round(float(r.mean_delta), 6),
                boot_lo90=round(float(r.boot_lo90), 6),
                boot_hi90=round(float(r.boot_hi90), 6),
                p_holm=round(float(r.p_holm), 6),
            ))
    outcome = 'HOLDS' if len(changed) == 0 else 'PARTLY'

    # Also check transductive F1 on PRIMARY_11 (reported without a rule)
    tr_prim = FL_all[(FL_all.prep == 'transductive') & (FL_all.metric == 'f1') & (FL_all.family.isin(PRIMARY_11))]
    tr_changed = [r.family for r in tr_prim.itertuples() if r.verdict != STORED_S0_9[r.family]]

    decision = dict(
        status='COMPLETE',
        role='post hoc',
        units_expected=828,
        units_loaded=792 + 36,
        partition=pinfo,
        primary_arm='train_only',
        primary_metric='f1',
        primary_families=PRIMARY_11,
        outcome=outcome,
        n_matched_primary_11=int(len(PRIMARY_11) - len(changed)),
        n_total_primary_11=len(PRIMARY_11),
        changed_families=changed,
        transductive_f1_matched_primary_11=int(len(PRIMARY_11) - len(tr_changed)),
        transductive_f1_changed_families=tr_changed,
    )

    T_all.to_csv(os.path.join(HERE, 'cells.csv'), index=False)
    CNT_all.to_csv(os.path.join(HERE, 'counts.csv'), index=False)
    FL_all.to_csv(os.path.join(HERE, 'family_level.csv'), index=False)
    RD_all.to_csv(os.path.join(HERE, 'reading.csv'), index=False)
    VC.to_csv(os.path.join(HERE, 'variant_comparison.csv'), index=False)
    with open(os.path.join(HERE, 'decision.json'), 'w') as f:
        json.dump(decision, f, indent=2)

    # Write summary.md (zero em dashes)
    f4, fp = '{:+.4f}', '{:.4f}'
    L = [
        '# Bands A, B, C and tuned quantum arm on 18 patient-disjoint pool subsets (summary)',
        '',
        f'Outcome (post hoc, primary arm `train_only`, test F1, 11 primary families): **{outcome}** '
        f'({decision["n_matched_primary_11"]} of {decision["n_total_primary_11"]} match stored seeds 0 to 9).',
        '',
        f'Partition check: {pinfo["pool_unique_patients"]} unique pool patients, '
        f'{pinfo["n_subsets"]} subsets of {pinfo["subset_size"]} ({pinfo["assigned_patients"]} assigned, '
        f'{pinfo["unused_patients"]} unused), max pairwise patient overlap = {pinfo["max_pairwise_patient_overlap"]}.',
        '',
    ]
    if changed:
        L += ['## Changed primary families (train_only, F1)', '']
        L += md(pd.DataFrame(changed), ['family', 'holm_group', 'disjoint_verdict', 'stored_s0_9_verdict', 'stored_s10_19_verdict', 'mean_delta', 'boot_lo90', 'boot_hi90', 'p_holm'],
                {'mean_delta': f4, 'boot_lo90': f4, 'boot_hi90': f4, 'p_holm': fp})
        L += ['']
    for prep in PREPS:
        for metric in METRICS:
            L += [f'## Family level: {prep}, {metric}', '']
            sub = FL_all[(FL_all.prep == prep) & (FL_all.metric == metric)]
            L += md(sub, ['holm_group', 'family', 'primary_11', 'n_cells', 'mean_first', 'mean_second', 'mean_delta', 'wins', 'losses', 'p_signflip_two_sided', 'p_holm', 'boot_lo90', 'boot_hi90', 'verdict', 'stored_s0_9_f1_verdict'],
                    {'mean_first': fp, 'mean_second': fp, 'mean_delta': f4, 'p_signflip_two_sided': fp, 'p_holm': fp, 'boot_lo90': f4, 'boot_hi90': f4})
            L += ['']
    L += ['## Preprocessing comparison (train_only minus transductive)', '']
    L += md(VC, ['metric', 'family', 'train_only_delta', 'transductive_delta', 'diff_train_only_minus_transductive', 'boot_lo90', 'boot_hi90', 'p_signflip_two_sided', 'verdict_train_only', 'verdict_transductive', 'same_verdict'],
            {'train_only_delta': f4, 'transductive_delta': f4, 'diff_train_only_minus_transductive': f4, 'boot_lo90': f4, 'boot_hi90': f4, 'p_signflip_two_sided': fp})
    text = '\n'.join(L) + '\n'
    assert chr(8212) not in text, 'em dash found in summary.md'
    with open(os.path.join(HERE, 'summary.md'), 'w') as f:
        f.write(text)

    print(f'dp_aggregate COMPLETE: outcome={outcome} ({decision["n_matched_primary_11"]}/{decision["n_total_primary_11"]} primary F1 match, {decision["transductive_f1_matched_primary_11"]}/{decision["n_total_primary_11"]} transductive F1 match)', flush=True)
    if changed:
        print('changed primary families:', json.dumps(changed), flush=True)


if __name__ == '__main__':
    main()
