#!/usr/bin/env python
"""vit_aggregate.py: 3-encoder (33-cell) aggregator for results/2026-11_bands_disjoint_pool_vit/.

Imports results/2026-11_bands_disjoint_pool/dp_aggregate.py without modifying any
stored file. Combines read-only results/2026-11_bands_disjoint_pool/parts/ (828 units)
and results/2026-11_bands_disjoint_pool_vit/parts/ (414 units) = 1,242 units across
3 encoders x 11 q = 33 cells. Explicitly refuses to read smoke/ from either folder.
Reports the 3-encoder outcome side by side with the 2-encoder outcome.
"""
import glob
import importlib.util
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
DP_DIR = os.path.join(RESULTS, '2026-11_bands_disjoint_pool')
PARTS_2ENC = os.path.join(DP_DIR, 'parts')
PARTS_VIT = os.path.join(HERE, 'parts')

spec = importlib.util.spec_from_file_location('dp_aggregate', os.path.join(DP_DIR, 'dp_aggregate.py'))
DPA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DPA)

MODELS_3 = ['medsiglip-v2', 'rad-dino', 'vit-patch32-cls']
MODELS_BC2 = ['medsiglip-v2', 'rad-dino']


def load_combined_parts():
    c2 = sorted(glob.glob(os.path.join(PARTS_2ENC, 'cell_*.csv')))
    f2 = sorted(glob.glob(os.path.join(PARTS_2ENC, 'full_*.csv')))
    cv = sorted(glob.glob(os.path.join(PARTS_VIT, 'cell_*.csv')))
    fv = sorted(glob.glob(os.path.join(PARTS_VIT, 'full_*.csv')))
    for lst in (c2, f2, cv, fv):
        for p in lst:
            assert 'smoke' not in os.path.abspath(p).split(os.sep), f'refusing smoke path {p}'
    assert len(c2) == 792 and len(f2) == 36, f'2-enc parts incomplete: {len(c2)}, {len(f2)}'
    assert len(cv) == 396 and len(fv) == 18, f'ViT parts incomplete: {len(cv)}, {len(fv)}'

    U = pd.concat([pd.read_csv(f) for f in (c2 + cv)], ignore_index=True)
    F = pd.concat([pd.read_csv(f) for f in (f2 + fv)], ignore_index=True)
    assert not U.duplicated(['prep', 'model', 'q', 'subset', 'classifier']).any()
    assert not F.duplicated(['model', 'subset', 'classifier']).any()

    for prep in DPA.PREPS:
        n = U[U.prep == prep].groupby(['model', 'q']).subset.nunique()
        assert len(n) == 33 and (n == DPA.K_SUBSETS).all(), f'{prep}: expected 33 cells x 18 subsets'
    assert (U.groupby(['prep', 'model', 'q', 'subset']).classifier.apply(lambda s: sorted(s) == sorted(DPA.CELL_CLASSIFIERS))).all()
    nf = F.groupby('model').subset.nunique()
    assert len(nf) == 3 and (nf == DPA.K_SUBSETS).all()
    assert (F.groupby(['model', 'subset']).classifier.count() == 5).all()
    assert (U.groupby(['model', 'subset']).fold_sig.nunique() == 1).all()
    return U, F


def build_family_cells_3enc(U, F, prep, metric, bc_models=MODELS_BC2):
    col = 'test_' + metric
    Up = U[U.prep == prep]
    val = Up.set_index(['model', 'q', 'subset', 'classifier'])[[col, 'cv_f1']].sort_index()
    fval = F.set_index(['model', 'subset', 'classifier'])[[col, 'cv_f1']].sort_index()

    best = {}
    for m in MODELS_3:
        for q in DPA.QS:
            for k in DPA.SUBSETS:
                pca_c = [(float(val.loc[(m, q, k, 'pca:' + c), 'cv_f1']), ('cell', 'pca:' + c)) for c in DPA.BC]
                full_c = [(float(fval.loc[(m, k, 'full:' + c), 'cv_f1']), ('full', 'full:' + c)) for c in DPA.BC]
                pool_c = pca_c + full_c
                for tag, lst in (('pca', pca_c), ('full', full_c), ('pool', pool_c)):
                    best[(tag, m, q, k)] = lst[int(np.argmax([x[0] for x in lst]))][1]

    def get_vec(spec_name, m, q):
        vals, picks = [], []
        for k in DPA.SUBSETS:
            if spec_name.startswith('best:'):
                kind, cname = best[(spec_name[5:], m, q, k)]
                v = float(fval.loc[(m, k, cname), col]) if kind == 'full' else float(val.loc[(m, q, k, cname), col])
                picks.append(cname)
            else:
                v = float(val.loc[(m, q, k, spec_name), col])
            vals.append(v)
        pk = ''
        if picks:
            vc = pd.Series(picks).value_counts()
            pk = ' '.join(f'{c}={n}' for c, n in vc.items())
        return np.array(vals, dtype=np.float64), pk

    cells = []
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
        for m in MODELS_3:
            for q in DPA.QS:
                va, _ = get_vec(fa, m, q)
                vb, pk = get_vec(fb, m, q)
                cells.append(dict(holm_group=hgrp, family=fam, model=m, q=q, first=fa, second=fb, a=va, b=vb, picks=pk))

    # Classic Band C (12 cells when bc_models=MODELS_BC2 matching bands_holm; 18 cells when bc_models=MODELS_3)
    for fam, fb in (('C-pca', 'best:pca'), ('C-full', 'best:full'), ('C-pooled', 'best:pool')):
        for m in bc_models:
            for q in DPA.BC_QS:
                for qa in ('q_C1_b1', 'q_C1_b0.25'):
                    va, _ = get_vec(qa, m, q)
                    vb, pk = get_vec(fb, m, q)
                    cells.append(dict(holm_group='BandC', family=fam, model=m, q=q, first=qa, second=fb, a=va, b=vb, picks=pk))

    tq_defs = [
        ('TunedQ_head', 'D-b1', 'q_tuned_ext', 'q_C1_b1', MODELS_3, DPA.QS),
        ('TunedQ_head', 'T-rbf', 'q_tuned_ext', 'rbf_tuned_base', MODELS_3, DPA.QS),
        ('TunedQ_head', 'T-pool', 'q_tuned_ext', 'best:pool', MODELS_3, DPA.QS),
        ('TunedQ_sec', 'T-pca', 'q_tuned_ext', 'best:pca', MODELS_3, DPA.QS),
        ('TunedQ_sec', 'T-full', 'q_tuned_ext', 'best:full', MODELS_3, DPA.QS),
        ('TunedQ_sec', 'D-b025', 'q_tuned_ext', 'q_C1_b0.25', MODELS_3, DPA.QS),
        ('TunedQ_sec', 'U-rbf', 'q_C1_b1', 'rbf_tuned_base', MODELS_3, DPA.QS),
        ('TunedQ_sec', 'U-pool', 'q_C1_b1', 'best:pool', MODELS_3, DPA.QS),
        ('TunedQ_sec', 'U025-rbf', 'q_C1_b0.25', 'rbf_tuned_base', MODELS_3, DPA.QS),
        ('TunedQ_sec', 'U025-pool', 'q_C1_b0.25', 'best:pool', MODELS_3, DPA.QS),
        ('TunedQ_sec', 'Tb-rbf', 'q_tuned_base', 'rbf_tuned_base', MODELS_3, DPA.QS),
        ('TunedQ_sec', 'T-pool-6', 'q_tuned_ext', 'best:pool', bc_models, DPA.BC_QS),
        ('TunedQ_sec', 'U-pool-6', 'q_C1_b1', 'best:pool', bc_models, DPA.BC_QS),
    ]
    for hgrp, fam, fa, fb, mlist, qlist in tq_defs:
        for m in mlist:
            for q in qlist:
                va, _ = get_vec(fa, m, q)
                vb, pk = get_vec(fb, m, q)
                cells.append(dict(holm_group=hgrp, family=fam, model=m, q=q, first=fa, second=fb, a=va, b=vb, picks=pk))
    return cells


def summarize_cells(cells, prep, metric, ratio, G):
    rows, Pfam, Hgrp = [], {}, {}
    for c in cells:
        d = c['a'] - c['b']
        Pfam.setdefault(c['family'], []).append(d)
        Hgrp[c['family']] = c['holm_group']
        blo, bhi = DPA.seed_boot_ci(d, G)
        nlo, nhi, _ = DPA.nadeau_bengio(d, ratio)
        rows.append(dict(
            prep=prep, metric=metric, holm_group=c['holm_group'], family=c['family'],
            primary_11=c['family'] in DPA.PRIMARY_11, model=c['model'], q=c['q'],
            first=c['first'], second=c['second'], n_subsets=len(d),
            first_mean=float(c['a'].mean()), second_mean=float(c['b'].mean()),
            delta_mean=float(d.mean()), delta_sd=float(d.std(ddof=1)),
            wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
            p_signflip_two_sided=DPA.signflip_two(d), p_t=DPA.t_p(d),
            boot_lo90=blo, boot_hi90=bhi, nb_lo90=nlo, nb_hi90=nhi, picks=c['picks'],
        ))
    T = pd.DataFrame(rows)
    T['p_holm_family'] = T.groupby('family').p_signflip_two_sided.transform(lambda s: DPA.holm(s.to_numpy()))
    T['p_t_holm_family'] = T.groupby('family').p_t.transform(lambda s: DPA.holm(s.to_numpy()))
    T['verdict_raw'] = [DPA.cell_verdict(d, p) for d, p in zip(T.delta_mean, T.p_signflip_two_sided)]
    T['verdict_holm'] = [DPA.cell_verdict(d, p) for d, p in zip(T.delta_mean, T.p_holm_family)]
    T['verdict_t_holm'] = [DPA.cell_verdict(d, p) for d, p in zip(T.delta_mean, T.p_t_holm_family)]

    cnts = []
    for fam, g in T.groupby('family', sort=False):
        r = dict(
            prep=prep, metric=metric, holm_group=g.holm_group.iloc[0], family=fam,
            primary_11=fam in DPA.PRIMARY_11, n_cells=len(g), n_subsets=DPA.K_SUBSETS,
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
            floor_p_holm_family=min(1.0, len(g) * 2.0 / (2 ** DPA.K_SUBSETS)),
        )
        cnts.append(r)

    fl = []
    fam_vecs = {}
    for fam, dlist in Pfam.items():
        d = np.mean(dlist, axis=0)
        fam_vecs[fam] = d
        blo, bhi = DPA.seed_boot_ci(d, G)
        nlo, nhi, _ = DPA.nadeau_bengio(d, ratio)
        g = T[T.family == fam]
        first_lbl = 'q_C1_b1 / q_C1_b0.25' if fam.startswith('C-') else str(g['first'].iloc[0])
        fl.append(dict(
            prep=prep, metric=metric, holm_group=Hgrp[fam], family=fam,
            primary_11=fam in DPA.PRIMARY_11, first=first_lbl, second=str(g['second'].iloc[0]),
            n_cells=len(g), n_subsets=len(d),
            mean_first=float(g.first_mean.mean()), mean_second=float(g.second_mean.mean()),
            mean_delta=float(d.mean()), sd_over_subsets=float(d.std(ddof=1)),
            wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
            p_signflip_two_sided=DPA.signflip_two(d), p_t=DPA.t_p(d),
            boot_lo90=blo, boot_hi90=bhi, nb_lo90=nlo, nb_hi90=nhi,
            stored_s0_9_f1_verdict=DPA.STORED_S0_9.get(fam, ''),
            stored_s10_19_f1_verdict=DPA.STORED_S10_19.get(fam, ''),
        ))
    FL = pd.DataFrame(fl)
    FL['p_holm'] = FL.groupby('holm_group').p_signflip_two_sided.transform(lambda s: DPA.holm(s.to_numpy()))
    FL['verdict'] = [
        'ahead' if (p < DPA.ALPHA and lo > 0) else 'behind' if (p < DPA.ALPHA and hi < 0) else 'not separated'
        for p, lo, hi in zip(FL.p_holm, FL.boot_lo90, FL.boot_hi90)
    ]
    FL['level_within_0.01'] = [
        (v == 'not separated') and (lo > -DPA.LEVEL) and (hi < DPA.LEVEL) if metric == 'f1' else ''
        for v, lo, hi in zip(FL.verdict, FL.boot_lo90, FL.boot_hi90)
    ]
    FL['matches_stored_s0_9_f1'] = [
        (v == sv) if (metric == 'f1' and sv) else ''
        for v, sv in zip(FL.verdict, FL.stored_s0_9_f1_verdict)
    ]
    return T, pd.DataFrame(cnts), FL, fam_vecs


def main():
    pchk_path = os.path.join(PARTS_VIT, 'step3_vit_partition_check.json')
    eq_path = os.path.join(PARTS_VIT, 'full_pool_vit_equality_check.json')
    assert os.path.exists(pchk_path), f'missing {pchk_path}'
    assert os.path.exists(eq_path), f'missing {eq_path}'
    with open(pchk_path) as f:
        pinfo = json.load(f)
    with open(eq_path) as f:
        eq_info = json.load(f)

    U, F = load_combined_parts()
    ratio = float(U.n_test.mean() / U.n_train.mean())
    G = np.random.RandomState(0).randint(0, DPA.K_SUBSETS, size=(DPA.R_BOOT, DPA.K_SUBSETS))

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

    Ts, CNTs, FLs, RDs, BC18s = [], [], [], [], []
    fam_vecs = {}

    for prep in DPA.PREPS:
        for metric in DPA.METRICS:
            cells = build_family_cells_3enc(U, F, prep, metric, bc_models=MODELS_BC2)
            T, CNT, FL, fvecs = summarize_cells(cells, prep, metric, ratio, G)
            for fam, v in fvecs.items():
                fam_vecs[(prep, metric, fam)] = v
            Ts.append(T)
            CNTs.append(CNT)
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
                        reading=DPA.reading_label(u.verdict, t.verdict, dd.verdict),
                        role='primary' if (prep == 'train_only' and metric == 'f1' and ref == 'q_C1_b1') else 'sensitivity',
                    ))

            # 18-cell 3-encoder Band C sensitivity (all 3 encoders x {4,8,16} x 2 beta)
            cells_18 = build_family_cells_3enc(U, F, prep, metric, bc_models=MODELS_3)
            _, _, FL_18, _ = summarize_cells(cells_18, prep, metric, ratio, G)
            sub18 = FL_18[FL_18.family.isin(['C-pca', 'C-full', 'C-pooled', 'T-pool-6', 'U-pool-6'])].copy()
            sub18['family'] = sub18['family'].replace({
                'C-pca': 'C-pca-18', 'C-full': 'C-full-18', 'C-pooled': 'C-pooled-18',
                'T-pool-6': 'T-pool-9', 'U-pool-6': 'U-pool-9',
            })
            BC18s.append(sub18)

    T_all = pd.concat(Ts, ignore_index=True)
    CNT_all = pd.concat(CNTs, ignore_index=True)
    FL_all = pd.concat(FLs, ignore_index=True)
    RD_all = pd.DataFrame(RDs)
    BC18_all = pd.concat(BC18s, ignore_index=True)

    vc_rows = []
    fam_order = list(FL_all[(FL_all.prep == 'train_only') & (FL_all.metric == 'f1')].family)
    for metric in DPA.METRICS:
        for fam in fam_order:
            d_to = fam_vecs[('train_only', metric, fam)]
            d_tr = fam_vecs[('transductive', metric, fam)]
            diff = d_to - d_tr
            blo, bhi = DPA.seed_boot_ci(diff, G)
            v_to = FL_all[(FL_all.prep == 'train_only') & (FL_all.metric == metric) & (FL_all.family == fam)].iloc[0]
            v_tr = FL_all[(FL_all.prep == 'transductive') & (FL_all.metric == metric) & (FL_all.family == fam)].iloc[0]
            vc_rows.append(dict(
                metric=metric, family=fam, primary_11=fam in DPA.PRIMARY_11,
                train_only_delta=float(d_to.mean()), transductive_delta=float(d_tr.mean()),
                diff_train_only_minus_transductive=float(diff.mean()),
                boot_lo90=blo, boot_hi90=bhi, p_signflip_two_sided=DPA.signflip_two(diff),
                verdict_train_only=v_to.verdict, verdict_transductive=v_tr.verdict,
                same_verdict=bool(v_to.verdict == v_tr.verdict),
            ))
    VC = pd.DataFrame(vc_rows)

    # Side-by-side comparison vs read-only 2-encoder disjoint-pool results
    FL_2enc = pd.read_csv(os.path.join(DP_DIR, 'family_level.csv'))
    with open(os.path.join(DP_DIR, 'decision.json')) as f:
        dec_2enc = json.load(f)

    cmp_rows = []
    for prep in DPA.PREPS:
        for metric in DPA.METRICS:
            s3 = FL_all[(FL_all.prep == prep) & (FL_all.metric == metric)].set_index('family')
            s2 = FL_2enc[(FL_2enc.prep == prep) & (FL_2enc.metric == metric)].set_index('family')
            for fam in fam_order:
                r3, r2 = s3.loc[fam], s2.loc[fam]
                cmp_rows.append(dict(
                    prep=prep, metric=metric, holm_group=r3.holm_group, family=fam,
                    primary_11=bool(r3.primary_11),
                    n_cells_3enc=int(r3.n_cells), mean_delta_3enc=float(r3.mean_delta),
                    boot_lo90_3enc=float(r3.boot_lo90), boot_hi90_3enc=float(r3.boot_hi90),
                    p_holm_3enc=float(r3.p_holm), verdict_3enc=str(r3.verdict),
                    n_cells_2enc=int(r2.n_cells), mean_delta_2enc=float(r2.mean_delta),
                    boot_lo90_2enc=float(r2.boot_lo90), boot_hi90_2enc=float(r2.boot_hi90),
                    p_holm_2enc=float(r2.p_holm), verdict_2enc=str(r2.verdict),
                    same_verdict_3enc_vs_2enc=bool(r3.verdict == r2.verdict),
                    stored_s0_9_f1_verdict=DPA.STORED_S0_9.get(fam, ''),
                    stored_s10_19_f1_verdict=DPA.STORED_S10_19.get(fam, ''),
                ))
    CMP = pd.DataFrame(cmp_rows)

    prim = FL_all[(FL_all.prep == 'train_only') & (FL_all.metric == 'f1') & (FL_all.family.isin(DPA.PRIMARY_11))].copy()
    changed = []
    for r in prim.itertuples():
        if r.verdict != DPA.STORED_S0_9[r.family]:
            changed.append(dict(
                family=r.family,
                holm_group=r.holm_group,
                disjoint_3enc_verdict=r.verdict,
                stored_s0_9_verdict=DPA.STORED_S0_9[r.family],
                stored_s10_19_verdict=DPA.STORED_S10_19.get(r.family, ''),
                mean_delta=round(float(r.mean_delta), 6),
                boot_lo90=round(float(r.boot_lo90), 6),
                boot_hi90=round(float(r.boot_hi90), 6),
                p_holm=round(float(r.p_holm), 6),
            ))
    outcome = 'HOLDS' if len(changed) == 0 else 'PARTLY'

    tr_prim = FL_all[(FL_all.prep == 'transductive') & (FL_all.metric == 'f1') & (FL_all.family.isin(DPA.PRIMARY_11))]
    tr_changed = [r.family for r in tr_prim.itertuples() if r.verdict != DPA.STORED_S0_9[r.family]]

    T_all.to_csv(os.path.join(HERE, 'cells.csv'), index=False)
    CNT_all.to_csv(os.path.join(HERE, 'counts.csv'), index=False)
    FL_all.to_csv(os.path.join(HERE, 'family_level.csv'), index=False)
    RD_all.to_csv(os.path.join(HERE, 'reading.csv'), index=False)
    VC.to_csv(os.path.join(HERE, 'variant_comparison.csv'), index=False)
    CMP.to_csv(os.path.join(HERE, 'comparison_3enc_vs_2enc.csv'), index=False)
    BC18_all.to_csv(os.path.join(HERE, 'band_c_18cell_sensitivity.csv'), index=False)

    # Addendum B: explicit summary of all 10 refitted Band C classical candidates across 3 encoders x 18 subsets
    bc_cand_rows = []
    for prep in DPA.PREPS:
        Up = U[U.prep == prep]
        for m in MODELS_3:
            for c in DPA.BC:
                gf = F[(F.model == m) & (F.classifier == 'full:' + c)]
                bc_cand_rows.append(dict(
                    prep=prep, model=m, q='full', classifier='full:' + c, n_subsets=len(gf),
                    mean_test_f1=float(gf.test_f1.mean()), sd_test_f1=float(gf.test_f1.std(ddof=1)),
                    mean_test_auc=float(gf.test_auc.mean()), mean_cv_f1=float(gf.cv_f1.mean()),
                ))
                for q in DPA.QS:
                    gp = Up[(Up.model == m) & (Up.q == q) & (Up.classifier == 'pca:' + c)]
                    bc_cand_rows.append(dict(
                        prep=prep, model=m, q=str(q), classifier='pca:' + c, n_subsets=len(gp),
                        mean_test_f1=float(gp.test_f1.mean()), sd_test_f1=float(gp.test_f1.std(ddof=1)),
                        mean_test_auc=float(gp.test_auc.mean()), mean_cv_f1=float(gp.cv_f1.mean()),
                    ))
    pd.DataFrame(bc_cand_rows).to_csv(os.path.join(HERE, 'band_c_candidates_summary.csv'), index=False)


    decision = dict(
        status='COMPLETE',
        role='post hoc',
        units_expected=1242,
        units_loaded=int(792 + 36 + 396 + 18),
        units_2enc_readonly=828,
        units_vit_new=414,
        partition=pinfo,
        vit_equality_check=eq_info['full_overlap_equality'],
        primary_arm='train_only',
        primary_metric='f1',
        primary_families=DPA.PRIMARY_11,
        outcome_3enc=outcome,
        n_matched_primary_11_3enc=int(len(DPA.PRIMARY_11) - len(changed)),
        n_total_primary_11=len(DPA.PRIMARY_11),
        changed_families_3enc=changed,
        outcome_2enc_side_by_side=dec_2enc['outcome'],
        n_matched_primary_11_2enc=dec_2enc['n_matched_primary_11'],
        changed_families_2enc=dec_2enc['changed_families'],
        transductive_f1_matched_primary_11_3enc=int(len(DPA.PRIMARY_11) - len(tr_changed)),
        transductive_f1_changed_families_3enc=tr_changed,
    )
    with open(os.path.join(HERE, 'decision.json'), 'w') as f:
        json.dump(decision, f, indent=2)

    eq_s = eq_info['full_overlap_equality']
    lines = [
        '# 3-encoder (33-cell) disjoint-pool bands summary (post hoc)',
        '',
        f"- **3-encoder outcome (`train_only`, test F1, 11 primary families vs stored seeds 0-9)**: **{outcome}** (`{decision['n_matched_primary_11_3enc']}/{len(DPA.PRIMARY_11)}` matched)",
        f"- **2-encoder outcome side by side (`results/2026-11_bands_disjoint_pool/`)**: **{dec_2enc['outcome']}** (`{dec_2enc['n_matched_primary_11']}/{len(DPA.PRIMARY_11)}` matched)",
        f"- **ViT-B/32 full-overlap equality check**: `n = {eq_s['n_checked']}`, `max_abs_diff = {eq_s['max_abs_diff']:.6f}`, `mean_abs_diff = {eq_s['mean_abs_diff']:.6f}`, `min_cosine = {eq_s['min_cosine']:.6f}`, `mean_cosine = {eq_s['mean_cosine']:.7f}`",
        '',
        '## Primary `train_only` test F1 and AUC (3 encoders / 33 cells vs 2 encoders / 22 cells)',
        '',
        '| Group | Family | Primary? | 3-enc Cells | 3-enc F1 diff [90% CI] | 3-enc Holm p | 3-enc F1 Verdict | 2-enc F1 diff (Verdict) | Stored s0-9 / s10-19 | 3-enc AUC diff [90% CI] | 3-enc AUC Verdict |',
        '|---|---|---|---|---|---|---|---|---|---|---|',
    ]
    f1_3 = FL_all[(FL_all.prep == 'train_only') & (FL_all.metric == 'f1')].set_index('family')
    auc_3 = FL_all[(FL_all.prep == 'train_only') & (FL_all.metric == 'auc')].set_index('family')
    f1_2 = FL_2enc[(FL_2enc.prep == 'train_only') & (FL_2enc.metric == 'f1')].set_index('family')
    for fam in fam_order:
        r3, a3, r2 = f1_3.loc[fam], auc_3.loc[fam], f1_2.loc[fam]
        lines.append(
            f"| `{r3.holm_group}` | `{fam}` | {'Yes' if r3.primary_11 else 'No'} | {int(r3.n_cells)} | "
            f"`{r3.mean_delta:+.4f} [{r3.boot_lo90:+.4f}, {r3.boot_hi90:+.4f}]` | `{r3.p_holm:.4f}` | "
            f"**{r3.verdict}** | `{r2.mean_delta:+.4f}` ({r2.verdict}) | "
            f"{r3.stored_s0_9_f1_verdict} / {r3.stored_s10_19_f1_verdict or 'n/a'} | "
            f"`{a3.mean_delta:+.4f} [{a3.boot_lo90:+.4f}, {a3.boot_hi90:+.4f}]` | {a3.verdict} |"
        )
    text = '\n'.join(lines) + '\n'
    assert chr(8212) not in text and chr(8211) not in text
    with open(os.path.join(HERE, 'summary.md'), 'w') as f:
        f.write(text)
    print(f"vit_aggregate complete: 3enc={outcome} ({decision['n_matched_primary_11_3enc']}/11) vs 2enc={dec_2enc['outcome']} ({dec_2enc['n_matched_primary_11']}/11)", flush=True)


if __name__ == '__main__':
    main()
