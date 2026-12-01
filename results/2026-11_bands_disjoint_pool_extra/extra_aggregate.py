#!/usr/bin/env python
"""extra_aggregate.py: aggregate production parts of results/2026-11_bands_disjoint_pool_extra/.

Reads parts/ ONLY (never smoke/). Verifies 100 percent completeness per included encoder,
cross-checks step0_partition_check.json and fold_sig against results/2026-11_bands_disjoint_pool/
(and results/2026-11_bands_disjoint_pool_vit/ when ViT-B/32 is present), and computes all
Section 4 and Table 1 extra tables (post hoc):
  1. Pipeline pitfalls (trace-normalised train kernel + unweighted linear SVM collapse)
  2. Absolute F1/AUC levels beside every Table 1 / Supp Table 1 difference + scale SD checks
  3. Band B / Band A / Band C PCA / Tuned-Q equivalence tests (0.01, 0.02, 0.03 + 0.05 post hoc)
     and updated 11-row paper equivalence table
  4. Band C PCA equivalence at 0.02 + classical model selection counts + T-pool/W-pool by q
  5. Wide-grid tuned quantum arm + equal-grid T-rbf contrasts + grid edges, plateau, cap, nocap,
     and train_only vs transductive Bands A & B Rule-P check
  6. Kernel geometry g(RBF->Q), g(linear->Q), g(Q->RBF), s_K, effective rank, KTA
  7. Entanglement / CNOT removal (noCX vs entangled) AUC and F1 changes
  8. Pre-registered 9-vs-9 split-half replication check (SPLIT_HALF_SEED = 20261126)

Imports stored statistics without modifying any stored file. Aggregates only; zero em dashes.
"""
import argparse
import glob
import importlib.util
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
PARTS = os.path.join(HERE, 'parts')
DP_PARTS = os.path.join(RESULTS, '2026-11_bands_disjoint_pool', 'parts')
VIT_DIR = os.path.join(RESULTS, '2026-11_bands_disjoint_pool_vit')
PAPER_EQ_CSV = os.path.join(RESULTS, '2026-11_method_equivalence', 'x4', 'paper_rows_x4.csv')

ALL_MODELS = ['medsiglip-v2', 'rad-dino', 'vit-b32-timm']
CORE_MODELS = ['medsiglip-v2', 'rad-dino']
QS = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
BC_QS = [4, 8, 16]
S8_QS = [8, 12, 16]
PREPS = ['train_only', 'transductive']
METRICS = ['f1', 'auc']
K_SUBSETS = 18
SUBSETS = list(range(K_SUBSETS))
HALF_A = [3, 6, 8, 10, 12, 13, 15, 16, 17]
HALF_B = [0, 1, 2, 4, 5, 7, 9, 11, 14]
BC = ['logreg', 'svm_rbf', 'rf', 'hgb', 'mlp']

UNIT_CLASSIFIERS = [
    'qsvm_paper_unbal', 'qsvm_paper_bal', 'qsvm_unbal', 'q_C1_b1', 'q_C1_b0.25',
    'svm_linear_unbal', 'svm_linear_bal', 'svm_rbf_unbal', 'svm_rbf_bal', 'logreg_bal',
    'q_base', 'q_rep', 'q_wide', 'rbf_rep', 'rbf_ext', 'rbf_wide42', 'rbf_wide',
    'nocx_C1_b1', 'nocx_C1_b0.25', 'nocx_base', 'nocx_rep', 'q_s8auc', 'nocx_s8auc',
]

R_BOOT_FAM = 2000
R_BOOT_EQ = 10000
ALPHA = 0.05
MARGINS_PRE = [0.01, 0.02, 0.03]
MARGINS_ALL = [0.01, 0.02, 0.03, 0.05]
RULE_P_FAMS = ['A', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6']


def load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(RESULTS, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BH = load_script('bands_holm_analyze', '2026-11_bands_holm/analyze.py')
TQ_ANA = load_script('tq_analyze', '2026-11_bands_tuned_quantum/analyze.py')
X4 = load_script('x4_extend', '2026-11_method_equivalence/x4_extend.py')

signflip_two = BH.signflip_two
holm = BH.holm
cell_verdict = BH.verdict
t_p = BH.t_p
nadeau_bengio = BH.nadeau_bengio
md = BH.md
reading_label = TQ_ANA.reading_label
tost_t = X4.tost_t


# ----------------------------------------------------------------------------- exact statistics
_SIGN_CACHE = {}


def _sign_matrix_chunks(n, chunk=65536):
    """Yield chunks of all 2^n sign vectors in {-1, +1}^n."""
    total = 1 << n
    bit_pos = np.arange(n, dtype=np.uint32)
    for start in range(0, total, chunk):
        end = min(total, start + chunk)
        idx = np.arange(start, end, dtype=np.uint32)[:, None]
        yield (((idx >> bit_pos) & 1).astype(np.float64) * 2.0 - 1.0)


def signflip_one(u):
    """Exact one-sided sign-flip p-value for H0: symmetric about 0 vs mean(u) > 0 (exact 2^n)."""
    u = np.asarray(u, dtype=np.float64)
    n = len(u)
    assert n <= 20, f'n={n} too large for exact enumeration'
    if n not in _SIGN_CACHE:
        total = 1 << n
        bit_pos = np.arange(n, dtype=np.uint32)
        idx = np.arange(total, dtype=np.uint32)[:, None]
        _SIGN_CACHE[n] = (((idx >> bit_pos) & 1).astype(np.float64) * 2.0 - 1.0)
    S = _SIGN_CACHE[n]
    obs = float(u.sum())
    ge = int(np.sum((S @ u) >= obs - 1e-12))
    return float(ge / (1 << n))


def tost_signflip(d, delta):
    """Exact 2^n sign-flip TOST p-value for |mean(d)| < delta."""
    d = np.asarray(d, dtype=np.float64)
    return float(max(signflip_one(d + delta), signflip_one(delta - d)))


def boot_ci(d, G):
    d = np.asarray(d, dtype=np.float64)
    bm = d[G].mean(axis=1)
    return float(np.percentile(bm, 5)), float(np.percentile(bm, 95))


def fam_verdict(mean_d, lo90, hi90, p_holm):
    if p_holm < ALPHA and lo90 > 0 and mean_d > 0:
        return 'ahead'
    if p_holm < ALPHA and hi90 < 0 and mean_d < 0:
        return 'behind'
    return 'not separated'


# ----------------------------------------------------------------------------- loaders
def verify_partition_json():
    path = os.path.join(HERE, 'step0_partition_check.json')
    assert os.path.exists(path), f'missing {path}'
    with open(path) as f:
        info = json.load(f)
    assert info['n_subsets'] == K_SUBSETS
    assert info['assigned_patients'] == K_SUBSETS * 2370
    assert info['max_pairwise_patient_overlap'] == 0
    assert info['total_pairwise_patient_overlap'] == 0
    assert info['half_a'] == HALF_A and info['half_b'] == HALF_B
    return info


def load_extra_parts(require_vit=False):
    u_files = sorted(glob.glob(os.path.join(PARTS, 'unit_*.csv')))
    g_files = sorted(glob.glob(os.path.join(PARTS, 'grid_*.csv')))
    m_files = sorted(glob.glob(os.path.join(PARTS, 'geom_*.csv')))
    assert len(u_files) > 0, f'no unit_*.csv found in {PARTS}'
    U = pd.concat([pd.read_csv(f) for f in u_files], ignore_index=True)
    G = pd.concat([pd.read_csv(f) for f in g_files], ignore_index=True)
    M = pd.concat([pd.read_csv(f) for f in m_files], ignore_index=True)
    U['bw_label'] = U['bw_label'].fillna('').astype(str)
    G['bw_label'] = G['bw_label'].fillna('').astype(str)

    present = sorted(U['model'].unique().tolist())
    assert 'medsiglip-v2' in present and 'rad-dino' in present, f'missing core encoders: {present}'
    has_vit = 'vit-b32-timm' in present
    if require_vit:
        assert has_vit, 'vit-b32-timm required but missing from parts/'
    encoders = ALL_MODELS if has_vit else CORE_MODELS
    expected_units = len(encoders) * len(QS) * K_SUBSETS * len(PREPS)
    assert len(u_files) == expected_units, f'expected {expected_units} unit files, found {len(u_files)}'
    assert len(g_files) == expected_units, f'expected {expected_units} grid files, found {len(g_files)}'
    assert len(m_files) == expected_units, f'expected {expected_units} geom files, found {len(m_files)}'

    assert not U.duplicated(['prep', 'model', 'q', 'subset', 'classifier']).any(), 'duplicate rows in unit parts'
    assert not G.duplicated(['prep', 'model', 'q', 'subset', 'arm', 'C', 'bw_label']).any(), 'duplicate rows in grid parts'
    assert not M.duplicated(['prep', 'model', 'q', 'subset', 'lambda_rel']).any(), 'duplicate rows in geom parts'

    for prep in PREPS:
        sub = U[U.prep == prep]
        n = sub.groupby(['model', 'q']).subset.nunique()
        assert len(n) == len(encoders) * len(QS) and (n == K_SUBSETS).all(), f'{prep}: incomplete unit grid'
    assert (U.groupby(['prep', 'model', 'q', 'subset']).classifier.apply(lambda s: sorted(s) == sorted(UNIT_CLASSIFIERS))).all(), 'missing classifier in a unit'
    assert (G.groupby(['prep', 'model', 'q', 'subset', 'arm']).size().unstack().to_numpy() == [42, 49]).all(), 'incomplete grid surface'
    assert (M.groupby(['prep', 'model', 'q', 'subset']).lambda_rel.nunique() == 4).all(), 'incomplete geometry lambdas'
    assert (U.groupby(['model', 'subset']).fold_sig.nunique() == 1).all(), 'fold_sig mismatch within (model, subset)'
    return U, G, M, encoders


def load_bandc_sources(encoders, U_extra, use_local_bandc=False):
    """Load Band C classical candidates (pca:* and full:*) and cross-check fold_sig and overlapping arms."""
    if use_local_bandc:
        c_files = sorted(glob.glob(os.path.join(PARTS, 'bandc_cell_*.csv')))
        f_files = sorted(glob.glob(os.path.join(PARTS, 'bandc_full_*.csv')))
        assert c_files and f_files, 'use_local_bandc requested but bandc_*.csv missing'
        C_df = pd.concat([pd.read_csv(f) for f in c_files], ignore_index=True)
        F_df = pd.concat([pd.read_csv(f) for f in f_files], ignore_index=True)
        return C_df, F_df, {'source': 'local_bandc'}

    # Core 2 encoders from results/2026-11_bands_disjoint_pool/parts/
    dp_cell_files = sorted(glob.glob(os.path.join(DP_PARTS, 'cell_*.csv')))
    dp_full_files = sorted(glob.glob(os.path.join(DP_PARTS, 'full_*.csv')))
    assert len(dp_cell_files) == 792 and len(dp_full_files) == 36, (len(dp_cell_files), len(dp_full_files))
    dp_cell = pd.concat([pd.read_csv(f) for f in dp_cell_files], ignore_index=True)
    dp_full = pd.concat([pd.read_csv(f) for f in dp_full_files], ignore_index=True)

    cell_frames = [dp_cell]
    full_frames = [dp_full]
    sources = {'core2': DP_PARTS}

    if 'vit-b32-timm' in encoders:
        vit_parts = os.path.join(VIT_DIR, 'parts')
        vit_all = os.path.join(VIT_DIR, 'all_results.csv')
        vc_files = sorted(glob.glob(os.path.join(vit_parts, 'cell_*vit*.csv')))
        vf_files = sorted(glob.glob(os.path.join(vit_parts, 'full_*vit*.csv')))
        if len(vc_files) == 396 and len(vf_files) == 18:
            cell_frames.append(pd.concat([pd.read_csv(f) for f in vc_files], ignore_index=True))
            full_frames.append(pd.concat([pd.read_csv(f) for f in vf_files], ignore_index=True))
            sources['vit'] = vit_parts
        elif os.path.exists(vit_all):
            va = pd.read_csv(vit_all)
            va = va[va.model.isin(['vit-b32-timm', 'vit-patch32-cls'])].copy()
            va['model'] = 'vit-b32-timm'
            cell_frames.append(va[va.prep != 'full'].assign(q=lambda d: d.q.astype(int)))
            full_frames.append(va[va.prep == 'full'])
            sources['vit'] = vit_all
        else:
            raise AssertionError(f'vit-b32-timm present in extra parts/ but Band C source missing in {VIT_DIR}')

    C_all = pd.concat(cell_frames, ignore_index=True)
    F_all = pd.concat(full_frames, ignore_index=True)
    C_all['model'] = C_all['model'].replace({'vit-patch32-cls': 'vit-b32-timm'})
    F_all['model'] = F_all['model'].replace({'vit-patch32-cls': 'vit-b32-timm'})
    C_all = C_all[C_all.model.isin(encoders)].copy()
    F_all = F_all[F_all.model.isin(encoders)].copy()

    # Cross-check fold_sig and overlapping classifiers against U_extra
    fs_ext = U_extra.groupby(['model', 'subset']).fold_sig.first()
    fs_ref = C_all.groupby(['model', 'subset']).fold_sig.first()
    for key in fs_ext.index:
        assert key in fs_ref.index, f'missing {key} in reference Band C parts'
        assert fs_ext.loc[key] == fs_ref.loc[key], f'fold_sig mismatch on {key}: {fs_ext.loc[key]} vs {fs_ref.loc[key]}'

    overlap_map = [
        ('qsvm_unbal', 'qsvm_unbal'),
        ('q_C1_b1', 'q_C1_b1'),
        ('q_C1_b0.25', 'q_C1_b0.25'),
        ('svm_linear_unbal', 'svm_linear_unbal'),
        ('svm_linear_bal', 'svm_linear_bal'),
        ('svm_rbf_unbal', 'svm_rbf_unbal'),
        ('svm_rbf_bal', 'svm_rbf_bal'),
        ('q_base', 'q_tuned_base'),
        ('q_rep', 'q_tuned_ext'),
        ('rbf_rep', 'rbf_tuned_base'),
        ('rbf_ext', 'rbf_tuned_ext'),
    ]
    xcheck = {'fold_sig_exact_match': True, 'sources': sources, 'max_abs_f1_diff': {}}
    idx_cols = ['prep', 'model', 'q', 'subset']
    for c_ext, c_ref in overlap_map:
        a = U_extra[U_extra.classifier == c_ext].set_index(idx_cols)['test_f1']
        b = C_all[C_all.classifier == c_ref].set_index(idx_cols)['test_f1']
        common = a.index.intersection(b.index)
        if len(common) > 0:
            diff = float(np.max(np.abs(a.loc[common] - b.loc[common])))
            xcheck['max_abs_f1_diff'][f'{c_ext}_vs_{c_ref}'] = diff
            if c_ext in ('qsvm_unbal', 'q_C1_b1', 'q_C1_b0.25', 'svm_linear_unbal', 'svm_linear_bal', 'svm_rbf_unbal', 'svm_rbf_bal'):
                assert diff < 1e-9, f'fixed model mismatch {c_ext}: {diff}'

    C_pca = C_all[C_all.classifier.str.startswith('pca:')].copy()
    F_full = F_all[F_all.classifier.str.startswith('full:')].copy()
    return C_pca, F_full, xcheck


# ----------------------------------------------------------------------------- helpers for families
def compute_best_classical(C_pca, F_full, encoders, prep):
    """Per (model, q, subset), select best pca / full / pool by CV F1 (pca before full, then BC order)."""
    cp = C_pca[(C_pca.prep == prep) & (C_pca.model.isin(encoders))].set_index(['model', 'q', 'subset', 'classifier'])[['test_f1', 'test_auc', 'cv_f1']].sort_index()
    ff = F_full[F_full.model.isin(encoders)].set_index(['model', 'subset', 'classifier'])[['test_f1', 'test_auc', 'cv_f1']].sort_index()
    best = {}
    for m in encoders:
        for q in QS:
            for k in SUBSETS:
                pca_c = [(float(cp.loc[(m, q, k, 'pca:' + c), 'cv_f1']), ('pca', 'pca:' + c)) for c in BC]
                full_c = [(float(ff.loc[(m, k, 'full:' + c), 'cv_f1']), ('full', 'full:' + c)) for c in BC]
                pool_c = pca_c + full_c
                for tag, lst in (('pca', pca_c), ('full', full_c), ('pool', pool_c)):
                    best[(tag, m, q, k)] = lst[int(np.argmax([x[0] for x in lst]))][1]
    return cp, ff, best


def evaluate_family_specs(U, C_pca, F_full, encoders, enc_tag, prep, metric, subset_ids, subset_tag, specs, G_boot, ratio):
    """Evaluate a list of (holm_group, family, first_spec, second_spec, q_list, is_bandc_both_betas) specs."""
    col = 'test_' + metric
    Up = U[(U.prep == prep) & (U.model.isin(encoders))].set_index(['model', 'q', 'subset', 'classifier'])[col].sort_index()
    cp, ff, best = compute_best_classical(C_pca, F_full, encoders, prep)

    def get_vec(spec, m, q):
        vals, picks = [], []
        for k in subset_ids:
            if spec.startswith('best:'):
                kind, cname = best[(spec[5:], m, q, k)]
                v = float(ff.loc[(m, k, cname), col]) if kind == 'full' else float(cp.loc[(m, q, k, cname), col])
                picks.append(cname)
            elif spec.startswith('pca:'):
                v = float(cp.loc[(m, q, k, spec), col])
            else:
                v = float(Up.loc[(m, q, k, spec)])
            vals.append(v)
        pk = ''
        if picks:
            vc = pd.Series(picks).value_counts()
            pk = ' '.join(f'{c}={n}' for c, n in vc.items())
        return np.asarray(vals, dtype=np.float64), pk

    cell_rows = []
    fam_dlists = {}
    fam_meta = {}
    for hgrp, fam, fa, fb, qlist, both_b in specs:
        fam_meta[fam] = (hgrp, fa, fb)
        for m in encoders:
            for q in qlist:
                q_arms = ('q_C1_b1', 'q_C1_b0.25') if both_b else (fa,)
                for qa in q_arms:
                    va, _ = get_vec(qa, m, q)
                    vb, pk = get_vec(fb, m, q)
                    d = va - vb
                    fam_dlists.setdefault(fam, []).append(d)
                    blo, bhi = boot_ci(d, G_boot)
                    nlo, nhi, _ = nadeau_bengio(d, ratio)
                    cell_rows.append(dict(
                        encoder_set=enc_tag, subset_set=subset_tag, prep=prep, metric=metric,
                        holm_group=hgrp, family=fam, model=m, q=q, first=qa, second=fb,
                        n_subsets=len(d), first_mean=float(va.mean()), second_mean=float(vb.mean()),
                        delta_mean=float(d.mean()), delta_sd=float(d.std(ddof=1)),
                        wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
                        p_signflip_two_sided=signflip_two(d), p_t=t_p(d),
                        boot_lo90=blo, boot_hi90=bhi, nb_lo90=nlo, nb_hi90=nhi, picks=pk,
                    ))

    T = pd.DataFrame(cell_rows)
    T['p_holm_family'] = T.groupby('family').p_signflip_two_sided.transform(lambda s: holm(s.to_numpy()))
    T['verdict_raw'] = [cell_verdict(d, p) for d, p in zip(T.delta_mean, T.p_signflip_two_sided)]
    T['verdict_holm'] = [cell_verdict(d, p) for d, p in zip(T.delta_mean, T.p_holm_family)]

    fl_rows = []
    for fam, dlist in fam_dlists.items():
        hgrp, fa, fb = fam_meta[fam]
        d = np.mean(dlist, axis=0)
        blo, bhi = boot_ci(d, G_boot)
        nlo, nhi, _ = nadeau_bengio(d, ratio)
        g = T[T.family == fam]
        fl_rows.append(dict(
            encoder_set=enc_tag, subset_set=subset_tag, prep=prep, metric=metric,
            holm_group=hgrp, family=fam, first=fa, second=fb,
            n_cells=len(g), n_subsets=len(d),
            mean_first=float(g.first_mean.mean()), mean_second=float(g.second_mean.mean()),
            mean_delta=float(d.mean()), sd_subset_delta=float(d.std(ddof=1)),
            min_cell_delta=float(g.delta_mean.min()), max_cell_delta=float(g.delta_mean.max()),
            wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
            cells_pos=int((g.delta_mean > 0).sum()), cells_neg=int((g.delta_mean < 0).sum()),
            cells_ahead_raw=int((g.verdict_raw == 'ahead').sum()),
            cells_behind_raw=int((g.verdict_raw == 'behind').sum()),
            cells_ahead_holm=int((g.verdict_holm == 'ahead').sum()),
            cells_behind_holm=int((g.verdict_holm == 'behind').sum()),
            p_signflip_two_sided=signflip_two(d), p_t=t_p(d),
            boot_lo90=blo, boot_hi90=bhi, nb_lo90=nlo, nb_hi90=nhi,
            level_within_0_01=bool(blo > -0.01 and bhi < 0.01),
        ))
    FL = pd.DataFrame(fl_rows)
    FL['p_holm'] = FL.groupby('holm_group').p_signflip_two_sided.transform(lambda s: holm(s.to_numpy()))
    FL['verdict'] = [fam_verdict(d, lo, hi, p) for d, lo, hi, p in zip(FL.mean_delta, FL.boot_lo90, FL.boot_hi90, FL.p_holm)]
    return T, FL


# ----------------------------------------------------------------------------- block builders
def build_pitfalls(U, encoders):
    """Block 1: Pitfall 1 (train/trace scaling) and Pitfall 2 (unweighted linear SVM collapse)."""
    enc_groups = [(m, [m]) for m in encoders] + [('2enc', CORE_MODELS)]
    if len(encoders) == 3:
        enc_groups.append(('3enc', ALL_MODELS))

    p1_rows, p2_rows = [], []
    p1_clfs = ['qsvm_paper_unbal', 'qsvm_unbal', 'qsvm_paper_bal', 'q_C1_b1']
    p2_clfs = ['svm_linear_unbal', 'svm_linear_bal', 'qsvm_unbal', 'q_C1_b1', 'svm_rbf_unbal', 'svm_rbf_bal', 'logreg_bal']

    for prep in PREPS:
        Up = U[U.prep == prep]
        for eg_name, eg_models in enc_groups:
            sub = Up[Up.model.isin(eg_models)]
            for cname in p1_clfs:
                sc = sub[sub.classifier == cname]
                for q in QS:
                    sq = sc[sc.q == q]
                    smean = sq.groupby('subset').test_f1.mean()
                    p1_rows.append(dict(
                        prep=prep, encoder_group=eg_name, q=str(q), classifier=cname,
                        n_fits=len(sq),
                        mean_test_f1=float(sq.test_f1.mean()), sd_subset_test_f1=float(smean.std(ddof=1)),
                        mean_train_f1=float(sq.train_f1.mean()),
                        mean_test_auc=float(sq.test_auc.mean()),
                        share_no_pos_pred=float(sq.no_pos_pred.mean()),
                        share_collapse=float(sq.collapse.mean()),
                    ))
                smean_all = sc.groupby('subset').test_f1.mean()
                p1_rows.append(dict(
                    prep=prep, encoder_group=eg_name, q='mean', classifier=cname,
                    n_fits=len(sc),
                    mean_test_f1=float(sc.test_f1.mean()), sd_subset_test_f1=float(smean_all.std(ddof=1)),
                    mean_train_f1=float(sc.train_f1.mean()),
                    mean_test_auc=float(sc.test_auc.mean()),
                    share_no_pos_pred=float(sc.no_pos_pred.mean()),
                    share_collapse=float(sc.collapse.mean()),
                ))
            for cname in p2_clfs:
                sc = sub[sub.classifier == cname]
                smean_all = sc.groupby('subset').test_f1.mean()
                p2_rows.append(dict(
                    prep=prep, encoder_group=eg_name, classifier=cname,
                    n_fits=len(sc),
                    n_no_pos_pred=int(sc.no_pos_pred.sum()),
                    share_no_pos_pred=float(sc.no_pos_pred.mean()),
                    n_collapse=int(sc.collapse.sum()),
                    share_collapse=float(sc.collapse.mean()),
                    mean_test_f1=float(sc.test_f1.mean()), sd_subset_test_f1=float(smean_all.std(ddof=1)),
                    mean_train_f1=float(sc.train_f1.mean()),
                    mean_test_auc=float(sc.test_auc.mean()),
                ))
    return pd.DataFrame(p1_rows), pd.DataFrame(p2_rows)


def build_arm_levels(U, C_pca, F_full, enc_sets):
    """Block 2a: absolute F1 and AUC levels + collapse counts for every arm."""
    rows = []
    subset_groups = [('full18', SUBSETS), ('half_a', HALF_A), ('half_b', HALF_B)]
    for enc_tag, encs in enc_sets:
        for prep in PREPS:
            Up = U[(U.prep == prep) & (U.model.isin(encs))]
            cp, ff, best = compute_best_classical(C_pca, F_full, encs, prep)
            for stag, sids in subset_groups:
                Us = Up[Up.subset.isin(sids)]
                for cname in UNIT_CLASSIFIERS:
                    sc = Us[Us.classifier == cname]
                    sf1 = sc.groupby('subset').test_f1.mean()
                    sauc = sc.groupby('subset').test_auc.mean()
                    rows.append(dict(
                        encoder_set=enc_tag, subset_set=stag, prep=prep, classifier=cname, q_grid='all_11q',
                        n_fits=len(sc),
                        mean_test_f1=float(sc.test_f1.mean()), sd_subset_f1=float(sf1.std(ddof=1)),
                        mean_test_auc=float(sc.test_auc.mean()), sd_subset_auc=float(sauc.std(ddof=1)),
                        mean_train_f1=float(sc.train_f1.mean()) if sc.train_f1.notna().any() else np.nan,
                        n_no_pos_pred=int(sc.no_pos_pred.sum()), share_no_pos_pred=float(sc.no_pos_pred.mean()),
                        n_collapse=int(sc.collapse.sum()), share_collapse=float(sc.collapse.mean()),
                    ))
                # Selected classical arms (best:pca, best:full, best:pool) on all_11q and q4_8_16
                for qtag, qlist in (('all_11q', QS), ('q4_8_16', BC_QS)):
                    for btag in ('pca', 'full', 'pool'):
                        f1s, aucs = {}, {}
                        for k in sids:
                            vf1, vauc = [], []
                            for m in encs:
                                for q in qlist:
                                    kind, cname = best[(btag, m, q, k)]
                                    if kind == 'full':
                                        vf1.append(float(ff.loc[(m, k, cname), 'test_f1']))
                                        vauc.append(float(ff.loc[(m, k, cname), 'test_auc']))
                                    else:
                                        vf1.append(float(cp.loc[(m, q, k, cname), 'test_f1']))
                                        vauc.append(float(cp.loc[(m, q, k, cname), 'test_auc']))
                            f1s[k] = float(np.mean(vf1))
                            aucs[k] = float(np.mean(vauc))
                        arr_f1 = np.array(list(f1s.values()))
                        arr_auc = np.array(list(aucs.values()))
                        rows.append(dict(
                            encoder_set=enc_tag, subset_set=stag, prep=prep, classifier=f'best:{btag}', q_grid=qtag,
                            n_fits=len(encs) * len(qlist) * len(sids),
                            mean_test_f1=float(arr_f1.mean()), sd_subset_f1=float(arr_f1.std(ddof=1)),
                            mean_test_auc=float(arr_auc.mean()), sd_subset_auc=float(arr_auc.std(ddof=1)),
                            mean_train_f1=np.nan, n_no_pos_pred=0, share_no_pos_pred=0.0,
                            n_collapse=0, share_collapse=0.0,
                        ))
    return pd.DataFrame(rows)


def build_scale_sds(U, FL_t1, enc_sets):
    """app_methods.tex L455-463: q_C1_b1 cell-level subset SD median/min/max and Band B family SD range."""
    rows = []
    for enc_tag, encs in enc_sets:
        for prep in PREPS:
            for stag, sids in (('full18', SUBSETS), ('half_a', HALF_A), ('half_b', HALF_B)):
                sub = U[(U.prep == prep) & (U.model.isin(encs)) & (U.subset.isin(sids)) & (U.classifier == 'q_C1_b1')]
                cell_sds = sub.groupby(['model', 'q']).test_f1.std(ddof=1)
                fb = FL_t1[(FL_t1.encoder_set == enc_tag) & (FL_t1.subset_set == stag) & (FL_t1.prep == prep)
                           & (FL_t1.metric == 'f1') & (FL_t1.family.isin(['B1', 'B2', 'B3', 'B4', 'B5', 'B6']))]
                fb_dict = {r.family: float(r.sd_subset_delta) for r in fb.itertuples()}
                rows.append(dict(
                    encoder_set=enc_tag, subset_set=stag, prep=prep, n_cells=len(cell_sds),
                    q_C1_b1_cell_sd_median=float(cell_sds.median()),
                    q_C1_b1_cell_sd_min=float(cell_sds.min()),
                    q_C1_b1_cell_sd_max=float(cell_sds.max()),
                    bandB_fam_sd_min=float(min(fb_dict.values())),
                    bandB_fam_sd_max=float(max(fb_dict.values())),
                    **{f'sd_{k}': v for k, v in fb_dict.items()},
                ))
    return pd.DataFrame(rows)


def build_equivalence(U, C_pca, F_full, enc_sets, ratio):
    """Block 3 & 4a: equivalence tests (0.01, 0.02, 0.03 pre-specified + 0.05 post hoc) + 11-row paper table."""
    rng_eq = np.random.RandomState(0)
    G_sub = rng_eq.randint(0, K_SUBSETS, size=(R_BOOT_EQ, K_SUBSETS))
    paper_ref = pd.read_csv(PAPER_EQ_CSV) if os.path.exists(PAPER_EQ_CSV) else None

    cell_rows, sum_rows, paper11_rows = [], [], []

    for enc_tag, encs in enc_sets:
        for prep in PREPS:
            Up = U[(U.prep == prep) & (U.model.isin(encs))].set_index(['model', 'q', 'subset', 'classifier'])
            cp, ff, best = compute_best_classical(C_pca, F_full, encs, prep)

            # Per-cell mean-CV best PCA model (exact method_equivalence/run.py::set_r1 definition)
            cvm = C_pca[(C_pca.prep == prep) & (C_pca.model.isin(encs))].groupby(['model', 'q', 'classifier']).cv_f1.mean().reset_index()
            pick_cv_cell = cvm.loc[cvm.groupby(['model', 'q']).cv_f1.idxmax()].set_index(['model', 'q']).classifier.to_dict()

            for metric in METRICS:
                col = 'test_' + metric

                def cell_matrix(spec_a, spec_b, qlist, both_b=False, r1_fixed_cv=False):
                    mats, cids = [], []
                    for m in encs:
                        for q in qlist:
                            qas = ('q_C1_b1', 'q_C1_b0.25') if both_b else (spec_a,)
                            for qa in qas:
                                va, vb = [], []
                                for k in SUBSETS:
                                    va.append(float(Up.loc[(m, q, k, qa), col]))
                                    if r1_fixed_cv:
                                        cname = pick_cv_cell[(m, q)]
                                        vb.append(float(cp.loc[(m, q, k, cname), col]))
                                    elif spec_b == 'best:pca':
                                        _, cname = best[('pca', m, q, k)]
                                        vb.append(float(cp.loc[(m, q, k, cname), col]))
                                    elif spec_b.startswith('pca:'):
                                        vb.append(float(cp.loc[(m, q, k, spec_b), col]))
                                    else:
                                        vb.append(float(Up.loc[(m, q, k, spec_b), col]))
                                va = np.asarray(va, dtype=np.float64)
                                vb = np.asarray(vb, dtype=np.float64)
                                mats.append((va, vb, va - vb))
                                cids.append(f'{m}|q{q}|{qa}' if both_b else f'{m}|q{q}')
                    return mats, cids

                # All MIMIC-CXR equivalence rows
                eq_specs = [
                    # 6 MIMIC rows corresponding to paper_rows_x4.csv
                    ('paper6_B2', 'Band B: QSVM against class-weighted RBF', 'q_C1_b1', 'svm_rbf_bal', QS, False, False),
                    ('paper6_B1', 'Band B: QSVM against class-weighted linear', 'q_C1_b1', 'svm_linear_bal', QS, False, False),
                    ('paper6_B3', 'Band B: QSVM against tuned RBF', 'q_C1_b1', 'rbf_rep', QS, False, False),
                    ('paper6_r1_bestcv', 'Best tuned classical model on the same reduced features', 'q_C1_b1', 'r1_best_cv', BC_QS, False, True),
                    ('paper6_A', 'Band A: QSVM against unweighted linear', 'qsvm_unbal', 'svm_linear_unbal', QS, False, False),
                    ('paper6_r1_rf', 'QSVM against random forest (reduced features)', 'q_C1_b1', 'pca:rf', BC_QS, False, False),
                    # Additional Band B, Band C PCA, and Tuned-Q rows
                    ('B4', 'Band B (beta=0.25): QSVM against class-weighted linear', 'q_C1_b0.25', 'svm_linear_bal', QS, False, False),
                    ('B5', 'Band B (beta=0.25): QSVM against class-weighted RBF', 'q_C1_b0.25', 'svm_rbf_bal', QS, False, False),
                    ('B6', 'Band B (beta=0.25): QSVM against tuned RBF', 'q_C1_b0.25', 'rbf_rep', QS, False, False),
                    ('C_pca_per_subset', 'Band C: untuned QSVM against best PCA (per-subset CV, q=4,8,16)', 'q_C1_b1', 'best:pca', BC_QS, True, False),
                    ('r1_bestcv_all11q', 'QSVM (beta=1) against best PCA (per-cell mean CV, all 11 q)', 'q_C1_b1', 'r1_best_cv', QS, False, True),
                    ('T_pca', 'Tuned QSVM against best PCA (per-subset CV, all 11 q)', 'q_rep', 'best:pca', QS, False, False),
                    ('T_rbf', 'Tuned QSVM (30) against tuned RBF (20)', 'q_rep', 'rbf_rep', QS, False, False),
                    ('Tb_rbf', 'Tuned QSVM (20) against tuned RBF (20)', 'q_base', 'rbf_rep', QS, False, False),
                    ('Te_rbf', 'Tuned QSVM (30) against tuned RBF (30)', 'q_rep', 'rbf_ext', QS, False, False),
                    ('W_rbf', 'Wide tuned QSVM (42) against wide tuned RBF (49)', 'q_wide', 'rbf_wide', QS, False, False),
                    ('W_eq42', 'Wide tuned QSVM (42) against wide tuned RBF (42)', 'q_wide', 'rbf_wide42', QS, False, False),
                ]

                this_sum = {}
                for eq_id, label, sa, sb, qlist, both_b, r1_flag in eq_specs:
                    mats, cids = cell_matrix(sa, sb, qlist, both_b=both_b, r1_fixed_cv=r1_flag)
                    Dm = np.vstack([x[2] for x in mats])
                    nc = len(mats)

                    # Cell-level equivalence stats
                    c_local = []
                    for cid, (va, vb, d) in zip(cids, mats):
                        lo, hi = boot_ci(d, G_sub)
                        cr = dict(
                            encoder_set=enc_tag, prep=prep, metric=metric, eq_id=eq_id, label=label, cell=cid,
                            n_subsets=K_SUBSETS, mean_first=float(va.mean()), mean_second=float(vb.mean()),
                            mean_diff=float(d.mean()), sd=float(d.std(ddof=1)),
                            ci90_lo=lo, ci90_hi=hi, bound_boot=float(max(abs(lo), abs(hi))),
                        )
                        for dl in MARGINS_ALL:
                            cr[f'p_tost_t_{dl}'] = tost_t(d, dl)
                            cr[f'p_tost_flip_{dl}'] = tost_signflip(d, dl)
                            cr[f'equiv_ci_{dl}'] = bool(lo > -dl and hi < dl)
                        c_local.append(cr)
                    cdf = pd.DataFrame(c_local)
                    for dl in MARGINS_ALL:
                        cdf[f'p_holm_t_{dl}'] = holm(cdf[f'p_tost_t_{dl}'].to_numpy())
                        cdf[f'p_holm_flip_{dl}'] = holm(cdf[f'p_tost_flip_{dl}'].to_numpy())
                        cdf[f'equiv_holm_t_{dl}'] = cdf[f'p_holm_t_{dl}'] < ALPHA
                        cdf[f'equiv_holm_flip_{dl}'] = cdf[f'p_holm_flip_{dl}'] < ALPHA
                    cell_rows.append(cdf)

                    # Set-level stats: subset-level CI + union(subset, cell) CI
                    ds = Dm.mean(axis=0)  # length 18
                    cm = Dm.mean(axis=1)  # length nc
                    lo_s, hi_s = boot_ci(ds, G_sub)
                    if nc > 1:
                        G_cell = np.random.RandomState(1).randint(0, nc, size=(R_BOOT_EQ, nc))
                        lo_c, hi_c = boot_ci(cm, G_cell)
                    else:
                        lo_c, hi_c = lo_s, hi_s
                    lo_u, hi_u = min(lo_s, lo_c), max(hi_s, hi_c)

                    sr = dict(
                        encoder_set=enc_tag, prep=prep, metric=metric, eq_id=eq_id, label=label,
                        n_cells=nc, n_subsets=K_SUBSETS,
                        mean_first=float(cdf.mean_first.mean()), mean_second=float(cdf.mean_second.mean()),
                        mean_diff=float(ds.mean()), sd_subset=float(ds.std(ddof=1)),
                        ci90_sub_lo=lo_s, ci90_sub_hi=hi_s, bound_sub=float(max(abs(lo_s), abs(hi_s))),
                        ci90_union_lo=lo_u, ci90_union_hi=hi_u, bound_union=float(max(abs(lo_u), abs(hi_u))),
                    )
                    for dl in MARGINS_ALL:
                        sr[f'p_tost_flip_{dl}'] = tost_signflip(ds, dl)
                        sr[f'p_tost_t_{dl}'] = tost_t(ds, dl)
                        sr[f'ci_sub_in_{dl}'] = bool(lo_s > -dl and hi_s < dl)
                        sr[f'ci_union_in_{dl}'] = bool(lo_u > -dl and hi_u < dl)
                        sr[f'n_cell_ci_{dl}'] = int(cdf[f'equiv_ci_{dl}'].sum())
                        sr[f'n_cell_holm_t_{dl}'] = int(cdf[f'equiv_holm_t_{dl}'].sum())
                        sr[f'n_cell_holm_flip_{dl}'] = int(cdf[f'equiv_holm_flip_{dl}'].sum())
                    this_sum[eq_id] = sr
                    sum_rows.append(sr)

                # Holm adjustments within Band B (m=3 and m=6) and MIMIC-6 (m=6)
                for grp_name, ids in (
                    ('bandB_3', ['paper6_B1', 'paper6_B2', 'paper6_B3']),
                    ('bandB_6', ['paper6_B1', 'paper6_B2', 'paper6_B3', 'B4', 'B5', 'B6']),
                    ('mimic_6', ['paper6_B2', 'paper6_B1', 'paper6_B3', 'paper6_r1_bestcv', 'paper6_A', 'paper6_r1_rf']),
                ):
                    for dl in MARGINS_ALL:
                        pf = holm([this_sum[i][f'p_tost_flip_{dl}'] for i in ids])
                        pt = holm([this_sum[i][f'p_tost_t_{dl}'] for i in ids])
                        for i, hpf, hpt in zip(ids, pf, pt):
                            this_sum[i][f'p_holm_{grp_name}_flip_{dl}'] = float(hpf)
                            this_sum[i][f'p_holm_{grp_name}_t_{dl}'] = float(hpt)
                            this_sum[i][f'tie_{grp_name}_flip_{dl}'] = bool(this_sum[i][f'ci_sub_in_{dl}'] and hpf < ALPHA)
                            this_sum[i][f'tie_{grp_name}_t_union_{dl}'] = bool(this_sum[i][f'ci_union_in_{dl}'] and hpt < ALPHA)

                # Combined 11-row paper table (only for F1, replacing the 6 MIMIC-CXR rows in paper_rows_x4.csv)
                if metric == 'f1' and paper_ref is not None:
                    mimic_map = {
                        'Band B: QSVM against class-weighted RBF': 'paper6_B2',
                        'Band B: QSVM against class-weighted linear': 'paper6_B1',
                        'Band B: QSVM against tuned RBF': 'paper6_B3',
                        'Best tuned classical model on the same reduced features': 'paper6_r1_bestcv',
                        'Band A: QSVM against unweighted linear': 'paper6_A',
                        'QSVM against random forest (reduced features)': 'paper6_r1_rf',
                    }
                    p11_local = []
                    for r in paper_ref.itertuples():
                        lbl = r.label
                        if lbl in mimic_map:
                            s = this_sum[mimic_map[lbl]]
                            row11 = dict(
                                encoder_set=enc_tag, prep=prep, source='disjoint_18subset', label=lbl,
                                n_cells=s['n_cells'], n_units=K_SUBSETS, metric='test_f1',
                                mean_diff=s['mean_diff'], sd_unit=s['sd_subset'],
                                ci90_sub_lo=s['ci90_sub_lo'], ci90_sub_hi=s['ci90_sub_hi'],
                                ci90_union_lo=s['ci90_union_lo'], ci90_union_hi=s['ci90_union_hi'],
                            )
                            for dl in MARGINS_ALL:
                                row11[f'ci_sub_in_{dl}'] = s[f'ci_sub_in_{dl}']
                                row11[f'ci_union_in_{dl}'] = s[f'ci_union_in_{dl}']
                                row11[f'p_tost_t_{dl}'] = s[f'p_tost_t_{dl}']
                                row11[f'p_tost_flip_{dl}'] = s[f'p_tost_flip_{dl}']
                        else:
                            row11 = dict(
                                encoder_set=enc_tag, prep=prep, source='stored_non_coreset', label=lbl,
                                n_cells=int(r.n_cells), n_units=int(r.n_seeds), metric=r.metric,
                                mean_diff=float(r.mean_diff), sd_unit=float(r.sd_seed),
                                ci90_sub_lo=float(r.ci90_lo_tracked), ci90_sub_hi=float(r.ci90_hi_tracked),
                                ci90_union_lo=float(r.ci90_lo_tracked), ci90_union_hi=float(r.ci90_hi_tracked),
                            )
                            for dl in MARGINS_ALL:
                                eq_flag = bool(paper_ref.loc[r.Index, f'set_equiv_cons_{dl}'])
                                p_val = float(paper_ref.loc[r.Index, f'p_set_tost_{dl}'])
                                row11[f'ci_sub_in_{dl}'] = bool(r.ci90_lo_tracked > -dl and r.ci90_hi_tracked < dl)
                                row11[f'ci_union_in_{dl}'] = eq_flag
                                row11[f'p_tost_t_{dl}'] = p_val
                                row11[f'p_tost_flip_{dl}'] = p_val  # non-coreset stored rows keep stored t-TOST p
                        p11_local.append(row11)
                    p11_df = pd.DataFrame(p11_local)
                    for dl in MARGINS_ALL:
                        p11_df[f'p_holm11_t_{dl}'] = holm(p11_df[f'p_tost_t_{dl}'].to_numpy())
                        p11_df[f'p_holm11_flip_{dl}'] = holm(p11_df[f'p_tost_flip_{dl}'].to_numpy())
                        p11_df[f'tie11_t_union_{dl}'] = p11_df[f'ci_union_in_{dl}'] & (p11_df[f'p_holm11_t_{dl}'] < ALPHA)
                        p11_df[f'tie11_flip_sub_{dl}'] = p11_df[f'ci_sub_in_{dl}'] & (p11_df[f'p_holm11_flip_{dl}'] < ALPHA)
                    paper11_rows.append(p11_df)

    return (
        pd.concat(cell_rows, ignore_index=True),
        pd.DataFrame(sum_rows),
        pd.concat(paper11_rows, ignore_index=True) if paper11_rows else pd.DataFrame(),
    )


def build_bandc_counts_and_byq(U, C_pca, F_full, enc_sets):
    """Block 4b: Band C model selection counts and T-pool / W-pool gap by qubit count q."""
    sel_rows, byq_rows = [], []
    for enc_tag, encs in enc_sets:
        for prep in PREPS:
            cp, ff, best = compute_best_classical(C_pca, F_full, encs, prep)
            for stag, sids in (('full18', SUBSETS), ('half_a', HALF_A), ('half_b', HALF_B)):
                for qtag, qlist in (('q4_8_16', BC_QS), ('all_11q', QS)):
                    for btag in ('pool', 'pca', 'full'):
                        picks = [best[(btag, m, q, k)][1] for m in encs for q in qlist for k in sids]
                        tot = len(picks)
                        vc = pd.Series(picks).value_counts()
                        for cname, cnt in vc.items():
                            sel_rows.append(dict(
                                encoder_set=enc_tag, subset_set=stag, prep=prep, grid=qtag,
                                candidate_set=btag, classifier=cname, count=int(cnt), total=int(tot),
                                share=float(cnt / tot),
                            ))

            # T-pool and W-pool by q (full 18 subsets)
            Up = U[(U.prep == prep) & (U.model.isin(encs))].set_index(['model', 'q', 'subset', 'classifier'])
            for metric in METRICS:
                col = 'test_' + metric
                for fam, qclf in (('T-pool', 'q_rep'), ('W-pool', 'q_wide'), ('U-pool', 'q_C1_b1')):
                    for q in QS:
                        deltas, qvals, cvals = [], [], []
                        for k in SUBSETS:
                            dk, qk, ck = [], [], []
                            for m in encs:
                                qv = float(Up.loc[(m, q, k, qclf), col])
                                kind, cname = best[('pool', m, q, k)]
                                cv = float(ff.loc[(m, k, cname), col]) if kind == 'full' else float(cp.loc[(m, q, k, cname), col])
                                qk.append(qv); ck.append(cv); dk.append(qv - cv)
                            deltas.append(np.mean(dk)); qvals.append(np.mean(qk)); cvals.append(np.mean(ck))
                        d = np.asarray(deltas)
                        byq_rows.append(dict(
                            encoder_set=enc_tag, prep=prep, metric=metric, family=fam, q=int(q),
                            mean_first=float(np.mean(qvals)), mean_second=float(np.mean(cvals)),
                            mean_delta=float(d.mean()), sd_subset=float(d.std(ddof=1)),
                            wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                        ))
    return pd.DataFrame(sel_rows), pd.DataFrame(byq_rows)


def build_widegrid_diagnostics(U, G, enc_sets):
    """Block 5 diagnostics: edge shares, plateau check, iteration cap summary, nocap sensitivity."""
    edge_rows, plat_rows, cap_rows, nocap_rows = [], [], [], []
    arm_specs = [
        ('quantum', 'q_base', 0.01, 100.0, 0.25, 2.0, 'in_base'),
        ('quantum', 'q_rep', 0.01, 100.0, 0.0625, 2.0, 'in_rep'),
        ('quantum', 'q_wide', 0.01, 10000.0, 0.0625, 2.0, None),
        ('rbf', 'rbf_rep', 0.01, 100.0, 0.01, 1.0, 'in_rep'),
        ('rbf', 'rbf_ext', 0.01, 100.0, 0.0001, 1.0, 'in_ext'),
        ('rbf', 'rbf_wide42', 0.01, 10000.0, 0.0001, 1.0, 'in_wide42'),
        ('rbf', 'rbf_wide', 0.01, 10000.0, 1e-5, 1.0, None),
    ]

    for enc_tag, encs in enc_sets:
        for prep in PREPS:
            Up = U[(U.prep == prep) & (U.model.isin(encs))]
            Gp = G[(G.prep == prep) & (G.model.isin(encs))]
            for stag, sids in (('full18', SUBSETS), ('half_a', HALF_A), ('half_b', HALF_B)):
                Us = Up[Up.subset.isin(sids)]
                Gs = Gp[Gp.subset.isin(sids)]
                for arm, cname, c_lo, c_hi, bw_lo, bw_hi, flag_col in arm_specs:
                    sc = Us[Us.classifier == cname]
                    n_u = len(sc)
                    c_lo_sh = float((sc.C <= c_lo + 1e-12).mean())
                    c_hi_sh = float((sc.C >= c_hi - 1e-12).mean())
                    if arm == 'quantum':
                        bw_lo_sh = float((sc.bw <= bw_lo + 1e-12).mean())
                        bw_hi_sh = float((sc.bw >= bw_hi - 1e-12).mean())
                    else:
                        # For RBF, bw_label can be 'scale' whose numeric bw = gamma_scale
                        bmin = np.minimum(sc.gamma_scale.to_numpy(), bw_lo)
                        bmax = np.maximum(sc.gamma_scale.to_numpy(), bw_hi)
                        bw_lo_sh = float((sc.bw.to_numpy() <= bmin + 1e-12).mean())
                        bw_hi_sh = float((sc.bw.to_numpy() >= bmax - 1e-12).mean())
                    edge_rows.append(dict(
                        encoder_set=enc_tag, subset_set=stag, prep=prep, arm=arm, grid_tag=cname, n_units=n_u,
                        c_low_val=c_lo, c_low_share=c_lo_sh,
                        c_high_val=c_hi, c_high_share=c_hi_sh,
                        bw_low_val=bw_lo, bw_low_share=bw_lo_sh,
                        bw_high_val=bw_hi, bw_high_share=bw_hi_sh,
                        meets_edge_rule_0_10=bool(max(c_lo_sh, c_hi_sh, bw_lo_sh, bw_hi_sh) <= 0.10),
                    ))

                    # Plateau check on wide grids for any edge > 0.10
                    if cname in ('q_wide', 'rbf_wide'):
                        ga = Gs[Gs.arm == arm]
                        edges_check = [
                            ('C_low', c_lo_sh, 'C', [0.01, 0.1, 1.0]),
                            ('C_high', c_hi_sh, 'C', [10000.0, 1000.0, 100.0]),
                        ]
                        if arm == 'quantum':
                            edges_check += [
                                ('bw_low', bw_lo_sh, 'bw_label', ['0.0625', '0.125', '0.25']),
                                ('bw_high', bw_hi_sh, 'bw_label', ['2.0', '1.0', '0.5']),
                            ]
                        else:
                            edges_check += [
                                ('bw_low', bw_lo_sh, 'bw_label', ['1e-05', '0.0001', '0.001']),
                                ('bw_high', bw_hi_sh, 'bw_label', ['1', '0.1', '0.01']),
                            ]
                        for ename, eshare, col_p, vals3 in edges_check:
                            if eshare > 0.10:
                                means3 = []
                                for v in vals3:
                                    gv = ga[ga[col_p] == v]
                                    best_per_u = gv.groupby(['model', 'q', 'subset']).cv_f1.max()
                                    means3.append(float(best_per_u.mean()))
                                rng_val = float(max(means3) - min(means3))
                                plat_rows.append(dict(
                                    encoder_set=enc_tag, subset_set=stag, prep=prep, arm=arm, edge=ename,
                                    edge_share=eshare, values=' '.join(str(x) for x in vals3),
                                    mean_best_cv_f1=' '.join(f'{x:.4f}' for x in means3),
                                    plateau_range=rng_val,
                                    reading='flat' if rng_val < 0.001 else 'still moving',
                                ))

                # Cap summary & nocap sensitivity on full18
                if stag == 'full18':
                    for arm in ('quantum', 'rbf'):
                        ga = Gs[Gs.arm == arm]
                        for c_label, sub_g in (
                            ('1000', ga[ga.C == 1000.0]),
                            ('10000', ga[ga.C == 10000.0]),
                            ('reported_grid', ga[ga.in_rep == 1]),
                            ('all_wide', ga),
                        ):
                            n_pts = len(sub_g)
                            n_folds = n_pts * 5
                            fc = int(sub_g.cv_folds_capped.sum())
                            rc = int(sub_g.full_capped.sum())
                            cap_rows.append(dict(
                                encoder_set=enc_tag, prep=prep, arm=arm, scope=c_label,
                                n_fold_fits=n_folds, n_fold_capped=fc, share_fold_capped=float(fc / n_folds) if n_folds else 0.0,
                                n_refits=n_pts, n_refit_capped=rc, share_refit_capped=float(rc / n_pts) if n_pts else 0.0,
                            ))
                        w_picks = Us[Us.classifier == ('q_wide' if arm == 'quantum' else 'rbf_wide')]
                        cap_rows.append(dict(
                            encoder_set=enc_tag, prep=prep, arm=arm, scope='wide_picks',
                            n_fold_fits=0, n_fold_capped=0, share_fold_capped=0.0,
                            n_refits=len(w_picks), n_refit_capped=int(w_picks.pick_capped.sum()),
                            share_refit_capped=float(w_picks.pick_capped.mean()),
                        ))

                    # Nocap sensitivity: drop any grid point with full_capped==1 or cv_folds_capped>0
                    g_clean = Gs[(Gs.full_capped == 0) & (Gs.cv_folds_capped == 0)]
                    q_all = Us[Us.classifier == 'q_wide'].set_index(['model', 'q', 'subset'])
                    r_all = Us[Us.classifier == 'rbf_wide'].set_index(['model', 'q', 'subset'])
                    q_chg, r_chg = 0, 0
                    d_nocap = {k: [] for k in SUBSETS}
                    d_all = {k: [] for k in SUBSETS}
                    for (m, q, k), grp in g_clean.groupby(['model', 'q', 'subset']):
                        gq = grp[grp.arm == 'quantum']
                        gr = grp[grp.arm == 'rbf']
                        pq = gq.iloc[int(np.argmax(gq.cv_f1.to_numpy()))]
                        pr = gr.iloc[int(np.argmax(gr.cv_f1.to_numpy()))]
                        if abs(pq.C - q_all.loc[(m, q, k), 'C']) > 1e-12 or str(pq.bw_label) != str(q_all.loc[(m, q, k), 'bw_label']):
                            q_chg += 1
                        if abs(pr.C - r_all.loc[(m, q, k), 'C']) > 1e-12 or str(pr.bw_label) != str(r_all.loc[(m, q, k), 'bw_label']):
                            r_chg += 1
                        d_nocap[k].append(float(pq.test_f1 - pr.test_f1))
                        d_all[k].append(float(q_all.loc[(m, q, k), 'test_f1'] - r_all.loc[(m, q, k), 'test_f1']))
                    v_nc = np.array([np.mean(d_nocap[k]) for k in SUBSETS])
                    v_al = np.array([np.mean(d_all[k]) for k in SUBSETS])
                    nocap_rows.append(dict(
                        encoder_set=enc_tag, prep=prep,
                        q_picks_changed=q_chg, rbf_picks_changed=r_chg,
                        mean_delta_nocap=float(v_nc.mean()), p_signflip_nocap=signflip_two(v_nc),
                        wins_nocap=int((v_nc > 0).sum()), losses_nocap=int((v_nc < 0).sum()),
                        mean_delta_all=float(v_al.mean()), p_signflip_all=signflip_two(v_al),
                    ))

    return pd.DataFrame(edge_rows), pd.DataFrame(plat_rows), pd.DataFrame(cap_rows), pd.DataFrame(nocap_rows)


def build_prep_ab_check(FL_t1, enc_sets):
    """Rule P: train_only vs transductive agreement across the 7 Bands A & B families (F1 & AUC)."""
    rows = []
    for enc_tag, _ in enc_sets:
        for stag in ('full18', 'half_a', 'half_b'):
            for metric in METRICS:
                sub = FL_t1[(FL_t1.encoder_set == enc_tag) & (FL_t1.subset_set == stag)
                            & (FL_t1.metric == metric) & (FL_t1.family.isin(RULE_P_FAMS))]
                tr = sub[sub.prep == 'train_only'].set_index('family')
                td = sub[sub.prep == 'transductive'].set_index('family')
                for fam in RULE_P_FAMS:
                    a, b = tr.loc[fam], td.loc[fam]
                    rows.append(dict(
                        encoder_set=enc_tag, subset_set=stag, metric=metric, family=fam,
                        train_only_delta=float(a.mean_delta), transductive_delta=float(b.mean_delta),
                        shift_train_minus_trans=float(a.mean_delta - b.mean_delta),
                        abs_shift=float(abs(a.mean_delta - b.mean_delta)),
                        verdict_train_only=a.verdict, verdict_transductive=b.verdict,
                        same_verdict=bool(a.verdict == b.verdict),
                    ))
    return pd.DataFrame(rows)


def build_geometry(M, encoders, G_boot):
    """Block 6: kernel geometry summary across 18 disjoint subsets."""
    cell_rows, sum_rows = [], []
    cols = ['g_rbf_to_q', 'g_q_to_rbf', 'g_lin_to_q', 'g_q_to_lin',
            's_q', 's_rbf', 's_lin', 's_simple_q', 's_simple_rbf', 's_simple_lin',
            'eff_rank_q', 'eff_rank_rbf', 'eff_rank_lin', 'kta_q', 'kta_rbf', 'kta_lin']
    for (prep, m, q, lr), grp in M.groupby(['prep', 'model', 'q', 'lambda_rel'], sort=True):
        grp = grp.sort_values('subset')
        r = dict(prep=prep, model=m, q=int(q), lambda_rel=float(lr),
                 sqrt_N_over_lam=float(grp.sqrt_N_over_lam.iloc[0]), n_subsets=len(grp))
        for c in cols:
            v = grp[c].to_numpy(dtype=np.float64)
            r[f'{c}_mean'] = float(v.mean())
            r[f'{c}_sd'] = float(v.std(ddof=1))
            r[f'{c}_min'] = float(v.min())
            r[f'{c}_max'] = float(v.max())
        lo, hi = boot_ci(grp['g_rbf_to_q'].to_numpy(dtype=np.float64), G_boot)
        r['g_rbf_to_q_boot_lo90'] = lo
        r['g_rbf_to_q_boot_hi90'] = hi
        cell_rows.append(r)
    GC = pd.DataFrame(cell_rows)

    enc_groups = [(m, [m]) for m in encoders] + [('2enc', CORE_MODELS)]
    if len(encoders) == 3:
        enc_groups.append(('3enc', ALL_MODELS))
    for prep in PREPS:
        for lr in sorted(M.lambda_rel.unique()):
            for eg_name, eg_models in enc_groups:
                sub_c = GC[(GC.prep == prep) & (GC.lambda_rel == lr) & (GC.model.isin(eg_models))]
                sub_raw = M[(M.prep == prep) & (M.lambda_rel == lr) & (M.model.isin(eg_models))]
                idx_max = sub_c['g_rbf_to_q_mean'].idxmax()
                rmax = sub_c.loc[idx_max]
                sum_rows.append(dict(
                    prep=prep, encoder_group=eg_name, lambda_rel=float(lr),
                    sqrt_N_over_lam=float(rmax.sqrt_N_over_lam), n_cells=len(sub_c),
                    g_rbf_to_q_overall_mean=float(sub_c.g_rbf_to_q_mean.mean()),
                    g_rbf_to_q_min_cell_mean=float(sub_c.g_rbf_to_q_mean.min()),
                    g_rbf_to_q_max_cell_mean=float(rmax.g_rbf_to_q_mean),
                    g_rbf_to_q_max_cell=f'{rmax.model}_q{int(rmax.q)}',
                    g_rbf_to_q_max_single_subset=float(sub_raw.g_rbf_to_q.max()),
                    g_lin_to_q_max_cell_mean=float(sub_c.g_lin_to_q_mean.max()),
                    g_q_to_rbf_max_cell_mean=float(sub_c.g_q_to_rbf_mean.max()),
                ))
    return GC, pd.DataFrame(sum_rows)


def build_split_half_replication(T_all, FL_all):
    """Block 8: pre-registered 9-vs-9 split-half replication check (R1 & R2)."""
    rep_rows, band_rows = [], []
    ha_t = T_all[T_all.subset_set == 'half_a']
    hb_t = T_all[T_all.subset_set == 'half_b']
    ha_f = FL_all[FL_all.subset_set == 'half_a']
    hb_f = FL_all[FL_all.subset_set == 'half_b']

    keys = ['encoder_set', 'prep', 'metric', 'holm_group', 'family']
    merged_f = ha_f.merge(hb_f, on=keys, suffixes=('_a', '_b'))

    for r in merged_f.itertuples():
        ca = ha_t[(ha_t.encoder_set == r.encoder_set) & (ha_t.prep == r.prep) & (ha_t.metric == r.metric) & (ha_t.family == r.family)]
        cb = hb_t[(hb_t.encoder_set == r.encoder_set) & (hb_t.prep == r.prep) & (hb_t.metric == r.metric) & (hb_t.family == r.family)]
        mc = ca.merge(cb, on=['model', 'q', 'first', 'second'], suffixes=('_a', '_b'))
        nc = len(mc)
        needed = int(math.ceil(0.8 * nc))
        holm_agree = int((mc.verdict_holm_a == mc.verdict_holm_b).sum())
        raw_agree = int((mc.verdict_raw_a == mc.verdict_raw_b).sum())
        flips = int((((mc.verdict_holm_a == 'ahead') & (mc.verdict_holm_b == 'behind')) |
                     ((mc.verdict_holm_a == 'behind') & (mc.verdict_holm_b == 'ahead'))).sum())
        same_sign = int((np.sign(mc.delta_mean_a) == np.sign(mc.delta_mean_b)).sum())
        if nc >= 2 and mc.delta_mean_a.std() > 0 and mc.delta_mean_b.std() > 0:
            pr = float(np.corrcoef(mc.delta_mean_a, mc.delta_mean_b)[0, 1])
        else:
            pr = np.nan
        r1 = bool(holm_agree >= needed and flips == 0)
        r2 = bool(r.verdict_a == r.verdict_b)
        rep_rows.append(dict(
            encoder_set=r.encoder_set, prep=r.prep, metric=r.metric,
            holm_group=r.holm_group, family=r.family, n_cells=nc,
            holm_verdict_agree=holm_agree, needed=needed, flips=flips, R1=r1,
            verdict_half_a=r.verdict_a, verdict_half_b=r.verdict_b, R2=r2,
            replicates=bool(r1 and r2),
            raw_verdict_agree=raw_agree, same_sign_cells=same_sign, pearson_r_cell_deltas=pr,
            mean_delta_a=float(r.mean_delta_a), boot_lo90_a=float(r.boot_lo90_a), boot_hi90_a=float(r.boot_hi90_a), p_holm_a=float(r.p_holm_a),
            mean_delta_b=float(r.mean_delta_b), boot_lo90_b=float(r.boot_lo90_b), boot_hi90_b=float(r.boot_hi90_b), p_holm_b=float(r.p_holm_b),
        ))
    RDF = pd.DataFrame(rep_rows)

    band_defs = [
        ('BandA', ['A']),
        ('BandB', ['B1', 'B2', 'B3']),
        ('BandB_all6', ['B1', 'B2', 'B3', 'B4', 'B5', 'B6']),
        ('BandC', ['C-pooled']),
        ('TunedQ_head', ['D-b1', 'T-rbf', 'T-pool']),
        ('Wide_head', ['W-rbf', 'DW-q', 'DW-rbf']),
    ]
    for (et, pr, mt), g in RDF.groupby(['encoder_set', 'prep', 'metric']):
        gi = g.set_index('family')
        for bname, fams in band_defs:
            if all(f in gi.index for f in fams):
                sub = gi.loc[fams]
                band_rows.append(dict(
                    encoder_set=et, prep=pr, metric=mt, band=bname,
                    families=' '.join(fams),
                    R1_all=bool(sub.R1.all()), R2_all=bool(sub.R2.all()),
                    replicates=bool(sub.replicates.all()),
                    verdicts_half_a=' | '.join(sub.verdict_half_a.tolist()),
                    verdicts_half_b=' | '.join(sub.verdict_half_b.tolist()),
                ))
    return RDF, pd.DataFrame(band_rows)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--require-vit', action='store_true')
    ap.add_argument('--use-local-bandc', action='store_true')
    a = ap.parse_args()

    pinfo = verify_partition_json()
    U, G, M, encoders = load_extra_parts(require_vit=a.require_vit)
    C_pca, F_full, xcheck = load_bandc_sources(encoders, U, use_local_bandc=a.use_local_bandc)
    ratio = float(U.n_test.mean() / U.n_train.mean())

    enc_sets = [('2enc', CORE_MODELS)]
    if len(encoders) == 3:
        enc_sets.append(('3enc', ALL_MODELS))
    primary_enc = '3enc' if len(encoders) == 3 else '2enc'

    G18 = np.random.RandomState(0).randint(0, K_SUBSETS, size=(R_BOOT_FAM, K_SUBSETS))
    G9 = np.random.RandomState(0).randint(0, 9, size=(R_BOOT_FAM, 9))

    # Save merged unit results
    U.sort_values(['prep', 'model', 'q', 'subset', 'classifier']).to_csv(os.path.join(HERE, 'all_unit_results.csv'), index=False)

    # 1. Pitfalls
    P1, P2 = build_pitfalls(U, encoders)
    P1.to_csv(os.path.join(HERE, 'pitfall_scaling.csv'), index=False)
    P2.to_csv(os.path.join(HERE, 'pitfall_linear_collapse.csv'), index=False)

    # 2. Arm levels
    AL = build_arm_levels(U, C_pca, F_full, enc_sets)
    AL.to_csv(os.path.join(HERE, 'arm_levels.csv'), index=False)

    # Family specs for Table 1 (Block 2 + 8), Widegrid + Equal-grid (Block 5), and NoCX (Block 7)
    t1_specs = [
        ('BandA', 'A', 'qsvm_unbal', 'svm_linear_unbal', QS, False),
        ('BandA_desc', 'A-rbf', 'qsvm_unbal', 'svm_rbf_unbal', QS, False),
        ('BandB', 'B1', 'q_C1_b1', 'svm_linear_bal', QS, False),
        ('BandB', 'B2', 'q_C1_b1', 'svm_rbf_bal', QS, False),
        ('BandB', 'B3', 'q_C1_b1', 'rbf_rep', QS, False),
        ('BandB', 'B4', 'q_C1_b0.25', 'svm_linear_bal', QS, False),
        ('BandB', 'B5', 'q_C1_b0.25', 'svm_rbf_bal', QS, False),
        ('BandB', 'B6', 'q_C1_b0.25', 'rbf_rep', QS, False),
        ('BandC', 'C-pca', 'q_C1_b1 / q_C1_b0.25', 'best:pca', BC_QS, True),
        ('BandC', 'C-full', 'q_C1_b1 / q_C1_b0.25', 'best:full', BC_QS, True),
        ('BandC', 'C-pooled', 'q_C1_b1 / q_C1_b0.25', 'best:pool', BC_QS, True),
        ('TunedQ_head', 'D-b1', 'q_rep', 'q_C1_b1', QS, False),
        ('TunedQ_head', 'T-rbf', 'q_rep', 'rbf_rep', QS, False),
        ('TunedQ_head', 'T-pool', 'q_rep', 'best:pool', QS, False),
        ('TunedQ_sec', 'T-pca', 'q_rep', 'best:pca', QS, False),
        ('TunedQ_sec', 'T-full', 'q_rep', 'best:full', QS, False),
        ('TunedQ_sec', 'D-b025', 'q_rep', 'q_C1_b0.25', QS, False),
        ('TunedQ_sec', 'U-rbf', 'q_C1_b1', 'rbf_rep', QS, False),
        ('TunedQ_sec', 'U-pool', 'q_C1_b1', 'best:pool', QS, False),
        ('TunedQ_sec', 'U025-rbf', 'q_C1_b0.25', 'rbf_rep', QS, False),
        ('TunedQ_sec', 'U025-pool', 'q_C1_b0.25', 'best:pool', QS, False),
        ('TunedQ_sec', 'Tb-rbf', 'q_base', 'rbf_rep', QS, False),
        ('TunedQ_sec', 'Te-rbf', 'q_rep', 'rbf_ext', QS, False),
        ('TunedQ_sec', 'T-pool-6', 'q_rep', 'best:pool', BC_QS, False),
        ('TunedQ_sec', 'U-pool-6', 'q_C1_b1', 'best:pool', BC_QS, False),
    ]
    wg_specs = [
        ('Wide_head', 'W-rbf', 'q_wide', 'rbf_wide', QS, False),
        ('Wide_head', 'DW-q', 'q_wide', 'q_rep', QS, False),
        ('Wide_head', 'DW-rbf', 'rbf_wide', 'rbf_rep', QS, False),
        ('Wide_equalgrid', 'Tb-rbf', 'q_base', 'rbf_rep', QS, False),
        ('Wide_equalgrid', 'Te-rbf', 'q_rep', 'rbf_ext', QS, False),
        ('Wide_equalgrid', 'W-eq42', 'q_wide', 'rbf_wide42', QS, False),
        ('Wide_sec', 'R-rbf', 'q_rep', 'rbf_rep', QS, False),
        ('Wide_sec', 'Wq-rep', 'q_wide', 'rbf_rep', QS, False),
        ('Wide_sec', 'U-rbfw', 'q_C1_b1', 'rbf_wide', QS, False),
        ('Wide_sec', 'U025-rbfw', 'q_C1_b0.25', 'rbf_wide', QS, False),
        ('Wide_sec', 'W-pool', 'q_wide', 'best:pool', QS, False),
        ('Wide_sec', 'W-pca', 'q_wide', 'best:pca', QS, False),
        ('Wide_sec', 'DW-q-b1', 'q_wide', 'q_C1_b1', QS, False),
    ]
    nc_specs = [
        ('NoCX', 'NoCX-s8auc-all', 'nocx_s8auc', 'q_s8auc', QS, False),
        ('NoCX', 'NoCX-s8auc-q81216', 'nocx_s8auc', 'q_s8auc', S8_QS, False),
        ('NoCX', 'NoCX-b1', 'nocx_C1_b1', 'q_C1_b1', QS, False),
        ('NoCX', 'NoCX-b025', 'nocx_C1_b0.25', 'q_C1_b0.25', QS, False),
        ('NoCX', 'NoCX-rep', 'nocx_rep', 'q_rep', QS, False),
    ]

    t1_c_list, t1_f_list = [], []
    wg_c_list, wg_f_list = [], []
    nc_c_list, nc_f_list = [], []
    for enc_tag, encs in enc_sets:
        for stag, sids, Gb in (('full18', SUBSETS, G18), ('half_a', HALF_A, G9), ('half_b', HALF_B, G9)):
            for prep in PREPS:
                for metric in METRICS:
                    tc, tf = evaluate_family_specs(U, C_pca, F_full, encs, enc_tag, prep, metric, sids, stag, t1_specs, Gb, ratio)
                    t1_c_list.append(tc); t1_f_list.append(tf)
                    wc, wf = evaluate_family_specs(U, C_pca, F_full, encs, enc_tag, prep, metric, sids, stag, wg_specs, Gb, ratio)
                    wg_c_list.append(wc); wg_f_list.append(wf)
                    nc, nf = evaluate_family_specs(U, C_pca, F_full, encs, enc_tag, prep, metric, sids, stag, nc_specs, Gb, ratio)
                    nc_c_list.append(nc); nc_f_list.append(nf)

    T_t1, FL_t1 = pd.concat(t1_c_list, ignore_index=True), pd.concat(t1_f_list, ignore_index=True)
    T_wg, FL_wg = pd.concat(wg_c_list, ignore_index=True), pd.concat(wg_f_list, ignore_index=True)
    T_nc, FL_nc = pd.concat(nc_c_list, ignore_index=True), pd.concat(nc_f_list, ignore_index=True)

    # Add explicit entangled_minus_nocx columns to NoCX tables
    T_nc['entangled_minus_nocx_mean'] = -T_nc['delta_mean']
    FL_nc['entangled_minus_nocx_mean'] = -FL_nc['mean_delta']
    FL_nc['max_abs_cell_delta_lt_0_005'] = (FL_nc['min_cell_delta'].abs() < 0.005) & (FL_nc['max_cell_delta'].abs() < 0.005)

    FL_t1.to_csv(os.path.join(HERE, 'table1_levels_and_diffs.csv'), index=False)
    T_t1.to_csv(os.path.join(HERE, 'table1_cells.csv'), index=False)
    T_wg.to_csv(os.path.join(HERE, 'widegrid_cells.csv'), index=False)
    FL_wg.to_csv(os.path.join(HERE, 'widegrid_family_level.csv'), index=False)
    T_nc.to_csv(os.path.join(HERE, 'nocx_by_cell.csv'), index=False)
    FL_nc.to_csv(os.path.join(HERE, 'nocx_family_level.csv'), index=False)

    # Scale SDs check (app_methods.tex L455-463)
    SDS = build_scale_sds(U, FL_t1, enc_sets)
    SDS.to_csv(os.path.join(HERE, 'scale_sds_check.csv'), index=False)

    # 3 & 4a. Equivalence
    EQ_C, EQ_S, EQ_P11 = build_equivalence(U, C_pca, F_full, enc_sets, ratio)
    EQ_C.to_csv(os.path.join(HERE, 'equivalence_by_cell.csv'), index=False)
    EQ_S.to_csv(os.path.join(HERE, 'equivalence_summary.csv'), index=False)
    if len(EQ_P11):
        EQ_P11.to_csv(os.path.join(HERE, 'equivalence_paper11.csv'), index=False)

    # 4b. Band C selection counts & T-pool/W-pool by q
    SEL, BYQ = build_bandc_counts_and_byq(U, C_pca, F_full, enc_sets)
    SEL.to_csv(os.path.join(HERE, 'bandc_selection_counts.csv'), index=False)
    BYQ.to_csv(os.path.join(HERE, 'tpool_by_q.csv'), index=False)

    # 5. Widegrid diagnostics & Rule P
    EDGE, PLAT, CAP_DF, NOCAP = build_widegrid_diagnostics(U, G, enc_sets)
    EDGE.to_csv(os.path.join(HERE, 'widegrid_edge_shares.csv'), index=False)
    PLAT.to_csv(os.path.join(HERE, 'widegrid_plateau.csv'), index=False)
    CAP_DF.to_csv(os.path.join(HERE, 'widegrid_cap_summary.csv'), index=False)
    NOCAP.to_csv(os.path.join(HERE, 'widegrid_nocap_sensitivity.csv'), index=False)

    PREP_AB = build_prep_ab_check(FL_t1, enc_sets)
    PREP_AB.to_csv(os.path.join(HERE, 'widegrid_prep_ab_check.csv'), index=False)

    # 6. Geometry
    GC, GS = build_geometry(M, encoders, G18)
    GC.to_csv(os.path.join(HERE, 'geometry_by_cell.csv'), index=False)
    GS.to_csv(os.path.join(HERE, 'geometry_summary.csv'), index=False)

    # 8. Split-half replication across all families (Table 1 + Widegrid + NoCX)
    T_comb = pd.concat([T_t1, T_wg[T_wg.holm_group != 'Wide_equalgrid'], T_nc], ignore_index=True)
    FL_comb = pd.concat([FL_t1, FL_wg[FL_wg.holm_group != 'Wide_equalgrid'], FL_nc], ignore_index=True)
    REP, REP_B = build_split_half_replication(T_comb, FL_comb)
    REP.to_csv(os.path.join(HERE, 'split_half_replication.csv'), index=False)
    REP_B.to_csv(os.path.join(HERE, 'split_half_bands.csv'), index=False)

    # Build decision.json (headline summary for primary_enc, train_only, full18)
    def pick_fl(df, fam, metric='f1', prep='train_only', enc=primary_enc, stag='full18'):
        r = df[(df.encoder_set == enc) & (df.subset_set == stag) & (df.prep == prep) & (df.metric == metric) & (df.family == fam)].iloc[0]
        return dict(
            mean_first=round(float(r.mean_first), 6), mean_second=round(float(r.mean_second), 6),
            mean_delta=round(float(r.mean_delta), 6),
            boot_lo90=round(float(r.boot_lo90), 6), boot_hi90=round(float(r.boot_hi90), 6),
            p_signflip=round(float(r.p_signflip_two_sided), 6), p_holm=round(float(r.p_holm), 6),
            verdict=str(r.verdict), wins=int(r.wins), losses=int(r.losses),
        )

    p1_ms = P1[(P1.prep == 'train_only') & (P1.encoder_group == 'medsiglip-v2') & (P1.q == 'mean')].set_index('classifier')
    p2_pr = P2[(P2.prep == 'train_only') & (P2.encoder_group == primary_enc)].set_index('classifier')
    g01_pr = GS[(GS.prep == 'train_only') & (GS.encoder_group == primary_enc) & (abs(GS.lambda_rel - 0.01) < 1e-12)].iloc[0]
    nc_s8 = FL_nc[(FL_nc.encoder_set == primary_enc) & (FL_nc.subset_set == 'full18') & (FL_nc.prep == 'train_only')
                  & (FL_nc.metric == 'auc') & (FL_nc.family == 'NoCX-s8auc-all')].iloc[0]
    nc_s8_sub = FL_nc[(FL_nc.encoder_set == primary_enc) & (FL_nc.subset_set == 'full18') & (FL_nc.prep == 'train_only')
                      & (FL_nc.metric == 'auc') & (FL_nc.family == 'NoCX-s8auc-q81216')].iloc[0]
    eq_p11_pr = EQ_P11[(EQ_P11.encoder_set == primary_enc) & (EQ_P11.prep == 'train_only')] if len(EQ_P11) else pd.DataFrame()
    prep_f1 = PREP_AB[(PREP_AB.encoder_set == primary_enc) & (PREP_AB.subset_set == 'full18') & (PREP_AB.metric == 'f1')]
    prep_auc = PREP_AB[(PREP_AB.encoder_set == primary_enc) & (PREP_AB.subset_set == 'full18') & (PREP_AB.metric == 'auc')]

    decision = dict(
        status='COMPLETE',
        role='post hoc',
        encoders_included=encoders,
        vit_status='included' if len(encoders) == 3 else 'not_included',
        primary_encoder_set=primary_enc,
        units_loaded=len(encoders) * len(QS) * K_SUBSETS * len(PREPS),
        partition=pinfo,
        crosscheck_vs_bands_disjoint_pool=xcheck,
        pitfall1_medsiglip_train_only=dict(
            paper_unbal_test_f1=round(float(p1_ms.loc['qsvm_paper_unbal', 'mean_test_f1']), 6),
            paper_unbal_train_f1=round(float(p1_ms.loc['qsvm_paper_unbal', 'mean_train_f1']), 6),
            raw_unbal_test_f1=round(float(p1_ms.loc['qsvm_unbal', 'mean_test_f1']), 6),
            raw_unbal_train_f1=round(float(p1_ms.loc['qsvm_unbal', 'mean_train_f1']), 6),
        ),
        pitfall2_linear_train_only=dict(
            unbal_share_no_pos=round(float(p2_pr.loc['svm_linear_unbal', 'share_no_pos_pred']), 6),
            unbal_mean_f1=round(float(p2_pr.loc['svm_linear_unbal', 'mean_test_f1']), 6),
            bal_mean_f1=round(float(p2_pr.loc['svm_linear_bal', 'mean_test_f1']), 6),
        ),
        widegrid_and_equal_grid_f1_train_only={
            fam: pick_fl(FL_wg, fam) for fam in ('W-rbf', 'DW-q', 'DW-rbf', 'Tb-rbf', 'Te-rbf', 'W-eq42', 'R-rbf', 'W-pool')
        },
        rule_p_bands_ab_full18=dict(
            f1_agree=int(prep_f1.same_verdict.sum()), f1_total=len(prep_f1), f1_max_abs_shift=round(float(prep_f1.abs_shift.max()), 6),
            auc_agree=int(prep_auc.same_verdict.sum()), auc_total=len(prep_auc), auc_max_abs_shift=round(float(prep_auc.abs_shift.max()), 6),
        ),
        geometry_g_rbf_to_q_lam001_train_only=dict(
            overall_mean=round(float(g01_pr.g_rbf_to_q_overall_mean), 6),
            max_cell_mean=round(float(g01_pr.g_rbf_to_q_max_cell_mean), 6),
            max_cell=str(g01_pr.g_rbf_to_q_max_cell),
            max_single_subset=round(float(g01_pr.g_rbf_to_q_max_single_subset), 6),
            upper_bound=round(float(g01_pr.sqrt_N_over_lam), 6),
        ),
        nocx_auc_s8_train_only=dict(
            all11q_min_cell=round(float(nc_s8.min_cell_delta), 6),
            all11q_max_cell=round(float(nc_s8.max_cell_delta), 6),
            all11q_family_mean=round(float(nc_s8.mean_delta), 6),
            all11q_verdict=str(nc_s8.verdict),
            q81216_min_cell=round(float(nc_s8_sub.min_cell_delta), 6),
            q81216_max_cell=round(float(nc_s8_sub.max_cell_delta), 6),
            q81216_family_mean=round(float(nc_s8_sub.mean_delta), 6),
            q81216_verdict=str(nc_s8_sub.verdict),
        ),
        equivalence_paper11_ties_train_only={
            f'margin_{dl}': dict(
                t_union_ties=int(eq_p11_pr[f'tie11_t_union_{dl}'].sum()) if len(eq_p11_pr) else None,
                flip_sub_ties=int(eq_p11_pr[f'tie11_flip_sub_{dl}'].sum()) if len(eq_p11_pr) else None,
            )
            for dl in MARGINS_ALL
        },
    )
    with open(os.path.join(HERE, 'decision.json'), 'w') as f:
        json.dump(decision, f, indent=2)

    # Write summary.md (strictly zero em dashes)
    f4, fp = '{:+.4f}', '{:.4f}'
    L = [
        '# Section 4 and Table 1 extra analyses on 18 patient-disjoint pool subsets (post hoc summary)',
        '',
        f'Encoders included: {", ".join(encoders)} (`primary_encoder_set = {primary_enc}`). '
        f'Total production units loaded from `parts/`: {decision["units_loaded"]}.',
        f'Partition check: {pinfo["pool_unique_patients"]} unique patients, {pinfo["n_subsets"]} subsets of '
        f'{pinfo["subset_size"]} (`{pinfo["assigned_patients"]}` assigned, `{pinfo["unused_patients"]}` unused), '
        f'max pairwise overlap = `{pinfo["max_pairwise_patient_overlap"]}`. '
        f'Pre-registered 9-vs-9 split-half (`SPLIT_HALF_SEED = {pinfo["split_half_seed"]}`): '
        f'Half A = `{HALF_A}`, Half B = `{HALF_B}`.',
        '',
        '## 1. Two pipeline pitfalls (`train_only`)',
        '',
        f'- Pitfall 1 (MedSigLIP v2, mean over 11 q): trace-normalised train / raw test unweighted QSVM test F1 = '
        f'`{decision["pitfall1_medsiglip_train_only"]["paper_unbal_test_f1"]:.4f}`, train F1 = '
        f'`{decision["pitfall1_medsiglip_train_only"]["paper_unbal_train_f1"]:.4f}`; raw kernels unweighted QSVM test F1 = '
        f'`{decision["pitfall1_medsiglip_train_only"]["raw_unbal_test_f1"]:.4f}`, train F1 = '
        f'`{decision["pitfall1_medsiglip_train_only"]["raw_unbal_train_f1"]:.4f}`.',
        f'- Pitfall 2 (`{primary_enc}`, all fits): unweighted linear SVM predicts no positive case in '
        f'`{100.0 * decision["pitfall2_linear_train_only"]["unbal_share_no_pos"]:.1f}%` of fits, mean F1 = '
        f'`{decision["pitfall2_linear_train_only"]["unbal_mean_f1"]:.4f}`; class-weighted linear SVM mean F1 = '
        f'`{decision["pitfall2_linear_train_only"]["bal_mean_f1"]:.4f}`.',
        '',
        f'## 2. Wide-grid and equal-grid T-rbf (`{primary_enc}`, `train_only`, test F1, full 18 subsets)',
        '',
    ]
    wg_sub = FL_wg[(FL_wg.encoder_set == primary_enc) & (FL_wg.subset_set == 'full18') & (FL_wg.prep == 'train_only') & (FL_wg.metric == 'f1')]
    L += md(wg_sub, ['holm_group', 'family', 'mean_first', 'mean_second', 'mean_delta', 'boot_lo90', 'boot_hi90', 'p_signflip_two_sided', 'p_holm', 'verdict'],
            {'mean_first': fp, 'mean_second': fp, 'mean_delta': f4, 'boot_lo90': f4, 'boot_hi90': f4, 'p_signflip_two_sided': fp, 'p_holm': fp})
    L += [
        '',
        f'## 3. Kernel geometry g(RBF -> Q) at lambda = 0.01 N (`{primary_enc}`, `train_only`)',
        '',
        f'- Overall mean over cells: `{g01_pr.g_rbf_to_q_overall_mean:.4f}`; largest cell mean: `{g01_pr.g_rbf_to_q_max_cell_mean:.4f}` '
        f'(`{g01_pr.g_rbf_to_q_max_cell}`); largest single-subset value: `{g01_pr.g_rbf_to_q_max_single_subset:.4f}` '
        f'(regularisation upper limit = `{g01_pr.sqrt_N_over_lam:.2f}`).',
        '',
        f'## 4. Entanglement / CNOT removal (`noCX - entangled`, `{primary_enc}`, `train_only`, test AUC, full 18 subsets)',
        '',
    ]
    nc_sub = FL_nc[(FL_nc.encoder_set == primary_enc) & (FL_nc.subset_set == 'full18') & (FL_nc.prep == 'train_only') & (FL_nc.metric == 'auc')]
    L += md(nc_sub, ['family', 'n_cells', 'mean_delta', 'min_cell_delta', 'max_cell_delta', 'boot_lo90', 'boot_hi90', 'p_signflip_two_sided', 'p_holm', 'verdict'],
            {'mean_delta': f4, 'min_cell_delta': f4, 'max_cell_delta': f4, 'boot_lo90': f4, 'boot_hi90': f4, 'p_signflip_two_sided': fp, 'p_holm': fp})
    L += [
        '',
        f'## 5. Equivalence summary (`{primary_enc}`, `train_only`, test F1)',
        '',
    ]
    if len(eq_p11_pr):
        L += [
            f'- Combined 11-row paper table (6 disjoint MIMIC rows + 5 unchanged non-coreset rows), ties by t-TOST+union / signflip+subset: '
            + ', '.join(f'margin {dl}: {int(eq_p11_pr[f"tie11_t_union_{dl}"].sum())}/{int(eq_p11_pr[f"tie11_flip_sub_{dl}"].sum())} of 11' for dl in MARGINS_ALL) + '.',
            '',
        ]
    L += [
        f'## 6. Preprocessing Rule P (Bands A and B, `{primary_enc}`, full 18 subsets)',
        '',
        f'- F1: `{decision["rule_p_bands_ab_full18"]["f1_agree"]}` of `{decision["rule_p_bands_ab_full18"]["f1_total"]}` family verdicts match '
        f'(max abs shift `{decision["rule_p_bands_ab_full18"]["f1_max_abs_shift"]:.4f}`).',
        f'- AUC: `{decision["rule_p_bands_ab_full18"]["auc_agree"]}` of `{decision["rule_p_bands_ab_full18"]["auc_total"]}` family verdicts match '
        f'(max abs shift `{decision["rule_p_bands_ab_full18"]["auc_max_abs_shift"]:.4f}`).',
        '',
        f'## 7. Pre-registered 9-vs-9 split-half replication (`{primary_enc}`, `train_only`, test F1)',
        '',
    ]
    rb_sub = REP_B[(REP_B.encoder_set == primary_enc) & (REP_B.prep == 'train_only') & (REP_B.metric == 'f1')]
    L += md(rb_sub, ['band', 'families', 'R1_all', 'R2_all', 'replicates', 'verdicts_half_a', 'verdicts_half_b'])
    text = '\n'.join(L) + '\n'
    assert chr(8212) not in text and chr(8211) not in text, 'em/en dash found in summary.md'
    with open(os.path.join(HERE, 'summary.md'), 'w') as f:
        f.write(text)

    print(f'extra_aggregate COMPLETE: encoders={encoders} units={decision["units_loaded"]}', flush=True)


if __name__ == '__main__':
    main()
