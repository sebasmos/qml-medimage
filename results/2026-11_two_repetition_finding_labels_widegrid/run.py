#!/usr/bin/env python
"""run.py: the two-repetition feature map on the six chest finding labels with wide grids, both preprocessing
variants and three encoders (design and fixed rules: RUNBOOK.md of this folder).

One unit = (label, preprocessing arm, encoder, q, seed). Labels, join, split, inner folds and the two-repetition
kernel are those of results/2026-11_two_repetition_finding_labels (its label reader set_label, called unchanged, and
r2_kernels of results/2026-11_bands_two_repetition/run.py); the features of the two preprocessing arms are those of
results/2026-11_bands_tuned_quantum/run.py (prepare). Fitted per unit, all class-weighted, through
results/2026-11_bands_two_repetition_edges/edge_fits.py (one process per fit, no iteration cap, stopped at --limit
seconds and then replaced by the fit with the cap of 20,000,000):
  quantum arm  every (C, beta): C in {0.01 .. 10000} (7 values) x beta in {1/128 .. 2} (9 values)
  RBF arm      every (C, gamma): the same C x gamma in {scale, 1e-08 .. 1000} (13 values)
      inner 5-fold CV F1 on the training split and the refit on the whole training split, for every point
  the four classical candidates on the PCA features of the unit (logistic regression, random forest, gradient
      boosting, MLP; band_c_candidates of results/2026-11_bands_tuned_quantum/run.py)
and per (label, encoder, seed) for ViT-B/32 the five candidates on the standardised full embedding (run_full of the
same script; for the two other encoders analyze.py reuses those stored by results/2026-11_two_repetition_finding_labels).
Further values of C (later rounds, only if the edge rule asks) are given with --round and --q_cs / --rbf_cs.

  python run.py counts                                   the ViT-B/32 join of seeds 0 to 19, its checks, counts_check.json (no model)
  python run.py item   --label Atelectasis --model rad-dino --seeds 0,1 --limit 600 [--qs 4,8] [--preps ...] [--no_full]
  python run.py worker --index 3 --of 120 --limit 600    static share of the 360 (label, encoder, seed) items
  python run.py smoke_compare                            units under QFL_E2_ROOT against stored rows (aggregates only)

Outputs, outside git, under QFL_E2_ROOT (default /orcd/pool/005/sebasmos/qfl_two_rep/e2):
  work/<round>/<label>/grid/<prep>/<encoder>_q<q>_s<seed>.csv   one row per grid point of both arms (written last: done marker)
  work/<round>/<label>/fits/<prep>/...csv                        one row per fit: seconds, iterations, stopped, hit_cap
  work/<round>/<label>/pca/<prep>/...csv                         the four PCA candidates (round r1 only)
  work/r1/<label>/units/full/<encoder>_s<seed>.csv               full-embedding candidates (ViT-B/32)
  private/...npz                                                 per-row test predictions (cluster only, never printed)
The log prints inner-CV picks, counts and timings; it prints no test metric of a grid point or of a PCA candidate for
any seed (the stored function for the full-embedding candidates prints their test F1 for seeds 0 to 9 only).
"""
import argparse
import glob
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
import warnings

# as the stored scripts: one thread per fit process, set before numpy is imported; kernels use the parent pool
N_THREADS = int(os.environ.get('SLURM_CPUS_PER_TASK', '8'))
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
ROOT = os.environ.get('QFL_E2_ROOT', '/orcd/pool/005/sebasmos/qfl_two_rep/e2')
WORK, STORE = os.path.join(ROOT, 'work'), os.path.join(ROOT, 'private')
D1_WORK = os.environ.get('QFL_E2_D1WORK', '/orcd/pool/005/sebasmos/qfl_two_rep/d1/work')        # stored per-unit rows of the first finding-label run
D1_DIR = os.path.join(RESULTS, '2026-11_two_repetition_finding_labels')
LABELS = ['Atelectasis', 'Cardiomegaly', 'Lung Opacity', 'No Finding', 'Pleural Effusion', 'Support Devices']
ENCODERS = ['medsiglip-v2', 'rad-dino', 'vit-b32-timm']
NEW_ENCODER = 'vit-b32-timm'
QS = [4, 6, 8, 11, 16]
PREPS = ['train_only', 'transductive']
N_SEEDS, N_FOLDS = 20, 5
BETAS = [1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0]
C_BASE = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
GAMMAS = ['scale', 1e-08, 1e-07, 1e-06, 1e-05, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000]
# clause for few positives and checks of the join: those of the first finding-label run
MIN_TEST_POS, MIN_TRAIN_POS, MIN_MEAN_TEST_POS = 10, 50, 30
MAX_NOMATCH_SHARE, SHARE_MARGIN, MIN_ROWS_RATIO = 0.01, 0.03, 0.90


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D1R = load_script('d1_run', os.path.join(D1_DIR, 'run.py'))                    # label reader of the first finding-label run
QR2, TQ, data, CX = D1R.QR2, D1R.TQ, D1R.data, D1R.CX
EF = load_script('edge_fits', os.path.join(RESULTS, '2026-11_bands_two_repetition_edges', 'edge_fits.py'))
assert D1R.LABELS == LABELS and D1R.QS == QS and set(D1R.ENCODERS) < set(ENCODERS) <= set(QR2.MODELS) and TQ.PREPS == PREPS and EF.CAP == 20_000_000


def slug(label):
    return label.replace(' ', '_')


def set_label(label, rnd='r1'):
    """The label reader of the first finding-label run, with the folders of this run for the stored functions."""
    D1R.set_label(label)
    for mod in (QR2, TQ):
        mod.WORK, mod.STORE = os.path.join(WORK, rnd, slug(label)), os.path.join(STORE, rnd, slug(label))


# ----------------------------------------------------------------------------- the ViT-B/32 join (no model fitted)
def run_counts():
    from sklearn.model_selection import StratifiedKFold
    rows = []
    for seed in range(N_SEEDS):
        for label in LABELS:
            X, y, sub, info = D1R.finding_rows(NEW_ENCODER, seed, label)
            tr, te, yte = D1R.split_rows(y, seed)
            ytr = y[tr]
            folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(ytr)), ytr)
            rows.append({'model': NEW_ENCODER, 'seed': seed, 'label': label, **{k: v for k, v in info.items() if k != 'source_file'}, 'emb_dim': int(X.shape[1]),
                         'n_train': len(tr), 'n_test': len(te), 'train_pos': int(ytr.sum()), 'test_pos': int(yte.sum()),
                         'min_inner_fold_pos': min(int(ytr[va].sum()) for _, va in folds),
                         'train_rows_repeated_patient': int(len(tr) - len(np.unique(sub[tr]))),
                         'test_patients_also_in_train': int(np.isin(sub[te], sub[tr]).sum())})
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(HERE, 'label_counts_vit.csv'), index=False)
    C['seed_set'] = np.where(C.seed < 10, 's0_9', 's10_19')
    R = pd.read_csv(os.path.join(D1_DIR, 'label_counts.csv'))                      # the two verified encoders
    R['seed_set'] = np.where(R.seed < 10, 's0_9', 's10_19')
    jrows = []
    for (label, ss), g in C.groupby(['label', 'seed_set']):
        r = R[(R.label == label) & (R.seed_set == ss)]
        jrows.append({'label': label, 'seed_set': ss, 'max_nomatch_share': float((g.n_nomatch / g.n_parquet).max()),
                      'pos_share_min': float(g.pos_frac.min()), 'pos_share_max': float(g.pos_frac.max()),
                      'pos_share_min_verified_encoders': float(r.pos_frac.min()), 'pos_share_max_verified_encoders': float(r.pos_frac.max()),
                      'rows_min': int(g.n_rows.min()), 'rows_min_verified_encoders': int(r.n_rows.min()),
                      'ok_nomatch': bool((g.n_nomatch / g.n_parquet).max() <= MAX_NOMATCH_SHARE),
                      'ok_share': bool(g.pos_frac.min() >= r.pos_frac.min() - SHARE_MARGIN and g.pos_frac.max() <= r.pos_frac.max() + SHARE_MARGIN),
                      'ok_rows': bool(g.n_rows.min() >= MIN_ROWS_RATIO * r.n_rows.min())})
    J = pd.DataFrame(jrows)
    m = C.merge(R[R.model == 'rad-dino'], on=['seed', 'label'], suffixes=('', '_rad_dino'))
    same = (m.n_rows == m.n_rows_rad_dino) & (m.n_pos == m.n_pos_rad_dino) & (m.train_pos == m.train_pos_rad_dino) & (m.test_pos == m.test_pos_rad_dino)
    checks = {'join': {'groups': int(len(J)), 'groups_failing_nomatch': int((~J.ok_nomatch).sum()), 'groups_failing_class_share': int((~J.ok_share).sum()),
                       'groups_failing_rows': int((~J.ok_rows).sum())},
              'repeated_patients': {'max_train_rows_repeated_patient': int(C.train_rows_repeated_patient.max()),
                                    'max_test_patients_also_in_train': int(C.test_patients_also_in_train.max())},
              'same_rows_positives_and_split_counts_as_rad_dino': {'label_seed_pairs': int(len(m)), 'pairs_equal': int(same.sum())},
              'embedding_dimensions': sorted(int(x) for x in C.emb_dim.unique())}
    passed = bool(J.ok_nomatch.all() and J.ok_share.all() and J.ok_rows.all() and C.train_rows_repeated_patient.max() == 0 and C.test_patients_also_in_train.max() == 0)
    C['unit_ok'] = ((C.test_pos >= MIN_TEST_POS) & (C.train_pos >= MIN_TRAIN_POS) & (C.n_test - C.test_pos >= MIN_TEST_POS) & (C.n_train - C.train_pos >= MIN_TRAIN_POS))
    T_ = C.groupby(['seed_set', 'label']).agg(units=('unit_ok', 'size'), units_ok=('unit_ok', 'sum'), mean_rows=('n_rows', 'mean'), mean_pos_share=('pos_frac', 'mean'),
                                              mean_test_pos=('test_pos', 'mean'), min_test_pos=('test_pos', 'min'), min_train_pos=('train_pos', 'min'),
                                              min_inner_fold_pos=('min_inner_fold_pos', 'min'), mean_uncertain=('n_uncertain', 'mean'), max_nomatch=('n_nomatch', 'max')).reset_index()
    T_['testable'] = (T_.units_ok == T_.units) & (T_.mean_test_pos >= MIN_MEAN_TEST_POS)
    T_.to_csv(os.path.join(HERE, 'label_counts_vit_summary.csv'), index=False)
    J.to_csv(os.path.join(HERE, 'join_check_vit.csv'), index=False)
    D1J = json.load(open(os.path.join(D1_DIR, 'counts_check.json')))
    out = {'written': time.strftime('%Y-%m-%d %H:%M:%S'), 'verification_passed': bool(passed and D1J['verification_passed']), 'checks_vit': checks,
           'clause': {'min_test_pos': MIN_TEST_POS, 'min_train_pos': MIN_TRAIN_POS, 'min_mean_test_pos': MIN_MEAN_TEST_POS},
           'testable_vit': {ss: [l for l in LABELS if bool(T_[(T_.seed_set == ss) & (T_.label == l)].testable.iloc[0])] for ss in ('s0_9', 's10_19')},
           'testable_two_verified_encoders': D1J['testable']}
    out['testable'] = {ss: [l for l in LABELS if l in out['testable_vit'][ss] and l in D1J['testable'][ss]] for ss in ('s0_9', 's10_19')}
    with open(os.path.join(HERE, 'counts_check.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(T_.round(4).to_string())
    print(J.round(4).to_string())
    print(json.dumps(out, indent=1))


def gate(label, seed):
    """A unit is fitted only if the joins were verified and the label is testable in the seed set for all three encoders."""
    J = json.load(open(os.path.join(HERE, 'counts_check.json')))
    return bool(J['verification_passed']) and label in J['testable']['s0_9' if seed < 10 else 's10_19']


# ----------------------------------------------------------------------------- one item
def unit_data(model, seed):
    """Rows, split, patient ids, inner folds and their signature of the current label (the calls of prepare_unit of
    the insurance run; the label comes from the patched reader)."""
    from sklearn.model_selection import StratifiedKFold
    X, y, classes, fname = data.load_xy_model(model, seed)
    X_tr, y_tr, _, _, X_te, y_te = data.split_like_qsvm(X, y, seed)
    ytr, yte = np.asarray(y_tr), np.asarray(y_te)
    emb_dim = int(X.shape[1])
    del X
    sub, tr_idx, te_idx, yte2 = TQ.split_ids(model, seed)
    assert np.array_equal(yte, yte2), 'test labels differ from the recomputed split'
    folds = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(ytr)), ytr))
    h = hashlib.sha256()
    h.update(np.asarray(te_idx, np.int64).tobytes())
    for _, va in folds:
        h.update(np.asarray(va, np.int64).tobytes())
    return dict(X_tr=X_tr, X_te=X_te, ytr=ytr, yte=yte, sub_te=sub[te_idx], folds=folds, fold_sig=h.hexdigest()[:16],
                n_rep=int(len(tr_idx) - len(np.unique(sub[tr_idx]))), emb_dim=emb_dim)


def features(u, q, prep):
    Ftr, Fte = TQ.prepare(q, u['X_tr'], u['X_te'], prep)
    if prep == 'transductive':                              # must be the band-table features, bit for bit
        G_tr, G_te = data.prepare_features(q, u['X_tr'], u['X_te'])
        assert np.array_equal(Ftr, G_tr) and np.array_equal(Fte, G_te)
    return Ftr, Fte


def r2_kernel_list(Ftr, Fte, betas):
    """The two-repetition kernels of the stored insurance run, one (K_train, K_test) per beta, called in the thread
    state in which that run calls r2_kernels."""
    out = []
    for beta in betas:
        with threadpool_limits(limits=1):
            out.append(QR2.r2_kernels(Ftr, Fte, beta))
    return out


def run_unit(label, model, q, seed, prep, u, rnd, q_cs, rbf_cs, limit, n_jobs):
    name = f'{model}_q{q}'
    w, s = os.path.join(WORK, rnd, slug(label)), os.path.join(STORE, rnd, slug(label))
    dest = os.path.join(w, 'grid', prep, f'{name}_s{seed}.csv')
    if os.path.exists(dest):
        print(f'{rnd} {label} {prep} {name} seed {seed}: done, skipped', flush=True)
        return
    t0 = time.time()
    ytr, yte = u['ytr'], u['yte']
    Ftr, Fte = features(u, q, prep)
    gscale = float(QR2.kernels.gamma_scale(Ftr))
    kern = r2_kernel_list(Ftr, Fte, BETAS) if q_cs else []
    t_k = time.time() - t0
    tmp = os.path.join(os.environ.get('QFL_TMP', '/tmp'), f'qfl_e2_{os.getpid()}_{slug(label)}_{name}_s{seed}_{prep}')
    out, fits = EF.write_and_fit(tmp, seed, ytr, u['folds'], Ftr, Fte, BETAS if q_cs else [], kern, q_cs, GAMMAS if rbf_cs else [], rbf_cs, limit, n_jobs)
    del kern
    t_f = time.time() - t0 - t_k
    common = {'label': label, 'prep': prep, 'model': model, 'q': q, 'seed': seed, 'n_train': len(ytr), 'n_test': len(yte), 'train_pos': int(ytr.sum()),
              'test_pos': int(yte.sum()), 'gamma_scale': gscale, 'test_frac_outside_unit': float((np.abs(Fte) > 1.0).mean()),
              'train_rows_repeated_patient': u['n_rep'], 'fold_sig': u['fold_sig'], 'host': platform.node(), 'cpu': TQ.cpu_model(), 'limit_sec': limit,
              'kernel_sec': round(t_k, 1)}
    rows, arrs = [], {'subject': u['sub_te'].astype(np.int64), 'y': yte.astype(np.int8)}
    for arm, key in (('quantum', 'q'), ('rbf', 'rbf')):
        n = len(out[f'{key}_C'])
        bws, labels = [], []
        for j in range(n):
            m = TQ.metrics(yte, out[f'{key}_pred'][j], out[f'{key}_score'][j])
            assert abs(TQ.f1_of(yte, out[f'{key}_pred'][j]) - m['test_f1']) < 1e-12
            v = BETAS[int(out['q_bi'][j])] if key == 'q' else GAMMAS[int(out['rbf_bi'][j])]
            bw = float(v) if v != 'scale' else gscale
            bws.append(bw); labels.append(repr(v) if key == 'q' else str(v))
            rows.append({**common, 'arm': arm, 'C': float(out[f'{key}_C'][j]), 'bw': bw, 'bw_label': labels[-1], 'cv_f1': float(out[f'{key}_cv_f1'][j]),
                         'folds_stopped': int(out[f'{key}_folds_stopped'][j]), 'folds_capped': int(out[f'{key}_folds_capped'][j]),
                         'cv_max_iter': int(out[f'{key}_cv_max_iter'][j]), 'cv_max_sec': round(float(out[f'{key}_cv_max_sec'][j]), 2),
                         'full_stopped': int(out[f'{key}_full_stopped'][j]), 'full_capped': int(out[f'{key}_full_capped'][j]),
                         'full_n_iter': int(out[f'{key}_full_n_iter'][j]), 'full_sec': round(float(out[f'{key}_full_sec'][j]), 2), 'n_sv': int(out[f'{key}_n_sv'][j]),
                         'test_f1': m['test_f1'], 'test_auc': m['test_auc'], 'collapse': m['collapse'], 'n_pred_pos': m['n_pred_pos']})
        arrs.update({f'{key}_C': out[f'{key}_C'], f'{key}_bw': np.array(bws, float), f'{key}_label': np.array(labels), f'{key}_pred': out[f'{key}_pred'],
                     f'{key}_score': out[f'{key}_score']})
    prow = []
    if rnd == 'r1':                                          # the four classical candidates on the PCA features of this unit
        brow, bstore = TQ.band_c_candidates(TQ.BC_OTHERS, Ftr, ytr, Fte, yte, seed, n_jobs)
        for r in brow:
            cname = 'pca:' + r['classifier']
            m = TQ.metrics(yte, bstore[r['classifier']]['pred'], bstore[r['classifier']]['score'])
            assert abs(m['test_f1'] - r['test_f1']) < 1e-12
            prow.append({k: common[k] for k in ('label', 'prep', 'model', 'q', 'seed', 'n_train', 'n_test', 'train_pos', 'test_pos', 'fold_sig', 'host', 'cpu')} |
                        {'classifier': cname, **m, 'cv_f1': r['cv_f1'], 'hyperparams': r['hyperparams']})
            arrs['pred_' + cname] = np.asarray(bstore[r['classifier']]['pred']).astype(np.int8)
            arrs['score_' + cname] = np.asarray(bstore[r['classifier']]['score']).astype(np.float64)
    for d in (os.path.join(s, prep), os.path.join(w, 'fits', prep), os.path.join(w, 'pca', prep), os.path.join(w, 'grid', prep)):
        os.makedirs(d, exist_ok=True)
    tag = f'.{name}_s{seed}.{os.getpid()}.tmp'
    np.savez_compressed(os.path.join(s, prep, tag + '.npz'), **arrs)
    os.replace(os.path.join(s, prep, tag + '.npz'), os.path.join(s, prep, f'{name}_s{seed}.npz'))
    with open(os.path.join(w, 'fits', prep, tag), 'w') as fh:
        fh.write(fits)
    os.replace(os.path.join(w, 'fits', prep, tag), os.path.join(w, 'fits', prep, f'{name}_s{seed}.csv'))
    if prow:
        pd.DataFrame(prow).to_csv(os.path.join(w, 'pca', prep, tag), index=False)
        os.replace(os.path.join(w, 'pca', prep, tag), os.path.join(w, 'pca', prep, f'{name}_s{seed}.csv'))
    g = pd.DataFrame(rows)
    g.to_csv(os.path.join(w, 'grid', prep, tag), index=False)
    os.replace(os.path.join(w, 'grid', prep, tag), dest)                         # done marker, written last
    best = {a: gg.loc[gg.cv_f1.idxmax()] for a, gg in g.groupby('arm')}
    print(f'{rnd} {label} {prep} {name} seed={seed} ntr={len(ytr)} nte={len(yte)} | ' +
          ' '.join(f'best inner-CV {a} point C={b.C:g} bw={b.bw_label}' for a, b in best.items()) +
          f' | fits stopped {int(g.folds_stopped.sum() + g.full_stopped.sum())}, at the cap {int(g.folds_capped.sum() + g.full_capped.sum())} | '
          f'kernels {t_k:.0f}s fits {t_f:.0f}s total {time.time() - t0:.0f}s fold_sig={u["fold_sig"]}', flush=True)


def run_item(label, model, seed, limit, n_jobs, qs=QS, preps=PREPS, full=True, rnd='r1', q_cs=C_BASE, rbf_cs=C_BASE):
    if not gate(label, seed):
        print(f'{label} {model} seed {seed}: not fitted (joins not verified or label not testable in this seed set)', flush=True)
        return
    t0 = time.time()
    set_label(label, rnd)
    todo = [(q, p) for q in qs for p in preps if not os.path.exists(os.path.join(WORK, rnd, slug(label), 'grid', p, f'{model}_q{q}_s{seed}.csv'))]
    if todo:
        u = unit_data(model, seed)
        for q, prep in todo:
            run_unit(label, model, q, seed, prep, u, rnd, q_cs, rbf_cs, limit, n_jobs)
    if full and rnd == 'r1' and model == NEW_ENCODER:        # full-embedding candidates: stored for the two other encoders
        D1R.run_full(label, model, seed, n_jobs)
    print(f'item {label} {model} seed={seed} finished, {time.time() - t0:.0f}s', flush=True)


def items():
    """The 360 (label, encoder, seed) items; a static share i % W holds every label, the encoders and both seed sets."""
    return [(lab, m, s) for s in range(N_SEEDS) for lab in LABELS for m in ENCODERS]


# ----------------------------------------------------------------------------- smoke comparison (aggregates only)
D1_C, D1_BETA, D1_GAMMA = [0.01, 0.1, 1.0, 10.0, 100.0], [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0], ['scale', '0.01', '0.1', '1']


def smoke_compare(rnd='r1'):
    """Transductive units of this run against the stored per-unit rows of the first finding-label run (folder named by
    QFL_E2_D1WORK): the 30 quantum grid points that the two runs share (inner-CV F1, test F1 and AUC per point), the
    pick of the tuned RBF SVM on the stored 20-point grid, and the four PCA candidates."""
    rec = []
    for f in sorted(glob.glob(os.path.join(WORK, rnd, '*', 'grid', 'transductive', '*_q*_s*.csv'))):
        lab, base = f.split(os.sep)[-4], os.path.basename(f)
        ref = os.path.join(D1_WORK, lab, 'grid', base)
        if not os.path.exists(ref):
            continue
        a, b, ub = pd.read_csv(f), pd.read_csv(ref), pd.read_csv(os.path.join(D1_WORK, lab, 'units', base)).set_index('classifier')
        aq = a[(a.arm == 'quantum') & a.C.isin(D1_C) & a.bw.isin(D1_BETA)]
        j = aq.merge(b, on=['C', 'bw'], suffixes=('', '_stored'))
        assert len(j) == len(b) == 30, (f, len(j), len(b))
        ar = a[(a.arm == 'rbf') & a.C.isin(D1_C) & a.bw_label.astype(str).isin(D1_GAMMA)].reset_index(drop=True)
        order = [(C, g) for C in D1_C for g in D1_GAMMA]                         # candidate order of the stored grid search: C outer, gamma inner
        v = ar.set_index(['C', ar.bw_label.astype(str)])
        k = order[int(np.argmax([v.loc[x, 'cv_f1'] for x in order]))]
        r = dict(label=lab.replace('_', ' '), unit=base[:-4], host=a.host.iloc[0], host_stored=ub.host.iloc[0], quantum_points_shared=len(j),
                 quantum_points_with_a_stopped_fit=int(((j.folds_stopped > 0) | (j.full_stopped > 0)).sum()),
                 quantum_points_differing_cv_f1=int(((j.cv_f1 - j.cv_f1_stored).abs() > 1e-12).sum()), max_abs_diff_cv_f1=float((j.cv_f1 - j.cv_f1_stored).abs().max()),
                 quantum_points_differing_test_f1=int(((j.test_f1 - j.test_f1_stored).abs() > 1e-12).sum()), max_abs_diff_test_f1=float((j.test_f1 - j.test_f1_stored).abs().max()),
                 max_abs_diff_test_auc=float((j.test_auc - j.test_auc_stored).abs().max()),
                 rbf_pick_equal=bool(np.isclose(k[0], float(ub.loc['svm_rbf_cv', 'C'])) and k[1] == str(ub.loc['svm_rbf_cv', 'bw_label'])),
                 rbf_abs_diff_cv_f1=abs(float(v.loc[k, 'cv_f1']) - float(ub.loc['svm_rbf_cv', 'cv_f1'])), rbf_abs_diff_test_f1=abs(float(v.loc[k, 'test_f1']) - float(ub.loc['svm_rbf_cv', 'test_f1'])),
                 fold_signature_equal=bool(a.fold_sig.iloc[0] == ub.fold_sig.iloc[0]))
        pf, pref = os.path.join(WORK, rnd, lab, 'pca', 'transductive', base), os.path.join(D1_WORK, lab, 'units_pca', base)
        if os.path.exists(pf) and os.path.exists(pref):
            p = pd.read_csv(pf).merge(pd.read_csv(pref), on='classifier', suffixes=('', '_stored'))
            r.update(pca_candidates_compared=len(p), pca_candidates_differing_test_f1=int(((p.test_f1 - p.test_f1_stored).abs() > 1e-12).sum()),
                     pca_max_abs_diff_test_f1=float((p.test_f1 - p.test_f1_stored).abs().max()), pca_max_abs_diff_cv_f1=float((p.cv_f1 - p.cv_f1_stored).abs().max()))
        rec.append(r)
    R = pd.DataFrame(rec)
    R.to_csv(os.path.join(HERE, os.environ.get('QFL_E2_SMOKE_OUT', 'smoke_check.csv')), index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 40, 'display.max_colwidth', 30)
    print(R.to_string())
    fs = sorted(glob.glob(os.path.join(WORK, rnd, '*', 'fits', '*', '*.csv')))
    if fs:
        F = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        s = F.groupby(['arm', 'C']).agg(fits=('sec', 'size'), stopped=('stopped', 'sum'), at_cap=('hit_cap', 'sum'), median_sec=('sec', 'median'),
                                        p90_sec=('sec', lambda x: float(np.percentile(x, 90))), max_sec=('sec', 'max'), max_iter=('n_iter', 'max')).reset_index()
        s.to_csv(os.path.join(HERE, os.environ.get('QFL_E2_SMOKE_TIMES', 'smoke_fit_times.csv')), index=False)
        print(s.to_string())


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['counts', 'item', 'worker', 'smoke_compare'])
    ap.add_argument('--label')
    ap.add_argument('--model', choices=ENCODERS)
    ap.add_argument('--seeds')
    ap.add_argument('--qs', default=','.join(str(q) for q in QS))
    ap.add_argument('--preps', default=','.join(PREPS))
    ap.add_argument('--no_full', action='store_true')
    ap.add_argument('--index', type=int)
    ap.add_argument('--of', type=int)
    ap.add_argument('--round', default='r1')
    ap.add_argument('--q_cs', default=','.join(repr(c) for c in C_BASE))
    ap.add_argument('--rbf_cs', default=','.join(repr(c) for c in C_BASE))
    ap.add_argument('--limit', type=float)
    ap.add_argument('--n_jobs', type=int, default=N_THREADS)
    a = ap.parse_args()
    q_cs = [float(x) for x in a.q_cs.split(',') if x]
    rbf_cs = [float(x) for x in a.rbf_cs.split(',') if x]
    print(f'run {a.kind} root={ROOT} round={a.round} limit={a.limit} host={platform.node()} cpu={TQ.cpu_model()}', flush=True)
    if a.kind == 'counts':
        run_counts()
    elif a.kind == 'smoke_compare':
        smoke_compare(a.round)
    else:
        assert a.limit is not None and a.limit > 0, 'a wall-clock limit per fit is required'
        kw = dict(rnd=a.round, q_cs=q_cs, rbf_cs=rbf_cs)
        if a.kind == 'item':
            for s in data.parse_seeds(a.seeds):
                run_item(a.label, a.model, s, a.limit, a.n_jobs, [int(x) for x in a.qs.split(',')], a.preps.split(','), not a.no_full, **kw)
        else:
            mine = [it for i, it in enumerate(items()) if i % a.of == a.index]
            print(f'worker {a.index} of {a.of}: {len(mine)} items', flush=True)
            for lab, m, s in mine:
                run_item(lab, m, s, a.limit, a.n_jobs, **kw)
    print('run finished', flush=True)
