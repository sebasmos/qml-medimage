#!/usr/bin/env python
"""
t3_common.py -- shared pieces for results/2026-11_tier3_labels (experiments C and G).

Reuses, loaded from their files (qve/__init__ would import cuquantum):
  scripts/classical_baselines_multiseed.py : MODELS, find_input_file, split_like_qsvm
  results/2026-11_effrank/effrank_multiseed.py : data_prepare_cv (qve/process.py), bsp_statevectors
  results/2026-11_kernel_geometry/kernel_geometry_multiseed.py : model_complexity, trace_normalise
Kernels are used RAW for train and test alike (the repo's normalize_kernel_trace normalises the
square train Gram only, which is a bug; it is not used here).
"""
import importlib.util
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC

REPO = os.path.expanduser('~/orcd/pool/code/QML-MedImage')
BASE = '/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings'


def load_module(name, rel_path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, rel_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_cb = load_module('classical_baselines_multiseed', 'scripts/classical_baselines_multiseed.py')
_er = load_module('effrank_multiseed', 'results/2026-11_effrank/effrank_multiseed.py')
_kg = load_module('kernel_geometry_multiseed', 'results/2026-11_kernel_geometry/kernel_geometry_multiseed.py')

MODELS = _cb.MODELS
find_input_file = _cb.find_input_file
split_like_qsvm = _cb.split_like_qsvm
data_prepare_cv = _er.data_prepare_cv
bsp_statevectors = _er.bsp_statevectors
model_complexity = _kg.model_complexity
trace_normalise = _kg.trace_normalise

META_COLS = ['dicom_id', 'ViewPosition', 'new_insurance_type', 'gender', 'age_at_study', 'race',
             'hospital_expire_flag']

# G: pre-registered labels. name -> (column, function row-series -> bool positive, positive description)
LABELS = {
    'sex_F':         ('gender',               lambda s: s.astype(str) == 'F',                       'F'),
    'age_ge65':      ('age_at_study',         lambda s: s.astype(float) >= 65.0,                    'age>=65'),
    'view_PA':       ('ViewPosition',         lambda s: s.astype(str) == 'PA',                      'PA'),
    'race_nonwhite': ('race',                 lambda s: s.astype(str).str.split(' - ').str[0].str.strip() != 'WHITE', 'non-WHITE'),
    'mortality':     ('hospital_expire_flag', lambda s: s.astype(float) == 1.0,                     'expired'),
}
LABEL_LIST = list(LABELS)


# ----------------------------------------------------------------------------- data
def model_path(model, seed):
    base_dir, data_filter = MODELS[model]
    return find_input_file(os.path.join(base_dir, f'seed_{seed}'), data_filter)


def load_embeddings(model, seed):
    """X (n, d) float32 and the per-row metadata frame (identifiers kept only for the join)."""
    path = model_path(model, seed)
    df = pd.read_parquet(path)
    keep = [c for c in META_COLS if c in df.columns]
    meta = df[keep].reset_index(drop=True)
    X = np.stack([np.asarray(e, dtype=np.float32) for e in df['embedding'].values]).reshape(len(df), -1)
    return X, meta, os.path.basename(path)


def load_xy_insurance(model, seed):
    """Insurance label as in scripts/classical_baselines_multiseed.py::load_xy (Private = 1)."""
    X, meta, fname = load_embeddings(model, seed)
    col = 'new_insurance_type'
    ok = meta[col].notna().to_numpy()
    y_str = meta.loc[ok, col].astype(str).to_numpy()
    classes = sorted(set(y_str))
    assert classes == ['Medicaid_Medicare', 'Private'], classes
    y = (y_str == 'Private').astype(int)
    return X[ok], y, classes, fname


def attach_metadata(model, seed, meta):
    """MedSigLIP / ViT seeds >= 1 lack demographics: take them from the RAD-DINO parquet of the same
    seed via dicom_id. Requires 100 % coverage and agreement on ViewPosition and new_insurance_type."""
    need = [c for c in ['gender', 'age_at_study', 'race', 'hospital_expire_flag'] if c not in meta.columns]
    if not need:
        return meta, 'own'
    ref = pd.read_parquet(model_path('rad-dino', seed), columns=META_COLS)
    assert ref.dicom_id.is_unique and meta.dicom_id.is_unique
    merged = meta.merge(ref, on='dicom_id', how='left', suffixes=('', '_ref'), validate='one_to_one')
    assert len(merged) == len(meta)
    missing = merged['gender'].isna().sum() if 'gender' in merged else len(merged)
    if missing:
        raise RuntimeError(f'{model} seed {seed}: {missing} rows without a rad-dino match on dicom_id')
    for c in ['ViewPosition', 'new_insurance_type']:
        if not (merged[c].astype(str) == merged[f'{c}_ref'].astype(str)).all():
            raise RuntimeError(f'{model} seed {seed}: {c} disagrees with rad-dino parquet')
    merged = merged[[c for c in merged.columns if not c.endswith('_ref')]]
    return merged, 'joined_from_rad-dino_on_dicom_id'


def make_label(meta, label):
    col, fn, _ = LABELS[label]
    s = meta[col]
    ok = s.notna().to_numpy()
    y = np.zeros(len(s), dtype=int)
    y[ok] = fn(s[ok]).to_numpy().astype(int)
    return y, ok


# ----------------------------------------------------------------------------- kernels
def statevectors_chunked(F, rows=256):
    S, n = F.shape
    psi = np.empty((S, 2 ** n), dtype=np.complex128)
    for a in range(0, S, rows):
        psi[a:a + rows] = bsp_statevectors(F[a:a + rows])
    return psi


def gram_abs2(psi_a, psi_b, chunk=256):
    K = np.empty((psi_a.shape[0], psi_b.shape[0]), dtype=np.float64)
    psi_b_H = psi_b.conj().T
    for a in range(0, psi_a.shape[0], chunk):
        K[a:a + chunk] = np.abs(psi_a[a:a + chunk] @ psi_b_H) ** 2
    return K


def quantum_kernels(Ftr, Fte, beta=1.0):
    """Raw fidelity kernels of qve.core.make_bsp on angles beta * F: K_train (unit diagonal) and
    K_test (test x train), both rounded to 8 dp like qve/core.py::get_kernel_matrix."""
    psi_tr = statevectors_chunked(beta * Ftr)
    psi_te = statevectors_chunked(beta * Fte)
    K_train = np.round(gram_abs2(psi_tr, psi_tr), 8)
    np.fill_diagonal(K_train, 1.0)
    K_test = np.round(gram_abs2(psi_te, psi_tr), 8)
    del psi_tr, psi_te
    return K_train, K_test


def rbf_kernels(Ftr, Fte, gamma):
    return rbf_kernel(Ftr, gamma=gamma), rbf_kernel(Fte, Ftr, gamma=gamma)


def gamma_scale(Ftr):
    return 1.0 / (Ftr.shape[1] * Ftr.var())


# ----------------------------------------------------------------------------- evaluation
def test_metrics(y_true, y_pred, decision):
    f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    npos = int(np.sum(y_pred == 1))
    return {'test_f1': f1,
            'test_accuracy': float(accuracy_score(y_true, y_pred)),
            'test_auc_decision': float(roc_auc_score(y_true, decision)),
            'n_pred_pos': npos,
            'collapse': int(npos == 0 or f1 == 0.0)}


def fit_precomputed(K_train, y_train, K_test, y_test, C, seed, cw='balanced'):
    t0 = time.time()
    svc = SVC(kernel='precomputed', C=C, class_weight=cw, random_state=seed)
    svc.fit(K_train, y_train)
    row = test_metrics(y_test, svc.predict(K_test), svc.decision_function(K_test))
    row['n_sv'] = int(svc.n_support_.sum())
    row['fit_sec'] = round(time.time() - t0, 3)
    return row


def cv_f1_precomputed(K_train, y_train, folds, C_grid, cw='balanced'):
    """Mean minority-class F1 over the folds for each C (SVC on the precomputed train Gram)."""
    out = {}
    for C in C_grid:
        scores = []
        for tr, va in folds:
            svc = SVC(kernel='precomputed', C=C, class_weight=cw)
            svc.fit(K_train[np.ix_(tr, tr)], y_train[tr])
            pred = svc.predict(K_train[np.ix_(va, tr)])
            scores.append(f1_score(y_train[va], pred, pos_label=1, zero_division=0))
        out[C] = float(np.mean(scores))
    return out


def parse_seeds(s):
    lo, hi = (s.split('-') + [None])[:2]
    return list(range(int(lo), int(hi) + 1)) if hi else [int(x) for x in s.split(',')]
