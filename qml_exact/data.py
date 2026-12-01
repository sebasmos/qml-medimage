"""
qml_exact.data -- parquet loading, labels, the paper split and the paper preprocessing.

Validated in:
  * find_input_file / load_xy / split_like_qsvm / MODELS: scripts/classical_baselines_multiseed.py
    (results/2026-11_baselines, jobs 27389072 + 27390968; reproduces master_long.csv svm_linear rows)
  * load_xy_model / split_and_prepare: results/2026-11_kernel_geometry/kernel_geometry_multiseed.py
    (job 27396517) and results/2026-11_scale/scale_regime_multiseed.py (q == 'full' branch)
  * load_embeddings / load_xy_insurance / attach_metadata / make_label / LABELS:
    results/2026-11_tier3_labels/t3_common.py (jobs 27402612, 27403298, 27403304)
  * data_prepare_cv is qve/process.py::data_prepare_cv loaded from its file (qve/__init__ imports
    cuquantum, which is not importable on CPU nodes).
"""
import importlib.util
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # clone root, from this file (was ~/orcd/pool/code/QML-MedImage, a link to it)
# Root of a local copy of the gated Hugging Face dataset MITCriticalData/qml-mimic-cxr-embeddings;
# set QML_EMBEDDINGS_DIR to point at it (the default is the path used on the MIT ORCD cluster).
BASE = os.environ.get('QML_EMBEDDINGS_DIR', '/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings')

# key -> (seed folder root, file-name filter).  Notes on what the folders really hold:
#  * medsiglip-448: the v2 folder, all 20 seeds google/medsiglip-448 (types 5, 9, 11).  The old folder
#    medsiglip-448-embeddings/ MIXES models (seed 0 MedSigLIP, seeds 1 to 19 generic SigLIP) and is
#    reachable only through the explicit key 'medsiglip-448-legacy-mixed' (warns when resolved).
#  * vit-patch32-*: timm vit_base_patch32_224.augreg_in21k_ft_in1k weights, NOT the Google checkpoint
#    (the Google one is vit-base-patch32-224-in21k-embeddings, not mapped here).
#  * vit-patch16-in21k-cls: google/vit-base-patch16-224-in21k, only 10 seeds exist on the cluster.
MODELS = {
    'medsiglip-448':   (f'{BASE}/medsiglip-448-embeddings-v2/20-seeds',      'data_type9'),
    'rad-dino':        (f'{BASE}/rad-dino-embeddings/20-seeds',              'data_type9'),
    'vit-patch32-cls': (f'{BASE}/vit-base-patch32-224-embeddings/20-seeds',  'data_type9+cls_embedding'),
    'vit-patch32-gap': (f'{BASE}/vit-base-patch32-224-embeddings/20-seeds',  'data_type9+gap_embedding'),
    'vit-patch16-in21k-cls': (f'{BASE}/vit-base-patch16-224-in21k-embeddings/20-seeds', 'data_type9+cls_embedding'),
}
MODEL_LIST = list(MODELS)

# Reachable only by explicit key; never part of MODEL_LIST, so no loop picks it up by accident.
LEGACY_MODELS = {
    'medsiglip-448-legacy-mixed': (f'{BASE}/medsiglip-448-embeddings/20-seeds', 'data_type9'),
}
LEGACY_WARNING = (
    "'{key}' resolves to the OLD mixed folder medsiglip-448-embeddings/20-seeds: seed 0 is real "
    "google/medsiglip-448 but seeds 1 to 19 are generic SigLIP (see WARNING_MIXED_MODELS.txt there). "
    "Results from it must not be quoted as MedSigLIP; use 'medsiglip-448' (the v2 folder).")

# Keys that used to exist and now fail loudly instead of pointing at a folder that is absent.
REMOVED_MODELS = {
    'vit-patch16-cls': (
        "'vit-patch16-cls' pointed at vit-base-patch16-224-embeddings/, which does not exist on the "
        "cluster. The ViT-B/16 files that exist are google/vit-base-patch16-224-in21k (10 seeds): "
        "use 'vit-patch16-in21k-cls'."),
}


class LegacyEmbeddingsWarning(UserWarning):
    """Raised (as a warning) when a key resolves to the old mixed MedSigLIP folder."""


def resolve_model(model):
    """(seed folder root, file filter) for an embedding key.  Unknown and removed keys raise KeyError
    with a clear message; the legacy key resolves but emits LegacyEmbeddingsWarning."""
    if model in MODELS:
        return MODELS[model]
    if model in LEGACY_MODELS:
        warnings.warn(LEGACY_WARNING.format(key=model), LegacyEmbeddingsWarning, stacklevel=2)
        return LEGACY_MODELS[model]
    if model in REMOVED_MODELS:
        raise KeyError(REMOVED_MODELS[model])
    raise KeyError(f'unknown embedding key {model!r}; valid keys: {MODEL_LIST + list(LEGACY_MODELS)}')
INSURANCE_COLS = ['new_insurance_type', 'insurance', 'insurance_type']


def load_module(name, rel_path):
    """Import a repo file by path without executing its package __init__."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, rel_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# qve/process.py::data_prepare_cv: StandardScaler(fit train) -> PCA(q, fit train) -> MinMaxScaler
# [-1, 1] fitted on train + test (fix_leakage=False); the "data_train_full / data_test" features
# of scripts/qsvm_cuda_embeddings_insurance.py::run_qsvm_splits.
data_prepare_cv = load_module('qve_process', 'qve/process.py').data_prepare_cv


# ----------------------------------------------------------------------------- files and labels
def find_input_file(seed_dir, data_filter):
    """Exactly one .parquet/.pkl in seed_dir whose name contains every '+'-separated part of data_filter.
    [scripts/classical_baselines_multiseed.py]"""
    parts = data_filter.split('+')
    files = sorted(
        os.path.join(seed_dir, fn) for fn in os.listdir(seed_dir)
        if (fn.endswith('.parquet') or fn.endswith('.pkl')) and all(p in fn for p in parts)
    )
    if len(files) != 1:
        raise FileNotFoundError(f'expected exactly one file in {seed_dir} matching {data_filter}, got {len(files)}')
    return files[0]


def model_path(model, seed):
    base_dir, data_filter = resolve_model(model)
    return find_input_file(os.path.join(base_dir, f'seed_{seed}'), data_filter)


def load_xy(path):
    """X (n, d) float32, y = LabelEncoder on the insurance column (Medicaid_Medicare = 0, Private = 1),
    classes list.  [scripts/classical_baselines_multiseed.py::load_xy]"""
    df = pd.read_parquet(path) if path.endswith('.parquet') else pd.read_pickle(path)
    if 'embedding' not in df.columns:
        raise ValueError("Column 'embedding' not found")
    col = next(c for c in INSURANCE_COLS if c in df.columns)
    df = df[[col, 'embedding']].dropna(subset=[col, 'embedding']).copy()
    le = LabelEncoder()
    y = le.fit_transform(df[col].astype(str).values)
    classes = le.classes_.tolist()
    if len(classes) != 2:
        raise ValueError(f'Binary expected, found {classes}')
    X = np.stack([np.asarray(e, dtype=np.float32) for e in df['embedding'].values]).reshape(len(df), -1)
    return X, y, classes


def load_xy_model(model, seed):
    """(X, y, classes, basename) for a (model, seed).  [kernel_geometry_multiseed.py::load_xy]"""
    path = model_path(model, seed)
    X, y, classes = load_xy(path)
    return X, y, classes, os.path.basename(path)


# ----------------------------------------------------------------------------- split and features
def split_like_qsvm(X, y, seed):
    """80/10/10 stratified: train_test_split(test_size=0.2, stratify=y, random_state=seed) then 50/50
    on the remainder with the same random_state.  Returns X_train, y_train, X_val, y_val, X_test, y_test.
    [scripts/classical_baselines_multiseed.py::split_like_qsvm = run_qsvm_splits of the paper]"""
    indices = np.arange(len(X))
    X_train, X_temp, y_train, y_temp, idx_train, idx_temp = train_test_split(
        X, y, indices, test_size=0.2, stratify=y, random_state=seed)
    X_val, X_test, y_val, y_test, idx_val, idx_test = train_test_split(
        X_temp, y_temp, idx_temp, test_size=0.5, stratify=y_temp, random_state=seed)
    return X_train, y_train, X_val, y_val, X_test, y_test


def prepare_features(q, X_tr, X_te):
    """Angle features of the paper: data_prepare_cv(q, train, test, fix_leakage=False, pi_angles=False)
    as float64; q == 'full' skips PCA (StandardScaler and MinMax[-1, 1] on train + test only).
    [kernel_geometry_multiseed.py / scale_regime_multiseed.py::split_and_prepare]"""
    if q == 'full':
        std = StandardScaler().fit(X_tr)
        F_tr, F_te = std.transform(X_tr), std.transform(X_te)
        mm = MinMaxScaler(feature_range=(-1, 1)).fit(np.append(F_tr, F_te, axis=0))
        F_tr, F_te = mm.transform(F_tr), mm.transform(F_te)
    else:
        F_tr, F_te = data_prepare_cv(int(q), X_tr, X_te, fix_leakage=False, pi_angles=False)
    return np.asarray(F_tr, dtype=np.float64), np.asarray(F_te, dtype=np.float64)


def split_and_prepare(X, y, q, seed):
    """Paper split + prepare_features -> F_tr, F_te, y_tr, y_te (float64 features, int labels)."""
    X_tr, y_tr, _, _, X_te, y_te = split_like_qsvm(X, y, seed)
    F_tr, F_te = prepare_features(q, X_tr, X_te)
    return F_tr, F_te, np.asarray(y_tr), np.asarray(y_te)


def parse_seeds(s):
    """'0-9' -> [0..9]; '0,3,5' -> [0, 3, 5]."""
    lo, hi = (str(s).split('-') + [None])[:2]
    return list(range(int(lo), int(hi) + 1)) if hi else [int(x) for x in str(s).split(',')]


# ----------------------------------------------------------------------------- other labels (tier3_labels, G)
META_COLS = ['dicom_id', 'ViewPosition', 'new_insurance_type', 'gender', 'age_at_study', 'race',
             'hospital_expire_flag']

# name -> (column, row-series -> bool positive, positive description); pre-registered in
# results/2026-11_tier3_labels/README.md before any run.
LABELS = {
    'sex_F':         ('gender',               lambda s: s.astype(str) == 'F',                       'F'),
    'age_ge65':      ('age_at_study',         lambda s: s.astype(float) >= 65.0,                    'age>=65'),
    'view_PA':       ('ViewPosition',         lambda s: s.astype(str) == 'PA',                      'PA'),
    'race_nonwhite': ('race',                 lambda s: s.astype(str).str.split(' - ').str[0].str.strip() != 'WHITE', 'non-WHITE'),
    'mortality':     ('hospital_expire_flag', lambda s: s.astype(float) == 1.0,                     'expired'),
}
LABEL_LIST = list(LABELS)


def load_embeddings(model, seed):
    """X (n, d) float32 and the per-row metadata frame (identifiers kept only for the join).
    [t3_common.py::load_embeddings]"""
    path = model_path(model, seed)
    df = pd.read_parquet(path)
    keep = [c for c in META_COLS if c in df.columns]
    meta = df[keep].reset_index(drop=True)
    X = np.stack([np.asarray(e, dtype=np.float32) for e in df['embedding'].values]).reshape(len(df), -1)
    return X, meta, os.path.basename(path)


def load_xy_insurance(model, seed):
    """Insurance label as load_xy (Private = 1) but through load_embeddings.  [t3_common.py]"""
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
    seed via dicom_id.  Requires 100 % coverage and agreement on ViewPosition and new_insurance_type.
    Returns (meta, 'own' | 'joined_from_rad-dino_on_dicom_id').  [t3_common.py::attach_metadata]"""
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
    """0/1 label from LABELS and the mask of rows with a non-missing value.  [t3_common.py::make_label]"""
    col, fn, _ = LABELS[label]
    s = meta[col]
    ok = s.notna().to_numpy()
    y = np.zeros(len(s), dtype=int)
    y[ok] = fn(s[ok]).to_numpy().astype(int)
    return y, ok
