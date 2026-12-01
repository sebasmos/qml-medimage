#!/usr/bin/env python3
"""ext_common.py: shared data preparation, model definitions, CPU/GPU runners, and selftests
for results/2026-11_favourable_regime_controls_ext/.

Reproduces exact stored definitions of the five comparator controls with training-only MinMax
rescaling (fix_leakage=True) on both the 20 original subsets (s20) and the 18 random
patient-disjoint groups (g18):
  - full_hgb_rt : HistGradientBoostingClassifier (72-point HGB_GRID) on full embedding
  - full_mlp_s1 : OversampleMLP / SnapMLP cumulative stages 0..1 on full embedding (576 pts)
  - pca_mlp_s2  : OversampleMLP / SnapMLP cumulative stages 0..2 on PCA features (804 pts)
  - pca_mlp_s3  : OversampleMLP / SnapMLP cumulative stages 0..3 on PCA features (1,764 pts)
  - pca_mlp_s4  : OversampleMLP / SnapMLP cumulative stages 0..4 on PCA features (2,562 pts)

Imports stored scripts read-only without editing any stored file.
Zero per-row identifiers, embeddings, labels, kernels, or predictions are written or printed.
"""
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
import warnings

import numpy as np
from joblib import Parallel, delayed, parallel_backend
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelBinarizer, StandardScaler
from sklearn.utils import check_random_state, gen_batches, shuffle
from sklearn.utils.class_weight import compute_sample_weight

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
REPO = os.path.dirname(RESULTS)
WG2_DIR = os.path.join(RESULTS, '2026-11_favourable_regime_widegrid2')
CMP_DIR = os.path.join(RESULTS, '2026-11_favourable_regime_comparators')
QCP_DIR = os.path.join(RESULTS, '2026-11_favourable_regime_comparators_mlp')
MLX_DIR = os.path.join(RESULTS, '2026-11_favourable_regime_comparators_mlp_ext')
DP_DIR = os.path.join(RESULTS, '2026-11_bands_disjoint_pool')

for _p in (HERE, MLX_DIR, QCP_DIR, REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)
_pp = os.environ.get('PYTHONPATH', '')
_pp_parts = [x for x in (HERE, MLX_DIR, QCP_DIR, REPO, _pp) if x]
os.environ['PYTHONPATH'] = ':'.join(dict.fromkeys(_pp_parts))

warnings.filterwarnings('ignore', category=ConvergenceWarning)

VARIANT = 'bsp_r2'
MODEL_LIST = ['medsiglip-448', 'rad-dino']
MODEL_LABEL = {'medsiglip-448': 'medsiglip-448-v2', 'rad-dino': 'rad-dino'}
LABEL_TO_KEY = {v: k for k, v in MODEL_LABEL.items()}
MODEL_TO_DP = {'medsiglip-448': 'medsiglip-v2', 'rad-dino': 'rad-dino'}
Q_LIST = [4, 6, 8, 11, 16]
DESIGNS = ['s20', 'g18']
STAGES = ['full_hgb_rt', 'full_mlp_s1', 'pca_mlp_s2', 'pca_mlp_s3', 'pca_mlp_s4']
STAGE_META = {
    'full_hgb_rt': {'kind': 'hgb', 'fs': 'full', 'max_stage': 0, 'gpu_capable': False},
    'full_mlp_s1': {'kind': 'mlp', 'fs': 'full', 'max_stage': 1, 'gpu_capable': True},
    'pca_mlp_s2':  {'kind': 'mlp', 'fs': 'pca',  'max_stage': 2, 'gpu_capable': True},
    'pca_mlp_s3':  {'kind': 'mlp', 'fs': 'pca',  'max_stage': 3, 'gpu_capable': True},
    'pca_mlp_s4':  {'kind': 'mlp', 'fs': 'pca',  'max_stage': 4, 'gpu_capable': True},
}
SHUFFLE_SEED = 20261125
N_POOL = 42837
N_SUB = 2370
K_SUBSETS = 18
N_SEEDS = 20
SCORE_TOL = 0.0042


def _load_module(name, path, register=False):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    if register:
        sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Preserve BLAS thread settings when importing dp_run.py.
_SAVED_ENV = {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}
dp = _load_module('dp_run_ext_ref', os.path.join(DP_DIR, 'dp_run.py'))
for _k, _v in _SAVED_ENV.items():
    if _v is None:
        os.environ.pop(_k, None)
    else:
        os.environ[_k] = _v

wg2 = _load_module('wg2_run_ext_ref', os.path.join(WG2_DIR, 'wg2_run.py'))
cmp = _load_module('cmp_run_ext_ref', os.path.join(CMP_DIR, 'cmp_run.py'))
cmp.wg2, cmp.data, cmp.geometry, cmp.kernels = wg2, wg2.data, wg2.geometry, wg2.kernels

import mlx_grid as MLX  # noqa: E402
G = MLX.G
qcp = _load_module('qcp_run_ext_ref', os.path.join(QCP_DIR, 'qcp_run.py'))
qcp.cmp = cmp

with open(os.path.join(QCP_DIR, 'stage_grids.json')) as _f:
    _RAW_STAGE_GRIDS = json.load(_f)['stages']
try:
    _STAGE4_INFO = MLX.stage4()
except AssertionError:
    with open(os.path.join(MLX_DIR, 'cost_stage4.json')) as _cf:
        _STAGE4_INFO = json.load(_cf)['stage4']
assert _STAGE4_INFO['n_points'] == 2268 and _STAGE4_INFO['n_fits_per_fold'] == 378
assert _STAGE4_INFO['lists_stage4'] == {'alpha': [0, 5], 'net': [6, 10], 'lr': [2, 8], 'pat': [3, 8]}

STAGE_GRIDS = {
    '0': _RAW_STAGE_GRIDS['0'],
    '1': _RAW_STAGE_GRIDS['1'],
    '2': _RAW_STAGE_GRIDS['2'],
    '3': _RAW_STAGE_GRIDS['3'],
    '4': {'pca': _STAGE4_INFO['lists_stage4'], 'full': None},
}

assert dp.SHUFFLE_SEED == SHUFFLE_SEED and dp.N_POOL == N_POOL and dp.N_SUB == N_SUB and dp.K_SUBSETS == K_SUBSETS
SUBSETS_G18 = dp.make_subsets(N_POOL)
_POOL_CACHE = {}


def git_commit_hash():
    try:
        out = subprocess.check_output(['git', '-C', REPO, 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL)
        return out.decode('utf-8').strip()
    except Exception:
        return 'unknown'


def code_md5():
    h = hashlib.md5()
    files = [
        os.path.join(HERE, 'ext_common.py'),
        os.path.join(HERE, 'ext_run.py'),
        os.path.join(WG2_DIR, 'wg2_run.py'),
        os.path.join(CMP_DIR, 'cmp_run.py'),
        os.path.join(QCP_DIR, 'qcp_grid.py'),
        os.path.join(QCP_DIR, 'qcp_run.py'),
        os.path.join(MLX_DIR, 'mlx_grid.py'),
        os.path.join(DP_DIR, 'dp_run.py'),
        os.path.join(REPO, 'qml_exact', 'data.py'),
        os.path.join(REPO, 'qml_exact', 'kernels.py'),
        os.path.join(REPO, 'qml_exact', 'geometry.py'),
        os.path.join(REPO, 'qve', 'process.py'),
    ]
    for f in files:
        if os.path.exists(f):
            with open(f, 'rb') as fh:
                h.update(fh.read())
    return h.hexdigest()


def parse_unit_id(unit_id):
    """Parse 's20:medsiglip-448:q4:0' (or model_label) -> (design, model_key, q, unit_index)."""
    parts = unit_id.strip().split(':')
    assert len(parts) == 4, f'invalid unit_id: {unit_id}'
    design, m, q_s, idx_s = parts
    assert design in DESIGNS, f'invalid design: {design}'
    model_key = LABEL_TO_KEY.get(m, m)
    assert model_key in MODEL_LIST, f'invalid model: {m}'
    q = int(q_s[1:]) if q_s.startswith('q') else int(q_s)
    assert q in Q_LIST, f'invalid q: {q}'
    idx = int(idx_s)
    max_idx = N_SEEDS if design == 's20' else K_SUBSETS
    assert 0 <= idx < max_idx, f'invalid unit_index {idx} for {design}'
    return design, model_key, q, idx


def format_unit_id(design, model_key, q, idx):
    return f'{design}:{model_key}:q{int(q)}:{int(idx)}'


def part_filename(stage, design, model_key, q, idx):
    prefix = 's' if design == 's20' else 'k'
    return f'{design}_{MODEL_LABEL[model_key]}_{VARIANT}_q{int(q)}_{prefix}{int(idx):02d}.json'


def part_path(out_dir, stage, design, model_key, q, idx):
    return os.path.join(out_dir, stage, part_filename(stage, design, model_key, q, idx))


def all_units_for_design(design):
    if design == 's20':
        return [format_unit_id('s20', m, q, s) for q in Q_LIST for m in MODEL_LIST for s in range(N_SEEDS)]
    return [format_unit_id('g18', m, q, k) for q in Q_LIST for m in MODEL_LIST for k in range(K_SUBSETS)]


def all_units_both_designs():
    return all_units_for_design('s20') + all_units_for_design('g18')


def _resolve_s20_parquet(model_key, seed, data_base=None):
    base = data_base or os.environ.get('QML_DATA_BASE') or wg2.data.BASE
    if model_key == 'medsiglip-448':
        seed_dir = os.path.join(base, 'medsiglip-448-embeddings-v2', '20-seeds', f'seed_{int(seed)}')
    elif model_key == 'rad-dino':
        seed_dir = os.path.join(base, 'rad-dino-embeddings', '20-seeds', f'seed_{int(seed)}')
    else:
        raise KeyError(model_key)
    return wg2.data.find_input_file(seed_dir, 'data_type9')


def _load_pool_cached(model_key, pool_dir=None):
    pdir = pool_dir or os.environ.get('QML_POOL_DIR') or dp.POOL_DIR
    dp_key = MODEL_TO_DP[model_key]
    cache_key = (pdir, dp_key)
    if cache_key not in _POOL_CACHE:
        path = os.path.join(pdir, dp.POOL_FILES[dp_key])
        p = np.load(path)
        X = p['X'].astype(np.float64)
        y = p['y'].astype(np.int64)
        assert len(X) == N_POOL and len(y) == N_POOL, (model_key, X.shape, y.shape)
        _POOL_CACHE[cache_key] = (X, y)
    return _POOL_CACHE[cache_key]


def build_unit(design, model_key, q, unit_index, data_base=None, pool_dir=None):
    """Build exact train/test features (PCA train_only + full StandardScaler) and engineered labels.
    Matches fdp_s20_run.py (for s20) and fdp_ctrl_run.py (for g18) line-by-line."""
    t0 = time.time()
    q = int(q)
    idx = int(unit_index)
    if design == 's20':
        path = _resolve_s20_parquet(model_key, idx, data_base=data_base)
        X, y_ins, _ = wg2.data.load_xy(path)
        X_tr, _, _, _, X_te, _ = wg2.data.split_like_qsvm(X, y_ins, idx)
        del X
        shuffle_seed = None
    elif design == 'g18':
        X_pool, y_pool = _load_pool_cached(model_key, pool_dir=pool_dir)
        sub_idx = SUBSETS_G18[idx]
        X_tr, _, _, _, X_te, _ = wg2.data.split_like_qsvm(X_pool[sub_idx], y_pool[sub_idx], idx)
        shuffle_seed = SHUFFLE_SEED
    else:
        raise ValueError(design)

    F_tr, F_te = wg2.data.data_prepare_cv(q, X_tr, X_te, fix_leakage=True, pi_angles=False)
    F_tr = np.asarray(F_tr, dtype=np.float64)
    F_te = np.asarray(F_te, dtype=np.float64)
    test_out = int((np.abs(F_te) > 1.0 + 1e-12).any(axis=1).sum())
    max_te_ang = float(np.abs(F_te).max())

    sc = StandardScaler().fit(X_tr)
    G_tr = sc.transform(X_tr).astype(np.float64)
    G_te = sc.transform(X_te).astype(np.float64)
    del X_tr, X_te

    N, n_te = len(F_tr), len(F_te)
    F_u = np.vstack([F_tr, F_te])
    Kq_u, _, _ = wg2.kernels.featuremap_kernels(wg2.kernels.variant_by_name(VARIANT), F_u, F_u[:1])
    s_pca = wg2.kernels.gamma_scale(F_tr)
    Kr_u = rbf_kernel(F_u, gamma=s_pca)
    syn = wg2.geometry.synthetic_labels(Kq_u, Kr_u, wg2.LAMBDA_MAIN)
    del Kq_u, Kr_u
    y01 = wg2.canonical(syn['huang'])
    y_tr, y_te = y01[:N], y01[N:]
    ok = (min(int(y_tr.sum()), N - int(y_tr.sum())) >= wg2.MIN_TRAIN_CLASS and
          min(int(y_te.sum()), n_te - int(y_te.sum())) >= wg2.MIN_TEST_CLASS)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=idx).split(np.zeros(N), y_tr)) if ok else []
    return {
        'design': design,
        'model_key': model_key,
        'model': MODEL_LABEL[model_key],
        'q': q,
        'unit_index': idx,
        'unit_id': format_unit_id(design, model_key, q, idx),
        'shuffle_seed': shuffle_seed,
        'F_tr': F_tr, 'F_te': F_te,
        'G_tr': G_tr, 'G_te': G_te,
        'y_tr': y_tr, 'y_te': y_te,
        'folds': folds,
        'n_train': N, 'n_test': n_te,
        'pos_frac_train': float(y_tr.mean()),
        'pos_frac_test': float(y_te.mean()),
        'test_rows_outside_range': test_out,
        'max_abs_test_angle': max_te_ang,
        'degenerate': int(not ok),
        'sec_prep': round(time.time() - t0, 3),
    }


def build_mlp_plan(fs, max_stage):
    """Return cumulative (traj_variants, point_meta, stage_list) for stages 0..max_stage."""
    traj_variants = {}
    point_meta = {}
    stages_run = list(range(max_stage + 1))
    for k in stages_run:
        lists = STAGE_GRIDS[str(k)][fs]
        assert lists is not None, f'stage {k} has no grid for {fs}'
        pats = G.values('pat', *lists['pat'])
        for order_i, p in enumerate(G.points(lists)):
            kk = G.key(*p)
            if kk not in point_meta:
                point_meta[kk] = (k, order_i, float(p[0]), p[1], float(p[2]), int(p[3]), int(G.cap_of(*p)))
        for t in G.trajectories(lists):
            s = traj_variants.setdefault(t, set())
            for pat in pats:
                s.add((int(pat), int(G.cap_of(*t, pat))))
    traj_variants = {t: sorted(vs) for t, vs in traj_variants.items()}
    return traj_variants, point_meta, stages_run


# ----------------------------------------------------------------------------- full_hgb_rt (CPU)
def run_full_hgb_rt(unit, n_jobs):
    """Exact cmp_run.arm_grid('full_hgb_rt', 'hgb', ...) on full embedding (72-point HGB_GRID)."""
    t0 = time.time()
    G_tr, y_tr, G_te, y_te = unit['G_tr'], unit['y_tr'], unit['G_te'], unit['y_te']
    seed = unit['unit_index']
    est = HistGradientBoostingClassifier(random_state=seed)
    fit_kw = {'sample_weight': compute_sample_weight('balanced', y_tr)}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    gs = GridSearchCV(est, cmp.HGB_GRID, scoring='accuracy', cv=cv, n_jobs=n_jobs, refit=True, error_score=np.nan)
    with parallel_backend('loky', inner_max_num_threads=1):
        gs.fit(G_tr, y_tr, **fit_kw)
    t_cv_refit = time.time() - t0
    best, bp, res = gs.best_estimator_, gs.best_params_, gs.cv_results_
    prob = best.predict_proba(G_te)[:, 1]
    sc = wg2.test_scores(y_te, best.predict(G_te), prob)
    means = np.asarray(res['mean_test_score'], float)
    folds_arr = np.column_stack([res[f'split{f}_test_score'] for f in range(5)])
    sub = [means[i] for i, p in enumerate(res['params']) if cmp._in_grid(p, cmp.HGB_STORED)]
    edge_flags = {}
    for ax in ('learning_rate', 'max_depth', 'max_iter', 'min_samples_leaf'):
        edge_flags[f'{ax}_lo'] = int(bp[ax] == cmp.HGB_GRID[ax][0])
        edge_flags[f'{ax}_hi'] = int(bp[ax] == cmp.HGB_GRID[ax][-1])
    hp_norm = {
        'learning_rate': float(bp['learning_rate']),
        'max_depth': None if bp['max_depth'] is None else int(bp['max_depth']),
        'max_iter': int(bp['max_iter']),
        'min_samples_leaf': int(bp['min_samples_leaf']),
    }
    return {
        'hyperparams': hp_norm,
        'scores': {
            'cv_acc': float(gs.best_score_),
            'acc': float(sc['acc']),
            'bacc': float(sc['bacc']),
            'f1': float(sc['f1']),
            'auc': float(sc['auc']),
        },
        'diagnostics': {
            'n_grid': int(len(means)),
            'n_cv_fits_failed': int(np.isnan(folds_arr).sum()),
            'cv_acc_stored_grid': float(np.nanmax(sub)),
            'n_stored_grid': int(len(sub)),
            'pick_in_stored_grid': int(cmp._in_grid(bp, cmp.HGB_STORED)),
            'hp_str': ';'.join(f'{k}={v}' for k, v in sorted(bp.items())),
            'edge_flags': edge_flags,
        },
        'sec_cv': round(t_cv_refit, 3),
        'sec_refit': 0.0,
    }


# ----------------------------------------------------------------------------- MLP CPU engine (exact SnapMLP)
def run_mlp_cpu(stage_name, unit, n_jobs):
    meta = STAGE_META[stage_name]
    fs, max_stage = meta['fs'], meta['max_stage']
    X_tr, X_te = (unit['F_tr'], unit['F_te']) if fs == 'pca' else (unit['G_tr'], unit['G_te'])
    y_tr, y_te, folds, seed = unit['y_tr'], unit['y_te'], unit['folds'], unit['unit_index']

    t_cv0 = time.time()
    traj_variants, point_meta, stages_run = build_mlp_plan(fs, max_stage)
    todo = sorted(traj_variants.keys(), key=lambda t: (-qcp.n_weights(t[1], X_tr.shape[1]), t))
    jobs = [(t, f, traj_variants[t]) for t in todo for f in range(len(folds))]
    with parallel_backend('loky', inner_max_num_threads=1):
        res = Parallel(n_jobs=n_jobs)(
            delayed(qcp.traj_fold)(X_tr, y_tr, folds[f][0], folds[f][1], t[0], t[1], t[2], vs, seed)
            for t, f, vs in jobs
        )
    sec_cv = time.time() - t_cv0

    rows, stats = _collect_mlp_rows(todo, traj_variants, point_meta, len(folds), res)
    t_ref0 = time.time()
    bp, pool = qcp.pick_of(rows, max_stage)
    sc, ref_ep, ref_lim = qcp.refit(X_tr, y_tr, X_te, y_te, bp, seed)
    sec_refit = time.time() - t_ref0
    return _format_mlp_result(fs, max_stage, stages_run, rows, bp, pool, sc, ref_ep, ref_lim, stats, sec_cv, sec_refit)


def _collect_mlp_rows(todo, traj_variants, point_meta, n_folds, res):
    rows = []
    n_at_cap_total = 0
    max_ep_total = 0
    n_failed_total = 0
    for ti, t in enumerate(todo):
        vs = traj_variants[t]
        rr = res[ti * n_folds:(ti + 1) * n_folds]
        for vi, (pat, cap) in enumerate(vs):
            kk = G.key(t[0], t[1], t[2], pat)
            st_k, ord_i, alpha, net, lr, pat_i, cap_i = point_meta[kk]
            acc = np.array([r[0][vi][0] for r in rr], dtype=float)
            ep = [int(r[0][vi][1]) for r in rr]
            at_c = sum(int(r[0][vi][2]) for r in rr)
            n_at_cap_total += int(at_c)
            max_ep_total = max(max_ep_total, max(ep))
            n_failed_total += int(np.isnan(acc).sum())
            row = {
                'key': kk, 'stage': st_k, 'order': ord_i,
                'alpha': alpha, 'net': G.net_str(net), 'lr': lr, 'pat': pat_i, 'cap': cap_i,
                'cv': float(np.average(acc)),
            }
            for f in range(n_folds):
                row[f'f{f}'] = float(acc[f])
            rows.append(row)
    stats = {
        'n_trajectories': len(todo),
        'cv_fits_at_limit': int(n_at_cap_total),
        'max_cv_epochs': int(max_ep_total),
        'n_cv_fits_failed': int(n_failed_total),
    }
    return rows, stats


def _format_mlp_result(fs, max_stage, stages_run, rows, bp, pool, sc, ref_ep, ref_lim, stats, sec_cv, sec_refit):
    lists = STAGE_GRIDS[str(max_stage)][fs]
    edge_flags = {}
    for ax in G.AXES:
        pos = G.pos_of(ax, bp[ax])
        edge_flags[f'{ax}_lo'] = int(pos == lists[ax][0])
        edge_flags[f'{ax}_hi'] = int(pos == lists[ax][1])
    substage_checks = {}
    for sk in stages_run:
        sbp, spool = qcp.pick_of(rows, sk)
        substage_checks[f's{sk}'] = {
            'alpha': float(sbp['alpha']),
            'net': str(sbp['net']),
            'lr': float(sbp['lr']),
            'pat': int(sbp['pat']),
            'cap': int(sbp['cap']),
            'pick_stage': int(sbp['stage']),
            'cv_acc': float(sbp['cv']),
            'n_pool': int(len(spool)),
        }
    return {
        'hyperparams': {
            'alpha': float(bp['alpha']),
            'net': str(bp['net']),
            'lr': float(bp['lr']),
            'pat': int(bp['pat']),
            'cap': int(bp['cap']),
        },
        'scores': {
            'cv_acc': float(bp['cv']),
            'acc': float(sc['acc']),
            'bacc': float(sc['bacc']),
            'f1': float(sc['f1']),
            'auc': float(sc['auc']),
        },
        'diagnostics': {
            'n_pool_points': int(len(pool)),
            'n_trajectories': int(stats['n_trajectories']),
            'pick_stage': int(bp['stage']),
            'refit_epochs': int(ref_ep),
            'refit_at_limit': int(ref_lim),
            'cv_fits_at_limit': int(stats['cv_fits_at_limit']),
            'max_cv_epochs': int(stats['max_cv_epochs']),
            'n_cv_fits_failed': int(stats['n_cv_fits_failed']),
            'edge_flags': edge_flags,
            'substage_checks': substage_checks,
        },
        'sec_cv': round(sec_cv, 3),
        'sec_refit': round(sec_refit, 3),
    }


# ----------------------------------------------------------------------------- MLP GPU FP64 engine
def _sklearn_init_and_split(X_tr_fold, y_tr_fold, net, seed):
    """Reproduce exact sklearn 1.6.1 OversampleMLP + MLPClassifier initialization and early-stopping split."""
    idx_os = qcp.oversample_index(y_tr_fold, seed)
    X_os = np.asarray(X_tr_fold, dtype=np.float64)[idx_os]
    y_os_raw = np.asarray(y_tr_fold)[idx_os]

    lb = LabelBinarizer()
    y_os = lb.fit_transform(y_os_raw)
    if y_os.ndim == 1:
        y_os = y_os.reshape((-1, 1))
    n_features = X_os.shape[1]
    layer_units = [n_features] + list(net) + [1]

    rng = check_random_state(seed)
    coefs_init = []
    intercepts_init = []
    for i in range(len(layer_units) - 1):
        fan_in, fan_out = layer_units[i], layer_units[i + 1]
        bound = math.sqrt(6.0 / (fan_in + fan_out))
        W = rng.uniform(-bound, bound, (fan_in, fan_out)).astype(np.float64)
        b = rng.uniform(-bound, bound, fan_out).astype(np.float64)
        coefs_init.append(W)
        intercepts_init.append(b)

    X_in, X_val, y_in, y_val = train_test_split(
        X_os, y_os, random_state=rng, test_size=0.1, stratify=y_os
    )
    y_val_cls = lb.inverse_transform(y_val).astype(np.int64)
    return X_in, X_val, y_in.astype(np.float64), y_val_cls, coefs_init, intercepts_init, rng


def _gpu_forward_batch(X_2d, Ws, bs):
    """Forward pass for B networks sharing 2D input X_2d (N, d). Returns activations list."""
    import torch
    a = torch.einsum('nd,bdh->bnh', X_2d, Ws[0]) + bs[0].unsqueeze(1)
    acts = [X_2d]
    n_layers = len(Ws)
    for l in range(n_layers - 1):
        a = torch.relu(a)
        acts.append(a)
        a = torch.bmm(a, Ws[l + 1]) + bs[l + 1].unsqueeze(1)
    a = torch.sigmoid(a)
    acts.append(a)
    return acts


def _gpu_eval_probs(X_2d, Ws, bs):
    """Forward pass returning (B, N) output probabilities in float64."""
    import torch
    a = torch.einsum('nd,bdh->bnh', X_2d, Ws[0]) + bs[0].unsqueeze(1)
    n_layers = len(Ws)
    for l in range(n_layers - 1):
        a = torch.relu(a)
        a = torch.bmm(a, Ws[l + 1]) + bs[l + 1].unsqueeze(1)
    return torch.sigmoid(a).squeeze(-1)


def _gpu_fit_group_fold(X_tr_fold, y_tr_fold, X_eval, y_eval, net, traj_items, seed, device='cuda', return_best_weights=False):
    """Batched exact FP64 GPU training for all (alpha, lr, variants) sharing (fold, net, seed).

    traj_items: list of (alpha, lr, variants) where variants is sorted list of (pat, cap).
    All trajectories share identical initial weights, train/val split, and mini-batch shuffles
    per epoch, matching sklearn 1.6.1 MLPClassifier(solver='adam', early_stopping=True) exactly.
    """
    import torch
    t0 = time.time()
    X_in_np, X_val_np, y_in_np, y_val_np, coefs_init, intercepts_init, rng = _sklearn_init_and_split(
        X_tr_fold, y_tr_fold, net, seed
    )
    n_samples = X_in_np.shape[0]
    batch_size = min(200, n_samples)
    batch_slices = list(gen_batches(n_samples, batch_size))
    B_orig = len(traj_items)
    n_layers = len(coefs_init)

    dev = torch.device(device)
    X_in = torch.as_tensor(X_in_np, dtype=torch.float64, device=dev)
    y_in = torch.as_tensor(y_in_np, dtype=torch.float64, device=dev)
    X_val = torch.as_tensor(X_val_np, dtype=torch.float64, device=dev)
    y_val = torch.as_tensor(y_val_np, dtype=torch.int64, device=dev)
    X_ev = torch.as_tensor(np.asarray(X_eval, dtype=np.float64), dtype=torch.float64, device=dev)

    Ws = [torch.as_tensor(w, dtype=torch.float64, device=dev).unsqueeze(0).expand(B_orig, -1, -1).contiguous() for w in coefs_init]
    bs = [torch.as_tensor(b, dtype=torch.float64, device=dev).unsqueeze(0).expand(B_orig, -1).contiguous() for b in intercepts_init]
    best_Ws = [w.clone() for w in Ws]
    best_bs = [b.clone() for b in bs]
    ms_W = [torch.zeros_like(w) for w in Ws]
    vs_W = [torch.zeros_like(w) for w in Ws]
    ms_b = [torch.zeros_like(b) for b in bs]
    vs_b = [torch.zeros_like(b) for b in bs]

    alphas = torch.tensor([float(it[0]) for it in traj_items], dtype=torch.float64, device=dev)
    lrs = torch.tensor([float(it[1]) for it in traj_items], dtype=torch.float64, device=dev)
    max_pats = [max(v[0] for v in it[2]) for it in traj_items]
    max_caps = [max(v[1] for v in it[2]) for it in traj_items]
    global_max_iter = max(max_caps)

    best_val = [-math.inf] * B_orig
    no_improv = [0] * B_orig
    snaps = [{} for _ in range(B_orig)]
    best_weights_out = [None] * B_orig if return_best_weights else None

    active = list(range(B_orig))
    sample_idx = np.arange(n_samples, dtype=np.int64)
    adam_t = 0
    beta1, beta2, eps, tol = 0.9, 0.999, 1e-8, 1e-4

    def _eval_single(local_i):
        a = X_ev @ best_Ws[0][local_i] + best_bs[0][local_i]
        for l in range(n_layers - 1):
            a = torch.relu(a)
            a = a @ best_Ws[l + 1][local_i] + best_bs[l + 1][local_i]
        return torch.sigmoid(a).squeeze(-1)

    for it in range(global_max_iter):
        if not active:
            break
        sample_idx = shuffle(sample_idx, random_state=rng)
        idx_t = torch.as_tensor(sample_idx, dtype=torch.long, device=dev)
        X_shuf = X_in.index_select(0, idx_t)
        y_shuf = y_in.index_select(0, idx_t)

        alphas_3d = alphas.view(-1, 1, 1)
        lrs_3d = lrs.view(-1, 1, 1)
        lrs_2d = lrs.view(-1, 1)

        for sl in batch_slices:
            Xb = X_shuf[sl]
            yb = y_shuf[sl]
            inv_bs = 1.0 / float(Xb.shape[0])

            acts = _gpu_forward_batch(Xb, Ws, bs)
            delta = acts[-1] - yb.unsqueeze(0)

            adam_t += 1
            lr_scale = math.sqrt(1.0 - beta2 ** adam_t) / (1.0 - beta1 ** adam_t)
            step_3d = lrs_3d * lr_scale
            step_2d = lrs_2d * lr_scale

            for l in range(n_layers - 1, -1, -1):
                if l == 0:
                    gW = torch.einsum('nd,bnh->bdh', Xb, delta)
                else:
                    gW = torch.bmm(acts[l].transpose(1, 2), delta)
                gW = (gW + alphas_3d * Ws[l]) * inv_bs
                gb = delta.mean(dim=1)

                if l > 0:
                    delta_prev = torch.bmm(delta, Ws[l].transpose(1, 2))
                    delta_prev.masked_fill_(acts[l] == 0.0, 0.0)
                    delta = delta_prev

                ms_W[l].mul_(beta1).add_(gW, alpha=1.0 - beta1)
                vs_W[l].mul_(beta2).addcmul_(gW, gW, value=1.0 - beta2)
                Ws[l].add_((-step_3d * ms_W[l]) / (torch.sqrt(vs_W[l]) + eps))

                ms_b[l].mul_(beta1).add_(gb, alpha=1.0 - beta1)
                vs_b[l].mul_(beta2).addcmul_(gb, gb, value=1.0 - beta2)
                bs[l].add_((-step_2d * ms_b[l]) / (torch.sqrt(vs_b[l]) + eps))

        n_iter = it + 1
        val_probs = _gpu_eval_probs(X_val, Ws, bs)
        val_preds = (val_probs > 0.5).to(torch.int64)
        val_accs = (val_preds == y_val.unsqueeze(0)).to(torch.float64).mean(dim=1).cpu().tolist()

        improved_locals = []
        still_local = []
        for loc_i, orig_i in enumerate(active):
            vs_cur = val_accs[loc_i]
            if vs_cur < best_val[orig_i] + tol:
                no_improv[orig_i] += 1
            else:
                no_improv[orig_i] = 0
            if vs_cur > best_val[orig_i]:
                best_val[orig_i] = vs_cur
                improved_locals.append(loc_i)

        if improved_locals:
            imp_idx = torch.tensor(improved_locals, dtype=torch.long, device=dev)
            for l in range(n_layers):
                best_Ws[l].index_copy_(0, imp_idx, Ws[l].index_select(0, imp_idx))
                best_bs[l].index_copy_(0, imp_idx, bs[l].index_select(0, imp_idx))

        for loc_i, orig_i in enumerate(active):
            variants = traj_items[orig_i][2]
            ni = no_improv[orig_i]
            for v in variants:
                if v not in snaps[orig_i] and (ni > v[0] or n_iter >= v[1]):
                    is_fin = all(
                        bool(torch.isfinite(best_Ws[l][loc_i]).all().item())
                        and bool(torch.isfinite(best_bs[l][loc_i]).all().item())
                        for l in range(n_layers)
                    )
                    at_cap = int(ni <= v[0])
                    if not is_fin:
                        snaps[orig_i][v] = (
                            (float('nan'), 0, 0) if y_eval is not None else (np.full(len(X_eval), np.nan), 0, 0)
                        )
                    else:
                        probs_ev = _eval_single(loc_i).cpu().numpy()
                        if y_eval is not None:
                            ev_acc = float(accuracy_score(y_eval, (probs_ev > 0.5).astype(int)))
                            snaps[orig_i][v] = (ev_acc, int(n_iter), at_cap)
                        else:
                            snaps[orig_i][v] = (probs_ev, int(n_iter), at_cap)
                    if return_best_weights and v == variants[-1]:
                        best_weights_out[orig_i] = (
                            [best_Ws[l][loc_i].cpu().numpy().copy() for l in range(n_layers)],
                            [best_bs[l][loc_i].cpu().numpy().copy() for l in range(n_layers)],
                        )
            if not (ni > max_pats[orig_i] or n_iter >= max_caps[orig_i]):
                still_local.append(loc_i)

        if len(still_local) < len(active):
            if not still_local:
                active = []
                break
            keep_t = torch.tensor(still_local, dtype=torch.long, device=dev)
            active = [active[loc_i] for loc_i in still_local]
            Ws = [w.index_select(0, keep_t).contiguous() for w in Ws]
            bs = [b.index_select(0, keep_t).contiguous() for b in bs]
            best_Ws = [w.index_select(0, keep_t).contiguous() for w in best_Ws]
            best_bs = [b.index_select(0, keep_t).contiguous() for b in best_bs]
            ms_W = [w.index_select(0, keep_t).contiguous() for w in ms_W]
            vs_W = [w.index_select(0, keep_t).contiguous() for w in vs_W]
            ms_b = [b.index_select(0, keep_t).contiguous() for b in ms_b]
            vs_b = [b.index_select(0, keep_t).contiguous() for b in vs_b]
            alphas = alphas.index_select(0, keep_t)
            lrs = lrs.index_select(0, keep_t)

    elapsed = time.time() - t0
    out_list = []
    for orig_i, it_spec in enumerate(traj_items):
        vs = it_spec[2]
        out_list.append(([snaps[orig_i][v] for v in vs], elapsed / max(1, B_orig)))
    if return_best_weights:
        return out_list, best_weights_out
    return out_list


def run_mlp_gpu(stage_name, unit, device='cuda'):
    import torch
    assert torch.cuda.is_available(), 'CUDA requested but no GPU available'
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass

    meta = STAGE_META[stage_name]
    fs, max_stage = meta['fs'], meta['max_stage']
    X_tr, X_te = (unit['F_tr'], unit['F_te']) if fs == 'pca' else (unit['G_tr'], unit['G_te'])
    y_tr, y_te, folds, seed = unit['y_tr'], unit['y_te'], unit['folds'], unit['unit_index']

    t_cv0 = time.time()
    traj_variants, point_meta, stages_run = build_mlp_plan(fs, max_stage)
    todo = sorted(traj_variants.keys(), key=lambda t: (-qcp.n_weights(t[1], X_tr.shape[1]), t))
    traj_index = {t: i for i, t in enumerate(todo)}

    by_net = {}
    for t in todo:
        by_net.setdefault(t[1], []).append(t)

    n_folds = len(folds)
    res = [None] * (len(todo) * n_folds)
    for net, net_trajs in sorted(by_net.items(), key=lambda kv: -qcp.n_weights(kv[0], X_tr.shape[1])):
        traj_items = [(t[0], t[2], traj_variants[t]) for t in net_trajs]
        for f, (tr, va) in enumerate(folds):
            grp_out = _gpu_fit_group_fold(
                X_tr[tr], y_tr[tr], X_tr[va], y_tr[va],
                net, traj_items, seed, device=device, return_best_weights=False
            )
            for t, r_item in zip(net_trajs, grp_out):
                ti = traj_index[t]
                res[ti * n_folds + f] = r_item
    sec_cv = time.time() - t_cv0

    rows, stats = _collect_mlp_rows(todo, traj_variants, point_meta, n_folds, res)

    t_ref0 = time.time()
    bp, pool = qcp.pick_of(rows, max_stage)
    ref_net = G.net_tuple(bp['net'])
    ref_items = [(float(bp['alpha']), float(bp['lr']), [(int(bp['pat']), int(bp['cap']))])]
    ref_out = _gpu_fit_group_fold(
        X_tr, y_tr, X_te, None, ref_net, ref_items, seed, device=device, return_best_weights=False
    )
    probs_te, ref_ep, _ = ref_out[0][0][0]
    ref_lim = int(ref_ep >= int(bp['cap']))
    preds_te = (probs_te > 0.5).astype(int)
    sc = wg2.test_scores(y_te, preds_te, probs_te)
    sec_refit = time.time() - t_ref0
    return _format_mlp_result(fs, max_stage, stages_run, rows, bp, pool, sc, ref_ep, ref_lim, stats, sec_cv, sec_refit)


def selftest(device=None):
    """Verify exact numerical agreement between sklearn SnapMLP (CPU) and FP64 PyTorch engine on synthetic data."""
    import torch
    cmp.selftest()
    qcp.selftest()

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    rng = np.random.RandomState(42)
    X = rng.randn(700, 8)
    y = ((np.sin(2.0 * X[:, 0]) + X[:, 1] * X[:, 2] - 0.5 * X[:, 3] + 0.3 * rng.randn(700)) > 0.2).astype(int)
    tr, va = np.arange(0, 560), np.arange(560, 700)

    variants = [(5, 20000), (10, 2000), (50, 2000), (100, 20000)]
    max_w_diff = 0.0
    max_acc_diff = 0.0
    n_checked = 0
    for net in [(64,), (128, 64), (256, 128, 64)]:
        traj_items = [
            (0.0, 1e-3, variants),
            (1e-4, 3e-3, variants),
            (1e-2, 1e-2, variants),
            (1.0, 3e-4, variants),
        ]
        torch_out, torch_w = _gpu_fit_group_fold(
            X[tr], y[tr], X[va], y[va], net, traj_items, seed=3, device=device, return_best_weights=True
        )
        for ti, (alpha, lr, vs) in enumerate(traj_items):
            cpu_out, _ = qcp.traj_fold(X, y, tr, va, alpha, net, lr, vs, 3)
            ref = cmp.OversampleMLP(
                hidden_layer_sizes=net, alpha=alpha, learning_rate_init=lr,
                n_iter_no_change=vs[-1][0], max_iter=vs[-1][1], random_state=3
            ).fit(X[tr], y[tr])
            tw_c, tw_b = torch_w[ti]
            w_diff = max(
                max(float(np.max(np.abs(a - b))) for a, b in zip(tw_c, ref.mlp_.coefs_)),
                max(float(np.max(np.abs(a - b))) for a, b in zip(tw_b, ref.mlp_.intercepts_)),
            )
            max_w_diff = max(max_w_diff, w_diff)
            for vi, (pat, cap) in enumerate(vs):
                t_acc, t_ep, t_cap = torch_out[ti][0][vi]
                c_acc, c_ep, c_cap = cpu_out[vi]
                d_acc = abs(t_acc - c_acc)
                max_acc_diff = max(max_acc_diff, d_acc)
                assert t_ep == c_ep and t_cap == c_cap and d_acc <= 1e-12, (
                    f'mismatch on {device}: net={net} alpha={alpha} lr={lr} pat={pat} '
                    f'torch=({t_acc},{t_ep},{t_cap}) cpu=({c_acc},{c_ep},{c_cap}) w_diff={w_diff:.2e}'
                )
                n_checked += 1
    print(f'ext_common selftest PASSED on device={device}: {n_checked} (net,alpha,lr,pat) checks, '
          f'max_acc_diff={max_acc_diff:.2e}, max_weight_diff={max_w_diff:.2e}', flush=True)


if __name__ == '__main__':
    selftest()
