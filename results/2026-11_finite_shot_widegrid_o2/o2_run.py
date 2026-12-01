#!/usr/bin/env python3
"""
o2_run.py -- results/2026-11_finite_shot_widegrid_o2 (post hoc O2)

Refits the classical tuned RBF SVM comparator (`rbf_cv`) on the widened grid of
results/2026-11_favourable_regime_widegrid2 (C up to 1e8, 12 bandwidths, CAP_RBF=50M)
using unclipped train-only (`fix_leakage=True`) features across:
  - 12 core cells (q in {4, 8, 12, 16, 64}, 5 distinct q per encoder)
  - 10 large-q cells (q in {96, 128, 256, 512, 'full'}, 5 distinct q per encoder)
  - Both designs: s20 (10 seeds 0..9) and g18 (18 patient-disjoint subsets 0..17)
Total: 560 distinct RBF SVM fits across 60 consolidated shards (0..59), covering 616 cell units.

Aggregates only: zero per-row IDs, embeddings, labels, kernels, or predictions are written.
"""
import argparse
import importlib.util
import multiprocessing as mp
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings('ignore', category=ConvergenceWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REPO = os.path.dirname(os.path.dirname(HERE))
DEFAULT_POOL_DIR = '/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/s5_scale'
DEFAULT_CKPT_DIR = '/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/o2_ckpt'

ENCODERS = ['rad-dino', 'medsiglip-v2']
QS_ALL = ['4', '8', '12', '16', '64', '96', '128', '256', '512', 'full']
QS_CORE = {'4', '8', '12', '16', '64'}

SHUFFLE_SEED = 20261125
N_POOL = 42837
N_SUB = 2370
K_SUBSETS = 18
N_SEEDS_S20 = 10

CAP_RBF = int(os.environ.get('O2_CAP_RBF', '50000000'))
C_GRID_0 = [0.01, 0.1, 1.0, 10.0, 100.0]
C_GRID_4 = [10.0 ** e for e in range(-6, 7)]
C_GRID_5 = [10.0 ** e for e in range(-6, 9)]

_DATA_MOD = None
_PROCESS_MOD = None
_POOL_CACHE = {}
_SUBSETS_CACHE = None

# Shared read-only state for fork workers (zero IPC pickling overhead)
_WORK_CTX = {}


def init_repo(repo_root):
    global _DATA_MOD, _PROCESS_MOD
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from qml_exact import data  # noqa: E402
    data.MODELS['medsiglip-v2'] = (f'{data.BASE}/medsiglip-448-embeddings-v2/20-seeds', 'data_type9')
    proc_path = os.path.join(repo_root, 'qve', 'process.py')
    spec = importlib.util.spec_from_file_location('qve_process_o2', proc_path)
    proc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(proc)
    _DATA_MOD = data
    _PROCESS_MOD = proc


def get_subsets():
    global _SUBSETS_CACHE
    if _SUBSETS_CACHE is None:
        rng = np.random.RandomState(SHUFFLE_SEED)
        perm = rng.permutation(N_POOL)
        _SUBSETS_CACHE = [np.sort(perm[k * N_SUB:(k + 1) * N_SUB]) for k in range(K_SUBSETS)]
    return _SUBSETS_CACHE


def load_pool(model, pool_dir):
    dp_model = 'medsiglip-v2' if model == 'medsiglip-v2' else 'rad-dino'
    if dp_model not in _POOL_CACHE:
        fname = 'pool_medsiglip.npz' if dp_model == 'medsiglip-v2' else 'pool_rad-dino.npz'
        p = np.load(os.path.join(pool_dir, fname))
        X = p['X'].astype(np.float64)
        y = p['y'].astype(np.int64)
        assert len(X) == N_POOL and len(y) == N_POOL, (dp_model, X.shape, y.shape)
        _POOL_CACHE[dp_model] = (X, y)
    return _POOL_CACHE[dp_model]


def load_split_and_features(design, model, q_str, unit_idx, pool_dir):
    if design == 's20':
        X, y, _, _ = _DATA_MOD.load_xy_model(model, unit_idx)
        X_tr, y_tr, _, _, X_te, y_te = _DATA_MOD.split_like_qsvm(X, y, unit_idx)
        del X
    elif design == 'g18':
        X, y = load_pool(model, pool_dir)
        idx = get_subsets()[unit_idx]
        X_tr, y_tr, _, _, X_te, y_te = _DATA_MOD.split_like_qsvm(X[idx], y[idx], unit_idx)
    else:
        raise ValueError(f'unknown design: {design}')

    y_tr = np.asarray(y_tr, dtype=np.int64)
    y_te = np.asarray(y_te, dtype=np.int64)

    if q_str == 'full':
        std = StandardScaler().fit(X_tr)
        S_tr, S_te = std.transform(X_tr), std.transform(X_te)
        mm = MinMaxScaler(feature_range=(-1, 1)).fit(S_tr)
        F_tr = np.asarray(mm.transform(S_tr), dtype=np.float64)
        F_te = np.asarray(mm.transform(S_te), dtype=np.float64)
    else:
        F_tr, F_te = _PROCESS_MOD.data_prepare_cv(
            int(q_str), X_tr, X_te, fix_leakage=True, pi_angles=False
        )
        F_tr = np.asarray(F_tr, dtype=np.float64)
        F_te = np.asarray(F_te, dtype=np.float64)

    outside = np.abs(F_te) > 1.0
    diag = {
        'n_train': int(F_tr.shape[0]),
        'n_test': int(F_te.shape[0]),
        'n_features': int(F_tr.shape[1]),
        'train_pos': int(y_tr.sum()),
        'test_pos': int(y_te.sum()),
        'test_rows_outside_range': int(outside.any(axis=1).sum()),
        'test_values_outside_range': int(outside.sum()),
        'max_abs_test_feature': float(np.abs(F_te).max()),
    }
    return F_tr, y_tr, F_te, y_te, diag


def gamma_list(k, s):
    out = [('scale', 'scale', s), ('0.01', 0.01, 0.01), ('0.1', 0.1, 0.1), ('1', 1.0, 1.0)]
    for j in range(1, min(k, 4) + 1):
        out.append((f's*4^-{j}', s * (4.0 ** -j), s * (4.0 ** -j)))
        out.append((f's*4^{j}', s * (4.0 ** j), s * (4.0 ** j)))
    return out


def _cv_worker(task):
    ci, fi = task
    warnings.filterwarnings('ignore', category=ConvergenceWarning)
    C, gv = _WORK_CTX['cands'][ci][:2]
    tr, va = _WORK_CTX['folds'][fi]
    X = _WORK_CTX['F_tr']
    y = _WORK_CTX['y_tr']
    seed = _WORK_CTX['seed']
    clf = SVC(kernel='rbf', class_weight='balanced', random_state=seed, C=C, gamma=gv, max_iter=CAP_RBF)
    clf.fit(X[tr], y[tr])
    pred = clf.predict(X[va])
    f1 = float(f1_score(y[va], pred, pos_label=1, zero_division=0))
    capped = int(np.max(clf.n_iter_) >= CAP_RBF)
    return ci, fi, f1, capped


def _final_worker(ci):
    warnings.filterwarnings('ignore', category=ConvergenceWarning)
    C, gv = _WORK_CTX['cands'][ci][:2]
    X_tr = _WORK_CTX['F_tr']
    y_tr = _WORK_CTX['y_tr']
    X_te = _WORK_CTX['F_te']
    y_te = _WORK_CTX['y_te']
    seed = _WORK_CTX['seed']
    clf = SVC(kernel='rbf', class_weight='balanced', random_state=seed, C=C, gamma=gv, max_iter=CAP_RBF)
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    dec = clf.decision_function(X_te)
    f1 = float(f1_score(y_te, pred, pos_label=1, zero_division=0))
    tr_pred = clf.predict(X_tr)
    met = {
        'test_f1': f1,
        'test_auc': float(roc_auc_score(y_te, dec)),
        'test_precision': float(precision_score(y_te, pred, pos_label=1, zero_division=0)),
        'test_recall': float(recall_score(y_te, pred, pos_label=1, zero_division=0)),
        'n_pred_pos': int(pred.sum()),
        'collapse': int(pred.sum() == 0 or f1 == 0.0),
        'n_sv': int(clf.n_support_.sum()),
        'train_f1': float(f1_score(y_tr, tr_pred, pos_label=1, zero_division=0)),
        'pick_capped': int(np.max(clf.n_iter_) >= CAP_RBF),
    }
    return ci, met


def run_unit(design, model, q_str, unit_idx, n_jobs, pool_dir):
    t0 = time.time()
    F_tr, y_tr, F_te, y_te, diag = load_split_and_features(design, model, q_str, unit_idx, pool_dir)
    s_pca = float(1.0 / (F_tr.shape[1] * F_tr.var()))

    gam4 = gamma_list(4, s_pca)
    cands = [(C, gv, gname, gnum) for C in C_GRID_5 for gname, gv, gnum in gam4]
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=unit_idx).split(np.zeros(len(y_tr)), y_tr))

    _WORK_CTX.clear()
    _WORK_CTX.update(F_tr=F_tr, y_tr=y_tr, F_te=F_te, y_te=y_te, cands=cands, folds=folds, seed=unit_idx)

    # Dispatch largest C first with chunksize=1 to eliminate straggler tails
    tasks = [(ci, fi) for ci in range(len(cands) - 1, -1, -1) for fi in range(5)]
    arr = np.empty((len(cands), 5), dtype=np.float64)
    cap_arr = np.empty((len(cands), 5), dtype=int)

    if n_jobs > 1:
        ctx = mp.get_context('fork')
        with ctx.Pool(processes=n_jobs) as pool:
            for ci, fi, f1_val, capped in pool.imap_unordered(_cv_worker, tasks, chunksize=1):
                arr[ci, fi] = f1_val
                cap_arr[ci, fi] = capped
    else:
        for task in tasks:
            ci, fi, f1_val, capped = _cv_worker(task)
            arr[ci, fi] = f1_val
            cap_arr[ci, fi] = capped

    cv = np.average(arr, axis=1)
    ncap = cap_arr.sum(axis=1)

    stage_specs = [
        (0, C_GRID_0, gamma_list(0, s_pca), False),
        (4, C_GRID_4, gam4, True),
        (5, C_GRID_5, gam4, True),
    ]
    picks = {}
    for k, Cg, g_list, _ in stage_specs:
        g_names = [g[0] for g in g_list]
        idx = [i for C in Cg for n in g_names for i, c in enumerate(cands) if c[0] == C and c[2] == n]
        picks[k] = idx[int(np.argmax(cv[idx]))]

    uniq = sorted(set(picks.values()), reverse=True)
    fin = {}
    if n_jobs > 1 and len(uniq) > 1:
        ctx = mp.get_context('fork')
        with ctx.Pool(processes=min(n_jobs, len(uniq))) as pool:
            for ci, met in pool.imap_unordered(_final_worker, uniq, chunksize=1):
                fin[ci] = met
    else:
        for ci in uniq:
            _, met = _final_worker(ci)
            fin[ci] = met
    _WORK_CTX.clear()

    cohort = f"{design}_{'core' if q_str in QS_CORE else 'large_q'}"
    row = {
        'design': design,
        'cohort': cohort,
        'model': model,
        'q': q_str,
        'unit_idx': int(unit_idx),
        **diag,
        'rbf_gamma_scale': s_pca,
        'cap_rbf': CAP_RBF,
        'n_cv_fits': int(5 * len(cands)),
        'n_cv_fits_capped': int(ncap.sum()),
        'cv_by_C': ';'.join(
            f'{C:g}={max(cv[i] for i, c in enumerate(cands) if c[0] == C):.6f}' for C in C_GRID_5
        ),
        'cv_capped_by_C': ';'.join(
            str(int(sum(ncap[i] for i, c in enumerate(cands) if c[0] == C))) for C in C_GRID_5
        ),
        'cv_gamma_by_C': ';'.join(
            f"{C:g}={max(((cv[i], -i, c[2]) for i, c in enumerate(cands) if c[0] == C))[2]}" for C in C_GRID_5
        ),
        'host': os.uname().nodename,
        'sec_total': round(time.time() - t0, 2),
    }

    for k, Cg, g_list, scale_in_edge in stage_specs:
        i = picks[k]
        C_pick, _, gname, gnum = cands[i]
        c_lo = int(C_pick == Cg[0])
        c_hi = int(C_pick == Cg[-1])
        if scale_in_edge:
            nums = [g[2] for g in g_list]
            g_lo = int(gnum <= min(nums))
            g_hi = int(gnum >= max(nums))
        else:
            nums = [g[2] for g in g_list if g[0] != 'scale']
            g_lo = int(gname != 'scale' and gnum <= min(nums))
            g_hi = int(gname != 'scale' and gnum >= max(nums))
        any_e = int(bool(c_lo or c_hi or g_lo or g_hi))
        met = fin[i]
        prefix = f'k{k}'
        row.update({
            f'{prefix}_C': float(C_pick),
            f'{prefix}_gamma': str(gname),
            f'{prefix}_gamma_value': float(gnum),
            f'{prefix}_hyperparams': f'C={C_pick:g};gamma={gname}',
            f'{prefix}_cv_f1': float(cv[i]),
            f'{prefix}_C_lo': c_lo,
            f'{prefix}_C_hi': c_hi,
            f'{prefix}_gamma_lo': g_lo,
            f'{prefix}_gamma_hi': g_hi,
            f'{prefix}_gamma_scale': int(gname == 'scale'),
            f'{prefix}_any_edge': any_e,
            **{f'{prefix}_{mk}': mv for mk, mv in met.items()},
        })

    print(
        f"{design} {model} q={q_str} u={unit_idx}: "
        f"k0 F1={row['k0_test_f1']:.4f} ({row['k0_hyperparams']}) -> "
        f"k5 F1={row['k5_test_f1']:.4f} ({row['k5_hyperparams']}) "
        f"edge={row['k5_any_edge']} cap={row['n_cv_fits_capped']}/{row['n_cv_fits']} "
        f"[{row['sec_total']:.1f}s]",
        flush=True,
    )
    return row


def shard_spec(shard_id):
    if not 0 <= shard_id < 60:
        raise ValueError(f'shard_id out of range 0..59: {shard_id}')
    if shard_id < 20:
        e, qi = divmod(shard_id, len(QS_ALL))
        return 's20', ENCODERS[e], QS_ALL[qi], list(range(N_SEEDS_S20))
    j = shard_id - 20
    eq, half = divmod(j, 2)
    e, qi = divmod(eq, len(QS_ALL))
    units = list(range(0, 9)) if half == 0 else list(range(9, 18))
    return 'g18', ENCODERS[e], QS_ALL[qi], units


def write_atomic(df, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = f'{dest}.tmp{os.getpid()}'
    df.to_csv(tmp, index=False, float_format='%.10g')
    os.replace(tmp, dest)


def main():
    ap = argparse.ArgumentParser(description='O2 widened-grid RBF SVM comparator runner.')
    ap.add_argument('--shard', type=int, help='Shard index 0..59.')
    ap.add_argument('--smoke', action='store_true', help='Run 2 representative smoke units into smoke/.')
    ap.add_argument('--out', default=None, help='Output directory for shard CSV.')
    ap.add_argument('--ckpt-dir', default=DEFAULT_CKPT_DIR, help='Temporary resume checkpoint dir (empty to disable).')
    ap.add_argument('--repo-root', default=DEFAULT_REPO, help='Repository root containing qml_exact and qve.')
    ap.add_argument('--pool-dir', default=DEFAULT_POOL_DIR, help='Directory holding pool_{rad-dino,medsiglip}.npz.')
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    a = ap.parse_args()

    init_repo(a.repo_root)

    if a.smoke:
        out_dir = a.out or os.path.join(HERE, 'smoke')
        os.makedirs(out_dir, exist_ok=True)
        rows = [
            run_unit('s20', 'rad-dino', '4', 0, a.n_jobs, a.pool_dir),
            run_unit('g18', 'medsiglip-v2', 'full', 0, a.n_jobs, a.pool_dir),
        ]
        dest = os.path.join(out_dir, 'O2_smoke.csv')
        write_atomic(pd.DataFrame(rows), dest)
        print(f'Wrote smoke CSV: {dest}', flush=True)
        return

    if a.shard is None:
        ap.error('must specify --shard or --smoke')

    out_dir = a.out or os.path.join(HERE, 'parts')
    dest = os.path.join(out_dir, f'O2_shard_{a.shard:02d}.csv')
    if os.path.exists(dest):
        print(f'SKIP completed shard {a.shard:02d}: {dest}', flush=True)
        return

    design, model, q_str, units = shard_spec(a.shard)
    print(
        f'shard={a.shard:02d} design={design} model={model} q={q_str} units={units} '
        f'n_jobs={a.n_jobs} host={os.uname().nodename} pid={os.getpid()}',
        flush=True,
    )

    ckpt_path = os.path.join(a.ckpt_dir, f'O2_ckpt_{a.shard:02d}.csv') if a.ckpt_dir else None
    done_by_unit = {}
    if ckpt_path and os.path.exists(ckpt_path):
        prev = pd.read_csv(ckpt_path, dtype={'q': str, 'k0_gamma': str, 'k4_gamma': str, 'k5_gamma': str})
        for r in prev.to_dict(orient='records'):
            done_by_unit[int(r['unit_idx'])] = r
        print(f'Resumed {len(done_by_unit)}/{len(units)} units from {ckpt_path}', flush=True)

    for u in units:
        if u in done_by_unit:
            continue
        done_by_unit[u] = run_unit(design, model, q_str, u, a.n_jobs, a.pool_dir)
        if ckpt_path:
            ordered = [done_by_unit[x] for x in units if x in done_by_unit]
            write_atomic(pd.DataFrame(ordered), ckpt_path)

    rows = [done_by_unit[u] for u in units]
    df = pd.DataFrame(rows)
    df.insert(0, 'shard_id', int(a.shard))
    write_atomic(df, dest)
    if ckpt_path and os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    print(f'Wrote shard {a.shard:02d} ({len(df)} rows) -> {dest}', flush=True)


if __name__ == '__main__':
    main()
