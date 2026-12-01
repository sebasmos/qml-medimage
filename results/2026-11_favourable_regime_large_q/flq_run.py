#!/usr/bin/env python
"""
flq_run.py -- results/2026-11_favourable_regime_large_q: the engineered-label comparison of the two-repetition
feature map (bsp_r2) at qubit counts above 16.  Design, gates, rule and wording: RUNBOOK.md.

  python flq_run.py --step build --unit rad-dino:20:0 [--gate]
      Rows, split and reduced features by the stored path (qml_exact.data), the quantum kernel by flq_kernels.py
      (exact state vectors on a GPU up to 24 qubits, matrix product state above), the engineered label by the
      stored function, the concentration of the kernel.  Features, labels and the kernel are per-row data: they
      are kept outside git so that every arm of a unit uses the same numbers.  --gate (stored units, q = 16):
      the unit is built on the features kept by the stored run and the new kernel is compared with the stored
      kernel code on the same node.
  python flq_run.py --step conc --unit rad-dino:8:0
      Concentration of the kernel only (the qubit counts of the stored run, for the series).
  python flq_run.py --step fit --unit rad-dino:20:0 --arm svm
      One group of models of the unit ("arm"): svm (quantum, RBF and linear SVM with the stored caps and with no
      cap), qx (quantum SVM on the extension ladder of C), wg2x (logistic regressions, RBF SVM on the full
      embedding), orig (random forest, gradient boosting, perceptron of the original run), cmp_pca and cmp_full
      (RBF kernel ridge, retuned perceptron and gradient boosting), mlp_pca and mlp_full (the perceptron on the
      stored stage grids).
  python flq_run.py --step work --units FILE
      Worker loop: takes the next (unit, arm) that nobody else has taken, runs it as a child process, repeats.

Every estimator, grid and selection is the one of the stored folders, called from their scripts, which are
imported read-only (no bytecode is written): wg2_run.py, cmp_run.py, qcp_run.py and qcp_grid.py, svc_run.py,
fv_run.py.  Outputs: one JSON of aggregates per unit and arm under <root>/parts (no rows, labels, kernels,
scores or identifiers).
"""
import os
import sys

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
REPO = os.path.dirname(RES)
FV = os.path.join(RES, '2026-11_favourable_regime')
WG2 = os.path.join(RES, '2026-11_favourable_regime_widegrid2')
CMP = os.path.join(RES, '2026-11_favourable_regime_comparators')
MLP = os.path.join(RES, '2026-11_favourable_regime_comparators_mlp')
SVCD = os.path.join(RES, '2026-11_favourable_regime_svm_converged')
# working folders live inside the clone, under work/ (not tracked by git), since the move of 20 Nov 2026 (RUNBOOK amendment 4);
# the old paths /orcd/pool/005/sebasmos/<name> are links to them
SCR = os.path.join(REPO, 'work', 'qtn_large_q')
SVC_WORK = os.path.join(REPO, 'work', 'qfx_controls', 'svm_converged', 'work', 'units')     # features and labels kept by the stored runs
QCP_WORK = os.path.join(REPO, 'work', 'qcp_mlp_work', 'units')
PY = '/home/sebasmos/.conda/envs/qml-medimage/bin/python'
MODEL_LIST = ['medsiglip-448', 'rad-dino']
MODEL_LABEL = {'medsiglip-448': 'medsiglip-448-v2', 'rad-dino': 'rad-dino'}
VARIANT = 'bsp_r2'
Q_STORED = [4, 6, 8, 11, 16]
Q_SV, Q_MPS = [20], [24, 28, 32]                # kernel by exact state vectors / by the matrix product state (RUNBOOK amendment 3)
Q_SECOND_PART = {28, 32}                       # built and fitted after the interim report on 20 and 24 qubits
Q_SV_SAMPLE = {24}                             # matrix product state kernel, exact state vectors on a random sample of pairs of every unit
SV_SAMPLE_ROWS = 64                            # rows of that sample: all 2,016 pairs among them
CHI = 4                                        # bond dimension of the matrix product state used for the kernel
TOL_K = 1e-10                                  # largest |difference| of unrounded kernel entries between two routines
LIMIT = 7200.0                                 # wall-clock limit of one SVM fit with no cap, seconds (stored value)
CX = [10.0 ** e for e in range(-12, 15)]       # extension ladder of the quantum C grid (stored grid: 1e-6 .. 1e8)
MLP_TOP = {'pca': 3, 'full': 1}                # widest stored stage of the perceptron per feature set
ARMS = ['svm', 'qx', 'wg2x', 'orig', 'cmp_pca', 'cmp_full', 'mlp_full', 'mlp_pca']
ONE_THREAD = {'svm', 'qx'}                     # arms run with one linear-algebra thread, as the stored fit step
THREADS_ARM = 16                               # threads of every other arm, as the stored job files (16 CPUs, 16 threads)
STARTED = 'arm started'

cmp = wg2 = qcp = G = svc = fv = data = kernels = geometry = None


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)                # not registered in sys.modules: joblib then sends its classes by value
    return mod


def load_code(which=('cmp',)):
    """The stored scripts, imported as they are.  cmp -> cmp_run.py and wg2_run.py (and qml_exact)."""
    global cmp, wg2, qcp, G, svc, fv, data, kernels, geometry
    if cmp is None:
        cmp = _load('cmp_run', os.path.join(CMP, 'cmp_run.py'))
        wg2 = cmp.load_wg2()
        data, kernels, geometry = wg2.data, wg2.kernels, wg2.geometry
        assert wg2.CAP_Q == 50_000_000 and wg2.CAP_RBF == 50_000_000 and wg2.CAP_FULL == 5_000_000 and wg2.K_MAX == 4
    if 'qcp' in which and qcp is None:
        if MLP not in sys.path:
            sys.path.insert(0, MLP)             # qcp_run.py imports qcp_grid from its own folder
        qcp = _load('qcp_run', os.path.join(MLP, 'qcp_run.py'))
        qcp.load_cmp()
        G = qcp.G
    if 'svc' in which and svc is None:
        svc = _load('svc_run', os.path.join(SVCD, 'svc_run.py'))
        svc.load_code()
        assert svc.K_STAR == 5 and svc.ARMS == ['q', 'rbf', 'lin']
    if 'fv' in which and fv is None:
        fv = _load('fv_run', os.path.join(FV, 'fv_run.py'))


def code_md5():
    h = hashlib.md5()
    for f in [os.path.join(HERE, 'flq_run.py'), os.path.join(HERE, 'flq_kernels.py'), os.path.join(FV, 'fv_run.py'),
              os.path.join(WG2, 'wg2_run.py'), os.path.join(CMP, 'cmp_run.py'), os.path.join(MLP, 'qcp_run.py'),
              os.path.join(MLP, 'qcp_grid.py'), os.path.join(MLP, 'stage_grids.json'), os.path.join(SVCD, 'svc_run.py'),
              os.path.join(REPO, 'qml_exact', 'data.py'), os.path.join(REPO, 'qml_exact', 'kernels.py'),
              os.path.join(REPO, 'qml_exact', 'geometry.py'), os.path.join(REPO, 'qml_exact', 'svm.py'),
              os.path.join(REPO, 'qve', 'process.py')]:
        with open(f, 'rb') as fh:
            h.update(fh.read())
    return h.hexdigest()


def cpu_model():
    try:
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except Exception:
        pass
    return ''


def gpu_name():
    try:
        return subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True, text=True,
                              timeout=30).stdout.strip().split('\n')[0]
    except Exception:
        return ''


def unit_name(model, q, seed):
    return f'{MODEL_LABEL[model]}_{VARIANT}_q{q}_s{seed}'


def parse_unit(s):
    model, q, seed = s.split(':')
    return model, int(q), int(seed)


def pj(*a):
    return os.path.join(*a)


def log(msg):
    try:
        print(msg, flush=True)
    except OSError:
        pass                                    # the log file is on the scratch filesystem: a refused write must not end the job


def retry_io(fn, *args, **kw):
    """A write to the scratch filesystem, repeated every minute while it is refused (full pool)."""
    told = False
    while True:
        try:
            return fn(*args, **kw)
        except OSError as e:
            if not told:
                log(f'    write refused ({e}); trying again every minute')
                told = True
            time.sleep(60)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def write_json(path, obj):
    tmp = path + f'.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(obj, f, default=_default)
    os.replace(tmp, path)


def provenance(t0):
    return {'host': os.uname().nodename, 'cpu_model': cpu_model(), 'code_md5': code_md5(), 'slurm_job': os.environ.get('SLURM_JOB_ID', ''),
            'n_cpus': int(os.environ.get('SLURM_CPUS_PER_TASK', 0) or 0), 'sec': round(time.time() - t0, 1),
            'finished': time.strftime('%Y-%m-%d %H:%M:%S')}


# ----------------------------------------------------------------------------- step build
def off_stats(K, tag):
    off = K[~np.eye(len(K), dtype=bool)]
    return {f'{tag}_mean': float(off.mean()), f'{tag}_sd': float(off.std()), f'{tag}_median': float(np.median(off)),
            f'{tag}_min': float(off.min()), f'{tag}_max': float(off.max())}


def step_build(model, q, seed, a):
    load_code()
    from sklearn.metrics.pairwise import rbf_kernel
    import flq_kernels as K
    name = unit_name(model, q, seed)
    conc_only = (a.step == 'conc')
    part = pj(a.root, 'parts', 'conc' if conc_only else 'build', name + '.json')
    if os.path.exists(part):
        log(f'skip (done): {name}')
        return
    t0 = time.time()
    log(f'{STARTED}: {name} {a.step} host={os.uname().nodename} cpu={cpu_model()} n_jobs={a.n_jobs}')
    if q in Q_SECOND_PART and not conc_only and not os.path.exists(pj(a.root, 'GO_28_32')):
        # the units at 28 and 32 qubits start after the interim report on 20 and 24 (RUNBOOK amendment 5)
        raise SystemExit(f'{name}: the units at {q} qubits are not released yet (no file GO_28_32); nothing was computed')
    X, y_ins, _, _ = data.load_xy_model(model, seed)
    X_tr, _, _, _, X_te, _ = data.split_like_qsvm(X, y_ins, seed)
    del X
    F_tr, F_te = data.prepare_features(q, X_tr, X_te)
    del X_tr, X_te
    info = {'model': MODEL_LABEL[model], 'variant': VARIANT, 'q': q, 'seed': seed, 'host_build': os.uname().nodename,
            'cpu_model_build': cpu_model(), 'gpu_build': gpu_name(), 'features': 'built on this node by qml_exact.data.prepare_features'}
    y_cache = None
    if a.gate:
        assert q in Q_STORED, 'the gate is for stored units'
        zs, zq = np.load(pj(SVC_WORK, name + '.npz'), allow_pickle=False), np.load(pj(QCP_WORK, name + '.npz'), allow_pickle=False)
        info.update({
            'gate_max_abs_features_this_node_vs_stored_svm_run': float(max(np.abs(F_tr - zs['F_tr']).max(), np.abs(F_te - zs['F_te']).max())),
            'gate_max_abs_features_stored_svm_run_vs_stored_perceptron_run': float(max(np.abs(zq['F_tr'] - zs['F_tr']).max(), np.abs(zq['F_te'] - zs['F_te']).max())),
            'gate_label_rows_differ_stored_svm_run_vs_stored_perceptron_run': int((zs['y_tr'] != zq['y_tr']).sum() + (zs['y_te'] != zq['y_te']).sum()),
            'stored_svm_run_host_build': json.loads(str(zs['info'])).get('host_build', ''),
            'features': 'kept by the stored run with no iteration cap (svm_converged work folder)'})
        F_tr, F_te = np.asarray(zs['F_tr'], dtype=np.float64), np.asarray(zs['F_te'], dtype=np.float64)
        y_cache = np.concatenate([zs['y_tr'], zs['y_te']]).astype(int)
    N, n_te = len(F_tr), len(F_te)
    F_u = np.vstack([F_tr, F_te])
    xp, backend = K.get_xp(not a.cpu)
    method = a.method or ('sv' if q <= max(Q_SV) else 'mps')
    info.update({'n_train': int(N), 'n_test': int(n_te), 'kernel_method': {'sv': 'exact state vectors', 'mps': f'matrix product state, bond dimension {CHI}'}[method],
                 'backend': backend, 'tol_kernel': TOL_K})
    # ---- the kernel, unrounded, by the routine of the design and by the other two as checks
    K_mps, i_mps = K.mps_svd_gram(F_u, CHI, xp=xp)
    K_mpo, i_mpo = K.mpo_gram(F_u, xp=xp)
    info.update(i_mps)
    info.update(i_mpo)
    info['check_max_abs_mps_vs_circuit_tensor_network'] = float(np.abs(K_mps - K_mpo).max())
    checks = [info['check_max_abs_mps_vs_circuit_tensor_network']]
    if method == 'sv':
        if backend == 'cupy':
            K_raw, i_sv = K.sv_gram(F_u, log=log)
            i_sv['sv_device'] = 'GPU ' + info['gpu_build']
        else:
            K_raw, i_sv = K.sv_gram_cpu(F_u, threads=a.n_jobs, mem_bytes=a.sv_mem_gb * 1e9, log=log)
            i_sv['sv_device'] = 'CPU'
        info.update(i_sv)
        info['check_max_abs_state_vector_vs_mps'] = float(np.abs(K_raw - K_mps).max())
        info['check_max_abs_state_vector_vs_circuit_tensor_network'] = float(np.abs(K_raw - K_mpo).max())
        checks += [info['check_max_abs_state_vector_vs_mps'], info['check_max_abs_state_vector_vs_circuit_tensor_network']]
        info['check_n_rounded_entries_differ_state_vector_vs_mps'] = int((K.as_stored(K_raw) != K.as_stored(K_mps)).sum())
    else:
        K_raw = K_mps
        if q in Q_SV_SAMPLE and not conc_only:
            # exact state vectors on all pairs among rows drawn at random from this unit (another draw for every unit)
            rng = np.random.RandomState(20261120 + 1000 * q + 10 * seed + MODEL_LIST.index(model))
            rows_s = np.sort(rng.choice(len(F_u), size=SV_SAMPLE_ROWS, replace=False))
            if backend == 'cupy':
                K_s, i_s = K.sv_gram(F_u[rows_s])
                dev = 'GPU ' + info['gpu_build']
            else:
                K_s, i_s = K.sv_gram_cpu(F_u[rows_s], threads=a.n_jobs, mem_bytes=a.sv_mem_gb * 1e9)
                dev = 'CPU'
            K_m = K_mps[np.ix_(rows_s, rows_s)]
            info.update({'sv_sample_rows': SV_SAMPLE_ROWS, 'sv_sample_pairs': SV_SAMPLE_ROWS * (SV_SAMPLE_ROWS - 1) // 2, 'sv_sample_device': dev,
                         'sv_sample_sec': i_s['sv_sec'], 'check_max_abs_state_vector_sample_vs_mps': float(np.abs(K_s - K_m).max()),
                         'check_n_rounded_entries_differ_state_vector_sample_vs_mps': int((np.round(K_s, 8) != np.round(K_m, 8)).sum())})
            checks.append(info['check_max_abs_state_vector_sample_vs_mps'])
            info['kernel_method'] = (f'matrix product state, bond dimension {CHI} (exact state vectors on '
                                     f"{info['sv_sample_pairs']} random pairs of the unit)")
            del K_s, K_m
    info['check_n_rounded_entries_differ_mps_vs_circuit_tensor_network'] = int((K.as_stored(K_mps) != K.as_stored(K_mpo)).sum())
    del K_mpo
    K_st = None
    if a.gate:
        # the stored kernel code on the same node and the same features: the lines of kernels.featuremap_kernels
        t = time.time()
        variant = kernels.variant_by_name(VARIANT)
        assert variant[1] == 'bsp' and variant[2] == dict(beta=1.0, reps=2)
        psi = kernels.statevectors(kernels.Sim(q), F_u, 'bsp', 2)
        K_st_raw = kernels.gram_abs2(psi, psi)
        K_st = kernels.fidelity_kernel(psi, psi, unit_diag=True)
        del psi
        info.update({'gate_max_abs_new_kernel_vs_stored_code': float(np.abs(K_raw - K_st_raw).max()),
                     'gate_max_abs_mps_vs_stored_code': float(np.abs(K_mps - K_st_raw).max()),
                     'gate_n_rounded_entries_differ_new_vs_stored_code': int((K.as_stored(K_raw) != K_st).sum()),
                     'gate_max_abs_rounded_new_vs_stored_code': float(np.abs(K.as_stored(K_raw) - K_st).max()),
                     'gate_stored_code_sec': round(time.time() - t, 1)})
        checks.append(info['gate_max_abs_new_kernel_vs_stored_code'])
        del K_st_raw
    info['kernel_checks_within_tolerance'] = int(max(checks) <= TOL_K)
    info['kernel_checks_largest'] = float(max(checks))
    if not info['kernel_checks_within_tolerance']:
        write_json(part + '.FAILED', info)
        raise SystemExit(f'{name}: kernel routines differ by {max(checks):.2e}, above {TOL_K:.0e}; nothing stored')
    Kq_u = K.as_stored(K_raw)
    # ---- concentration (training Gram, as the stored geometry table) and the unrounded entries
    conc = geometry.concentration(Kq_u[:N, :N])
    info.update({k: conc[k] for k in ['offdiag_mean', 'offdiag_sd', 'offdiag_frac_lt_1e-3', 'offdiag_frac_lt_1e-2', 'eff_rank']})
    info.update(off_stats(K_raw[:N, :N], 'offdiag_unrounded'))
    off = Kq_u[:N, :N][~np.eye(N, dtype=bool)]
    info['offdiag_frac_rounded_to_zero'] = float((off == 0.0).mean())
    del off
    if conc_only:
        info.update(provenance(t0))
        write_json(part, info)
        log(f"{name} concentration: off-diagonal mean {info['offdiag_mean']:.4f} sd {info['offdiag_sd']:.4f}, effective rank {info['eff_rank']:.1f} "
            f"[{info['sec']:.0f}s, {backend}]")
        return
    del K_raw, K_mps
    # ---- engineered label, as wg2_run.run_unit
    s_pca = kernels.gamma_scale(F_tr)
    Kr_u = rbf_kernel(F_u, gamma=s_pca)
    syn = geometry.synthetic_labels(Kq_u, Kr_u, wg2.LAMBDA_MAIN)
    y01 = wg2.canonical(syn['huang'])
    y_tr, y_te = y01[:N], y01[N:]
    ok = (min(y_tr.sum(), N - y_tr.sum()) >= wg2.MIN_TRAIN_CLASS and min(y_te.sum(), n_te - y_te.sum()) >= wg2.MIN_TEST_CLASS)
    lam = wg2.LAMBDA_MAIN * N
    eq, er = geometry.eigh_trace_normalised(Kq_u[:N, :N]), geometry.eigh_trace_normalised(Kr_u[:N, :N])
    info.update({'pos_frac_train': float(y_tr.mean()), 'pos_frac_test': float(y_te.mean()), 'degenerate': int(not ok),
                 'rbf_gamma_scale': float(s_pca), 'g_rbf_to_q': geometry.geometric_difference(*er, *eq, lam),
                 'g_centred_rbf_to_q_union': float(syn['g_centred_rbf_to_q']), 'min_eig_train_gram': float(np.linalg.eigvalsh(Kq_u[:N, :N])[0])})
    if a.gate:
        y_st = wg2.canonical(geometry.synthetic_labels(K_st, Kr_u, wg2.LAMBDA_MAIN)['huang'])
        info.update({'gate_label_rows_differ_new_kernel_vs_stored_code': int((y01 != y_st).sum()),
                     'gate_label_rows_differ_new_kernel_vs_stored_svm_run': int((y01 != y_cache).sum())})
    del Kr_u
    os.makedirs(pj(a.root, 'work'), exist_ok=True)
    os.makedirs(pj(a.root, 'kernels'), exist_ok=True)
    kpath, wpath = pj(a.root, 'kernels', name + '_Kq.npy'), pj(a.root, 'work', name + '.npz')
    tmp = kpath + f'.tmp{os.getpid()}.npy'
    np.save(tmp, Kq_u)
    os.replace(tmp, kpath)
    tmp = wpath + f'.tmp{os.getpid()}.npz'
    np.savez(tmp, F_tr=F_tr, F_te=F_te, y_tr=y_tr, y_te=y_te, info=np.array(json.dumps(info, default=_default)))
    os.replace(tmp, wpath)
    info.update(provenance(t0))
    if info['degenerate']:
        open(pj(a.root, 'parts', 'build', name + '.degenerate'), 'w').close()
    write_json(part, info)
    log(f"{name} built: N={N}/{n_te} class share {info['pos_frac_train']:.3f} degenerate {info['degenerate']} kernel by {method}, checks "
        f"{info['kernel_checks_largest']:.1e}, discarded weight {info['mps_discarded_weight_max']:.1e}, off-diagonal mean {info['offdiag_mean']:.4f} "
        + (f"| gate: new kernel vs stored code {info['gate_max_abs_new_kernel_vs_stored_code']:.1e}, rounded entries that differ "
           f"{info['gate_n_rounded_entries_differ_new_vs_stored_code']}, label rows that differ {info['gate_label_rows_differ_new_kernel_vs_stored_code']} "
           f"(stored code) {info['gate_label_rows_differ_new_kernel_vs_stored_svm_run']} (stored run) " if a.gate else '')
        + f"[{info['sec']:.0f}s, {backend}]")


# ----------------------------------------------------------------------------- step svcheck (after the build)
def step_svcheck(model, q, seed, a):
    """Full exact state-vector kernel of a unit that was built with the matrix product state (RUNBOOK amendment 3),
    compared with the kernel the fits use: unrounded entries, rounded entries, and the engineered label."""
    load_code()
    from sklearn.metrics.pairwise import rbf_kernel
    import flq_kernels as K
    name = unit_name(model, q, seed)
    os.makedirs(pj(a.root, 'parts', 'svcheck'), exist_ok=True)
    part = pj(a.root, 'parts', 'svcheck', name + '.json')
    if os.path.exists(part):
        log(f'skip (done): {name} svcheck')
        return
    t0 = time.time()
    log(f'{STARTED}: {name} svcheck host={os.uname().nodename} cpu={cpu_model()} n_jobs={a.n_jobs}')
    u = Unit(model, q, seed, a.root)
    F_u = np.vstack([u.F_tr, u.F_te])
    Kq_u = u.kernel()
    xp, backend = K.get_xp(not a.cpu)
    if backend == 'cupy':
        K_sv, i_sv = K.sv_gram(F_u, log=log)
        dev = 'GPU ' + gpu_name()
    else:
        K_sv, i_sv = K.sv_gram_cpu(F_u, threads=a.n_jobs, mem_bytes=a.sv_mem_gb * 1e9, log=log)
        dev = 'CPU'
    K_mps, i_mps = K.mps_svd_gram(F_u, CHI, xp=xp)
    Ks = K.as_stored(K_sv)
    y_sv = wg2.canonical(geometry.synthetic_labels(Ks, rbf_kernel(F_u, gamma=kernels.gamma_scale(u.F_tr)), wg2.LAMBDA_MAIN)['huang'])
    out = {'model': MODEL_LABEL[model], 'variant': VARIANT, 'q': q, 'seed': seed, 'svcheck_device': dev, 'svcheck_n_pairs': int(len(F_u) * (len(F_u) - 1) // 2),
           'svcheck_max_abs_state_vector_vs_mps': float(np.abs(K_sv - K_mps).max()),
           'svcheck_n_rounded_entries_differ_from_the_kernel_of_the_fits': int((Ks != Kq_u).sum()),
           'svcheck_max_abs_rounded_vs_the_kernel_of_the_fits': float(np.abs(Ks - Kq_u).max()),
           'svcheck_label_rows_differ': int((y_sv != np.concatenate([u.y_tr, u.y_te])).sum()),
           'svcheck_within_tolerance': int(float(np.abs(K_sv - K_mps).max()) <= TOL_K)}
    out.update({k: v for k, v in i_sv.items()})
    out.update(provenance(t0))
    write_json(part, out)
    log(f"{name} svcheck: state vectors ({dev}) against the matrix product state {out['svcheck_max_abs_state_vector_vs_mps']:.1e}; rounded entries that differ "
        f"from the kernel of the fits {out['svcheck_n_rounded_entries_differ_from_the_kernel_of_the_fits']}; label rows that differ {out['svcheck_label_rows_differ']} "
        f"[{out['sec']:.0f}s]")


# ----------------------------------------------------------------------------- the unit, as the arms read it
class Unit:
    def __init__(self, model, q, seed, root):
        from sklearn.model_selection import StratifiedKFold
        self.model, self.q, self.seed, self.root = model, q, seed, root
        self.name = unit_name(model, q, seed)
        z = np.load(pj(root, 'work', self.name + '.npz'), allow_pickle=False)
        self.F_tr, self.F_te, self.y_tr, self.y_te = z['F_tr'], z['F_te'], z['y_tr'], z['y_te']
        self.info = json.loads(str(z['info']))
        self.N = len(self.y_tr)
        self.folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(self.N), self.y_tr))
        self._full = None

    def kernel(self):
        return np.load(pj(self.root, 'kernels', self.name + '_Kq.npy'))

    def full(self):
        """The full standardised embedding, as wg2_run.run_unit builds it."""
        if self._full is None:
            from sklearn.preprocessing import StandardScaler
            X, y_ins, _, _ = data.load_xy_model(self.model, self.seed)
            X_tr, _, _, _, X_te, _ = data.split_like_qsvm(X, y_ins, self.seed)
            del X
            assert len(X_tr) == self.N and len(X_te) == len(self.y_te)
            sc = StandardScaler().fit(X_tr)
            self._full = (sc.transform(X_tr).astype(np.float64), sc.transform(X_te).astype(np.float64))
        return self._full


# ----------------------------------------------------------------------------- arm svm: the three kernel SVMs
def set_svc_unit(u, with_kernel=True):
    svc.U.clear()
    svc.U.update({'seed': u.seed, 'F_tr': u.F_tr, 'F_te': u.F_te, 'y_tr': u.y_tr, 'y_te': u.y_te, 's_pca': kernels.gamma_scale(u.F_tr),
                  'folds': u.folds})
    if with_kernel:
        Kq_u = u.kernel()
        svc.U.update({'K_tr': Kq_u[:u.N, :u.N], 'K_te': Kq_u[u.N:, :u.N]})


def arm_svm(u, a):
    """As svc_run.step_fit (production): every CV fit of the three arms with the stored caps and with no cap, the
    selection with the caps, selection A (no cap wherever the fit ended within the limit) and selection B."""
    load_code(('cmp', 'svc'))
    set_svc_unit(u)
    svc.U['cands'] = {arm: svc.candidates(arm) for arm in svc.ARMS}
    os.makedirs(pj(a.root, 'parts', 'fits'), exist_ok=True)
    fits = svc.Fits(pj(a.root, 'parts', 'fits', u.name + '.csv'), LIMIT)
    row = {'limit_sec': LIMIT}
    t0 = time.time()
    cv_tasks = [(arm, 'cap', ci, f) for arm in svc.ARMS for ci in range(len(svc.U['cands'][arm])) for f in range(5)]
    fits.run(cv_tasks, a.n_jobs, None)
    t_cap = time.time() - t0
    nocap_tasks = [(arm, 'nocap', ci, f) for arm in svc.ARMS for ci in range(len(svc.U['cands'][arm])) for f in range(5)]
    nocap_tasks.sort(key=lambda t: (-svc.U['cands'][t[0]][t[2]][0], svc.ARMS.index(t[0]), t[2], t[3]))
    fits.run(nocap_tasks, a.n_jobs, LIMIT)
    t_nocap = time.time() - t0 - t_cap
    for arm in svc.ARMS:
        cands = svc.U['cands'][arm]
        idx = list(range(len(cands)))
        a_cap, hit, a_no, conv = svc.cv_table(fits, arm, len(cands))
        cv_cap = np.average(a_cap, axis=1)
        row.update({f'{arm}_n_cand': len(cands), f'{arm}_n_cv_fits': int(a_cap.size), f'{arm}_cap_n_cv_hit': int(hit.sum()),
                    f'{arm}_cap_cv_hit_by_C': svc.by_C(cands, hit)})
        i_cap = svc.first_max_index(cv_cap, idx)
        fits.run([(arm, 'cap', i_cap, -1)], a.n_jobs, None)
        r = fits.get(arm, 'cap', i_cap, -1)
        row.update({f'{arm}_cap_ci': i_cap, f'{arm}_cap_C': cands[i_cap][0], f'{arm}_cap_gamma': cands[i_cap][2], f'{arm}_cap_cv_acc': float(cv_cap[i_cap]),
                    f'{arm}_cap_pick_hit_cap': int(r['hit_cap'])})
        row.update({f'{arm}_cap_{m}': float(r[m]) for m in svc.METRICS})
        nc = [fits.get(arm, 'nocap', ci, f) for ci in idx for f in range(5)]
        ok_ = [x for x in nc if x['status'] == 'ok']
        row.update({f'{arm}_nocap_n_cv_run': len(nc), f'{arm}_nocap_n_cv_ended': len(ok_), f'{arm}_nocap_n_cv_not_ended': len(nc) - len(ok_),
                    f'{arm}_nocap_max_iter_ended': int(max([x['n_iter'] for x in ok_], default=0)),
                    f'{arm}_nocap_max_sec_ended': float(max([x['sec'] for x in ok_], default=0.0)),
                    f'{arm}_nocap_sum_sec': float(sum(x['sec'] for x in nc))})
        nohit = (hit == 0)
        d = np.abs(a_cap - a_no)[nohit]
        it_same = [int(fits.get(arm, 'cap', ci, f)['n_iter']) == int(fits.get(arm, 'nocap', ci, f)['n_iter'])
                   for ci in idx for f in range(5) if hit[ci, f] == 0 and conv[ci, f] == 1]
        row.update({f'{arm}_nohit_n': int(nohit.sum()), f'{arm}_nohit_max_absdiff_acc': float(np.nanmax(d)) if np.isfinite(d).any() else 0.0,
                    f'{arm}_nohit_n_iterations_differ': int(len(it_same) - sum(it_same)),
                    f'{arm}_nocap_cv_not_ended_by_C': svc.by_C(cands, 1.0 - conv)})
        # selection A (rule) and selection B (ended fits only), as the stored run
        a_A = np.where(conv == 1, a_no, a_cap)
        cv_A = np.average(a_A, axis=1)
        i_A = svc.first_max_index(cv_A, idx)
        ok_pts = [ci for ci in idx if conv[ci].sum() == 5]
        cv_B = np.average(np.where(conv == 1, a_no, -np.inf), axis=1)
        dropped = 0
        while True:
            assert ok_pts, f'{arm}: no grid point with five CV fits and a refit that ended without a cap'
            i_B = svc.first_max_index(cv_B, ok_pts)
            fits.run(list(dict.fromkeys([(arm, 'nocap', i_A, -1), (arm, 'nocap', i_B, -1)])), a.n_jobs, LIMIT)
            if fits.get(arm, 'nocap', i_B, -1)['status'] == 'ok':
                break
            ok_pts.remove(i_B)
            dropped += 1
        rA = fits.get(arm, 'nocap', i_A, -1)
        A_ended = int(rA['status'] == 'ok')
        if not A_ended:
            fits.run([(arm, 'cap', i_A, -1)], a.n_jobs, None)
            rA = fits.get(arm, 'cap', i_A, -1)
        rB = fits.get(arm, 'nocap', i_B, -1)
        for tag, i, r_, cv in [('A', i_A, rA, cv_A), ('B', i_B, rB, cv_B)]:
            row.update({f'{arm}_{tag}_ci': i, f'{arm}_{tag}_C': cands[i][0], f'{arm}_{tag}_gamma': cands[i][2], f'{arm}_{tag}_cv_acc': float(cv[i]),
                        f'{arm}_{tag}_same_pick_as_cap': int(i == i_cap), f'{arm}_{tag}_refit_n_iter': int(r_['n_iter'])})
            row.update({f'{arm}_{tag}_{m}': float(r_[m]) for m in svc.METRICS})
        Cs = sorted(set(c[0] for c in cands))
        row.update({f'{arm}_A_pick_cv_fits_not_ended': int(5 - conv[i_A].sum()), f'{arm}_A_refit_ended_without_cap': A_ended,
                    f'{arm}_A_C_lo': int(cands[i_A][0] == Cs[0]), f'{arm}_A_C_hi': int(cands[i_A][0] == Cs[-1]),
                    f'{arm}_B_n_points_removed': len(idx) - len(ok_pts), f'{arm}_B_n_picks_dropped_for_the_refit': dropped,
                    f'{arm}_B_same_pick_as_A': int(i_A == i_B),
                    f'{arm}_A_cv_by_C': ';'.join(f'{C:g}={max(cv_A[i] for i, c in enumerate(cands) if c[0] == C):.6f}' for C in Cs)})
        if arm == 'rbf':
            nums = [c[3] for c in cands]
            row.update({'rbf_A_gamma_value': float(cands[i_A][3]), 'rbf_A_gamma_lo': int(cands[i_A][3] <= min(nums)),
                        'rbf_A_gamma_hi': int(cands[i_A][3] >= max(nums))})
    fits.save()
    row['sec_cap_pass'], row['sec_nocap_pass'] = round(t_cap, 1), round(t_nocap, 1)
    row['n_fits_failed'] = int(sum(str(r['status']).startswith('failed') for r in fits.rows.values()))
    assert row['n_fits_failed'] == 0, 'a fit failed'
    return row


def arm_qx(u, a):
    """The quantum SVM with no cap on the extension ladder of C (1e-12 .. 1e14): five CV fits and one scored refit
    per value, each in its own process with the wall-clock limit; a fit that does not end within it is replaced by
    the fit with the stored cap, as in selection A.  The stage that is read is chosen later, from CV accuracy only."""
    load_code(('cmp', 'svc'))
    set_svc_unit(u)
    svc.U['cands'] = {'q': [(C, None, '', np.nan) for C in CX]}
    os.makedirs(pj(a.root, 'parts', 'fits_qx'), exist_ok=True)
    fits = svc.Fits(pj(a.root, 'parts', 'fits_qx', u.name + '.csv'), LIMIT)
    tasks = [('q', 'nocap', ci, f) for ci in range(len(CX)) for f in range(-1, 5)]
    tasks.sort(key=lambda t: (-CX[t[2]], t[3]))
    fits.run(tasks, a.n_jobs, LIMIT)
    redo = [('q', 'cap', ci, f) for _, _, ci, f in tasks if fits.get('q', 'nocap', ci, f)['status'] != 'ok']
    fits.run(redo, a.n_jobs, None)
    cv, acc, bacc, auc, itmax, n_not = [], [], [], [], [], 0
    for ci in range(len(CX)):
        rr = []
        for f in range(-1, 5):
            r = fits.get('q', 'nocap', ci, f)
            if r['status'] != 'ok':
                n_not += 1
                r = fits.get('q', 'cap', ci, f)
            assert r['status'] == 'ok', f'quantum SVM fit failed: C={CX[ci]} fold {f}: {r["status"]}'
            rr.append(r)
        cv.append(float(np.average(np.array([[x['acc'] for x in rr[1:]]], dtype=float), axis=1)[0]))
        acc.append(float(rr[0]['acc']))
        bacc.append(float(rr[0]['bacc']))
        auc.append(float(rr[0]['auc']))
        itmax.append(int(max(x['n_iter'] for x in rr)))
    fits.save()
    return {'qx_C': ';'.join(f'{C:g}' for C in CX), 'qx_cv_acc': ';'.join(repr(v) for v in cv), 'qx_acc': ';'.join(repr(v) for v in acc),
            'qx_bacc': ';'.join(repr(v) for v in bacc), 'qx_auc': ';'.join(repr(v) for v in auc), 'qx_max_iter': ';'.join(str(v) for v in itmax),
            'qx_n_fits_not_ended_within_limit': int(n_not), 'qx_n_fits': int(len(tasks))}


# ----------------------------------------------------------------------------- arms of the stored candidate sets
def arm_wg2x(u, a):
    """Logistic regression on both feature sets and the RBF SVM on the full embedding: wg2_run.arm_classical
    (stages 0 to 4; the combined table reads the stage 4 pick, as the stored stage 5 does)."""
    load_code()
    out = {}
    out.update(wg2.arm_classical('pca_logreg', 'logreg', u.F_tr, u.y_tr, u.F_te, u.y_te, u.seed, a.n_jobs))
    G_tr, G_te = u.full()
    s_full = float(1.0 / (G_tr.shape[1] * G_tr.var()))
    out['full_gamma_scale'] = s_full
    out.update(wg2.arm_classical('full_rbf', 'rbf', G_tr, u.y_tr, G_te, u.y_te, u.seed, a.n_jobs, s=s_full, cap=wg2.CAP_FULL))
    out.update(wg2.arm_classical('full_logreg', 'logreg', G_tr, u.y_tr, G_te, u.y_te, u.seed, a.n_jobs))
    return out


def arm_orig(u, a):
    """Random forest, gradient boosting and perceptron with the grids of the original run on both feature sets:
    fv_run.classical_arms (it also fits the logistic regression and the RBF SVM of the original grid, which the
    combined table does not read)."""
    load_code(('cmp', 'fv'))
    out = {}
    out.update(fv.classical_arms(u.F_tr, u.y_tr, u.F_te, u.y_te, u.seed, a.n_jobs, 'pca'))
    G_tr, G_te = u.full()
    out.update(fv.classical_arms(G_tr, u.y_tr, G_te, u.y_te, u.seed, a.n_jobs, 'full'))
    return out


def arm_cmp_pca(u, a):
    load_code()
    from sklearn.metrics.pairwise import rbf_kernel
    F_u = np.vstack([u.F_tr, u.F_te])
    s_pca = kernels.gamma_scale(u.F_tr)
    out = {}
    grams = [(name, num, (lambda g=num: rbf_kernel(F_u, gamma=g))) for name, _, num in wg2.gamma_list(wg2.K_MAX, s_pca)]
    out.update(cmp.arm_krr('krr_rbf', grams, u.y_tr, u.y_te, u.seed))
    out.update(cmp.arm_grid('pca_mlp_rt', 'mlp', u.F_tr, u.y_tr, u.F_te, u.y_te, u.seed, a.n_jobs))
    out.update(cmp.arm_grid('pca_hgb_rt', 'hgb', u.F_tr, u.y_tr, u.F_te, u.y_te, u.seed, a.n_jobs))
    return out


def arm_cmp_full(u, a):
    load_code()
    G_tr, G_te = u.full()
    out = {}
    out.update(cmp.arm_grid('full_mlp_rt', 'mlp', G_tr, u.y_tr, G_te, u.y_te, u.seed, a.n_jobs))
    out.update(cmp.arm_grid('full_hgb_rt', 'hgb', G_tr, u.y_tr, G_te, u.y_te, u.seed, a.n_jobs))
    return out


# ----------------------------------------------------------------------------- arms mlp_pca, mlp_full: the stored stage grids
def ladder_points(fs):
    """Every point of the stored stage grids of a feature set up to its widest stage, with the stage at which it
    first appears and its position in that stage grid (the order of the stored selection), and per fit (network,
    alpha, learning rate) the list of (patience, epoch limit) at which it is read."""
    grids = G.load()
    first, traj = {}, {}
    for k in range(MLP_TOP[fs] + 1):
        lists = grids['stages'][str(k)].get(fs)
        if lists is None:
            continue
        for i, p in enumerate(G.points(lists)):
            kk = G.key(*p)
            if kk not in first:
                first[kk] = {'key': kk, 'stage': k, 'order': i, 'alpha': float(p[0]), 'net': tuple(p[1]), 'lr': float(p[2]), 'pat': int(p[3]),
                             'cap': int(G.cap_of(*p))}
                traj.setdefault((float(p[0]), tuple(p[1]), float(p[2])), []).append((int(p[3]), int(G.cap_of(*p))))
    return first, {t: sorted(v) for t, v in traj.items()}


def _traj_job(fn, t, f, X, y, tr, va, variants, seed):
    """One CV fit of the perceptron (qcp_run.traj_fold), returned with its place in the table."""
    return t, f, fn(X, y, tr, va, t[0], t[1], t[2], variants, seed)


def ladder_cv(rows, path, X, y, folds, first, traj, seed, n_jobs):
    """One fit per (network, alpha, learning rate, fold), carried to the longest patience of the stored stages and
    read at every (patience, epoch limit) of them: qcp_run.traj_fold, the routine of the stored run, called once per
    fit instead of once per stage (the stored run repeated a fit at each stage and kept its first values; the model
    read at a given patience does not depend on how far the fit is carried on).  All fits go to one pool, largest
    networks first; a (network, alpha, learning rate) is stored when its five folds are back, and the table is
    written every two minutes, so an interrupted arm continues from there."""
    from joblib import Parallel, delayed, parallel_backend
    index = {r['key'] for r in rows}
    todo = [t for t in traj if not all(G.key(t[0], t[1], t[2], p) in index for p, _ in traj[t])]
    todo.sort(key=lambda t: -qcp.n_weights(t[1], X.shape[1]))
    nf = len(folds)
    st = {'n_new_fits_per_fold': len(todo), 'cv_fits_at_limit': 0, 'max_cv_epochs': 0, 'n_cv_fits_failed': 0}
    got, last, n_done = {}, time.time(), 0
    if todo:
        with parallel_backend('loky', inner_max_num_threads=1):
            gen = Parallel(n_jobs=n_jobs, return_as='generator_unordered')(
                delayed(_traj_job)(qcp.traj_fold, t, f, X, y, folds[f][0], folds[f][1], traj[t], seed) for t in todo for f in range(nf))
            for t, f, res in gen:
                t = (float(t[0]), tuple(t[1]), float(t[2]))
                got.setdefault(t, {})[f] = res
                if len(got[t]) < nf:
                    continue
                rr = [got[t][k] for k in range(nf)]
                del got[t]
                sec = sum(r[1] for r in rr)
                for j, (p, cap) in enumerate(traj[t]):
                    kk = G.key(t[0], t[1], t[2], p)
                    if kk in index:
                        continue
                    acc = np.array([[r[0][j][0] for r in rr]], dtype=float)
                    ep = [r[0][j][1] for r in rr]
                    fr = first[kk]
                    row = {'key': kk, 'stage': fr['stage'], 'order': fr['order'], 'alpha': float(t[0]), 'net': G.net_str(t[1]), 'lr': float(t[2]),
                           'pat': int(p), 'cap': int(cap)}
                    row.update({f'f{k}': float(acc[0, k]) for k in range(nf)})
                    row['cv'] = float(np.average(acc, axis=1)[0])
                    row.update({'ep_mean': float(np.mean(ep)), 'ep_max': int(max(ep)), 'n_at_cap': int(sum(r[0][j][2] for r in rr)), 'fit_sec': round(sec, 2)})
                    rows.append(row)
                    index.add(kk)
                n_done += 1
                if time.time() - last > 120:
                    retry_io(qcp.save_table, rows, path)
                    last = time.time()
                    log(f'    perceptron: {n_done} of {len(todo)} fits per fold stored')
        retry_io(qcp.save_table, rows, path)
        log(f'    perceptron: {n_done} of {len(todo)} fits per fold stored')
    for r in rows:
        st['cv_fits_at_limit'] += int(r['n_at_cap'])
        st['max_cv_epochs'] = max(st['max_cv_epochs'], int(r['ep_max']))
        st['n_cv_fits_failed'] += int(sum(np.isnan(float(r[f'f{f}'])) for f in range(nf)))
    return st


def arm_mlp(u, a, fs):
    load_code(('cmp', 'qcp'))
    X_tr, X_te = (u.F_tr, u.F_te) if fs == 'pca' else u.full()
    first, traj = ladder_points(fs)
    os.makedirs(pj(a.root, 'parts', 'cv'), exist_ok=True)
    path = pj(a.root, 'parts', 'cv', f'{u.name}_{fs}.csv')
    rows = qcp.load_table(path)
    st = ladder_cv(rows, path, X_tr, u.y_tr, u.folds, first, traj, u.seed, a.n_jobs)
    rows = qcp.load_table(path)                               # read back, so that a resumed and a fresh run select from the same file
    assert len(rows) == len(first) and {r['key'] for r in rows} == set(first), 'the stored table does not hold the points of the stage grids'
    top = MLP_TOP[fs]
    out = {f'mlp_{fs}_top_stage': top, f'mlp_{fs}_n_points': len(rows), f'mlp_{fs}_n_fits_per_fold': len(traj)}
    out.update({f'mlp_{fs}_{k}': v for k, v in st.items()})
    for k in range(top + 1):
        bp, pool = qcp.pick_of(rows, k)
        out.update({f'mlp_{fs}_s{k}_cv_acc': float(bp['cv']), f'mlp_{fs}_s{k}_key': bp['key'], f'mlp_{fs}_s{k}_n_pool': len(pool)})
    bp, pool = qcp.pick_of(rows, top)
    sc, ep, lim = qcp.refit(X_tr, u.y_tr, X_te, u.y_te, bp, u.seed)
    out.update({f'mlp_{fs}_alpha': float(bp['alpha']), f'mlp_{fs}_net': str(bp['net']), f'mlp_{fs}_lr': float(bp['lr']), f'mlp_{fs}_pat': int(bp['pat']),
                f'mlp_{fs}_cap': int(bp['cap']), f'mlp_{fs}_pick_stage': int(bp['stage']), f'mlp_{fs}_cv_acc': float(bp['cv']),
                f'mlp_{fs}_refit_epochs': ep, f'mlp_{fs}_refit_at_limit': lim})
    out.update({f'mlp_{fs}_{m}': float(v) for m, v in sc.items()})
    return out


def step_mlpcheck(model, q, seed, a, fs='pca'):
    """Same-node control of the perceptron arm (smoke units): the stored staged procedure (qcp_run.cv_stage, stages 0
    and 1 of one feature set, unchanged) against one fit per (network, alpha, learning rate, fold) carried to the
    longest patience of the stored stages, point by point, on one CPU model (an interrupted check continues from its
    stored fits only on the same CPU model; the hosts are recorded)."""
    load_code(('cmp', 'qcp'))
    name = unit_name(model, q, seed)
    os.makedirs(pj(a.root, 'tmp'), exist_ok=True)
    arm = ('mlpcheck' if fs == 'pca' else 'mlpcheck_full') + (a.suffix or '')
    part = pj(a.root, 'parts', 'arms', f'{name}__{arm}.json')
    if os.path.exists(part):
        log(f'skip (done): {name} {arm}')
        return
    t0 = time.time()
    warnings.filterwarnings('ignore')
    u = Unit(model, q, seed, a.root)
    X_tr = u.F_tr if fs == 'pca' else u.full()[0]
    log(f'{STARTED}: {name} {arm} host={os.uname().nodename} cpu={cpu_model()} n_jobs={a.n_jobs}')
    grids = G.load()
    p_st, p_sp, p_meta = (pj(a.root, 'tmp', f'{name}_{x}') for x in (f'staged_{fs}{a.suffix or ""}.csv', f'single_{fs}{a.suffix or ""}.csv', f'mlpcheck_{fs}{a.suffix or ""}_meta.json'))
    # an interrupted check continues from its stored fits only on the same CPU model; otherwise it starts again
    meta = json.load(open(p_meta)) if os.path.exists(p_meta) else None
    if meta is None or meta.get('cpu_model') != cpu_model():
        for p in (p_st, p_sp):
            if os.path.exists(p):
                os.remove(p)
        meta = {'cpu_model': cpu_model(), 'hosts': [], 'sec': 0.0}
    meta['hosts'] = sorted(set(meta['hosts'] + [os.uname().nodename]))
    write_json(p_meta, meta)
    rows_st = qcp.load_table(p_st)
    for k in (0, 1):
        qcp.cv_stage(rows_st, p_st, X_tr, u.y_tr, u.folds, grids['stages'][str(k)][fs], k, u.seed, a.n_jobs)
    rows_st = qcp.load_table(p_st)
    t_st = time.time() - t0
    keys = {r['key'] for r in rows_st}
    first, traj = ladder_points(fs)
    traj01 = {t: v for t, v in traj.items() if any(G.key(t[0], t[1], t[2], p) in keys for p, _ in v)}
    rows_sp = qcp.load_table(p_sp)
    ladder_cv(rows_sp, p_sp, X_tr, u.y_tr, u.folds, first, traj01, u.seed, a.n_jobs)
    rows_sp = qcp.load_table(p_sp)
    sp = {r['key']: r for r in rows_sp}
    worst, n_eq, n_meta = 0.0, 0, 0
    for r in rows_st:
        s = sp[r['key']]
        d = max(abs(float(r[f'f{f}']) - float(s[f'f{f}'])) for f in range(5))
        worst = max(worst, d)
        n_eq += int(d == 0.0)
        n_meta += int(int(r['stage']) == int(s['stage']) and int(r['order']) == int(s['order']) and int(r['cap']) == int(s['cap'])
                      and int(r['ep_max']) == int(s['ep_max']))
    b_st, _ = qcp.pick_of(rows_st, 1)
    b_sp, _ = qcp.pick_of([r for r in rows_sp if r['key'] in keys], 1)
    out = {'model': MODEL_LABEL[model], 'variant': VARIANT, 'q': q, 'seed': seed, 'feature_set': fs, 'n_points_staged_stages_0_1': len(rows_st),
           'n_points_equal_in_all_five_folds': n_eq, 'max_abs_diff_fold_accuracy': worst, 'n_points_same_stage_order_limit_epochs': n_meta,
           'same_pick_at_stage_1': int(b_st['key'] == b_sp['key']), 'n_fits_per_fold_single_pass': len(traj01),
           'sec_staged_last_start': round(t_st, 1), 'sec_single_pass_last_start': round(time.time() - t0 - t_st, 1),
           'cpu_model_of_every_fit': meta['cpu_model'], 'hosts_of_the_fits': ';'.join(meta['hosts'])}
    out.update(provenance(t0))
    for p in (p_st, p_sp, p_meta):
        try:
            os.remove(p)
        except OSError:
            pass
    write_json(part, out)
    log(f"{name} {arm}: {n_eq} of {len(rows_st)} points equal in all five folds, largest |difference| {worst:.1e}, same pick {out['same_pick_at_stage_1']} "
        f"[{out['sec']:.0f}s]")


def step_fit(model, q, seed, a):
    if a.arm in ('mlpcheck', 'mlpcheck_full'):
        return step_mlpcheck(model, q, seed, a, 'pca' if a.arm == 'mlpcheck' else 'full')
    name = unit_name(model, q, seed)
    part = pj(a.root, 'parts', 'arms', f'{name}__{a.arm}.json')
    if os.path.exists(part):
        log(f'skip (done): {name} {a.arm}')
        return
    t0 = time.time()
    warnings.filterwarnings('ignore')
    load_code()
    u = Unit(model, q, seed, a.root)
    assert not u.info.get('degenerate', 0), 'degenerate label: the unit is not scored'
    log(f'{STARTED}: {name} {a.arm} host={os.uname().nodename} cpu={cpu_model()} n_jobs={a.n_jobs} threads={os.environ.get("OMP_NUM_THREADS", "")}')
    fn = {'svm': arm_svm, 'qx': arm_qx, 'wg2x': arm_wg2x, 'orig': arm_orig, 'cmp_pca': arm_cmp_pca, 'cmp_full': arm_cmp_full,
          'mlp_pca': lambda u_, a_: arm_mlp(u_, a_, 'pca'), 'mlp_full': lambda u_, a_: arm_mlp(u_, a_, 'full')}[a.arm]
    out = fn(u, a)
    row = {'model': MODEL_LABEL[model], 'variant': VARIANT, 'q': q, 'seed': seed, 'arm': a.arm, 'n_train': int(u.N), 'n_test': int(len(u.y_te)),
           'host_build': u.info.get('host_build', '')}
    row.update(out)
    row.update(provenance(t0))
    retry_io(os.makedirs, os.path.dirname(part), exist_ok=True)
    retry_io(write_json, part, row)
    log(f'{name} {a.arm} done [{row["sec"]:.0f}s]')          # timings only: no score is printed


# ----------------------------------------------------------------------------- step work: the worker loop
STALE = 1200.0


def read_units(path):
    with open(path) as f:
        return [parse_unit(x.strip()) for x in f if x.strip() and not x.startswith('#')]


class Claims:
    def __init__(self, root, me):
        self.dir, self.me, self.cur = pj(root, 'claims'), me, None
        os.makedirs(self.dir, exist_ok=True)
        self.lock = threading.Lock()
        threading.Thread(target=self._beat, daemon=True).start()

    def _beat(self):
        while True:
            time.sleep(60)
            with self.lock:
                if self.cur:
                    try:
                        os.utime(self.cur, None)
                    except OSError:
                        pass

    def take(self, key):
        d = pj(self.dir, key)
        try:
            os.mkdir(d)
        except FileExistsError:
            try:
                owner = open(pj(d, 'owner')).read().strip()
            except OSError:
                owner = ''
            try:
                age = time.time() - os.stat(d).st_mtime
            except OSError:
                return False
            if owner != self.me and age < STALE:
                return False
            try:                                             # my own claim from before a requeue, or a claim nobody refreshes
                os.rename(d, d + f'.old.{self.me}.{int(time.time())}')
                os.mkdir(d)
            except OSError:
                return False
        with open(pj(d, 'owner'), 'w') as f:
            f.write(self.me)
        with self.lock:
            self.cur = d
        return True

    def release(self):
        with self.lock:
            d, self.cur = self.cur, None
        if d:
            try:
                os.remove(pj(d, 'owner'))
                os.rmdir(d)
            except OSError:
                pass


def run_item(a, spec, arm, logf):
    """One (unit, arm) as a child process.  A child that has not printed its start line after ten minutes is
    stopped and started again (the stalled imports the stored runbooks describe); at most three starts."""
    env = dict(os.environ)
    nth = '1' if arm in ONE_THREAD else str(min(a.n_jobs, THREADS_ARM))      # linear-algebra threads of the stored job files
    env.update({'OMP_NUM_THREADS': nth, 'OPENBLAS_NUM_THREADS': nth, 'MKL_NUM_THREADS': nth, 'PYTHONDONTWRITEBYTECODE': '1'})
    if arm == 'build':
        cmd = [PY, '-u', pj(HERE, 'flq_run.py'), '--step', 'build', '--unit', spec, '--root', a.root, '--n_jobs', str(a.n_jobs), '--cpu',
               '--sv_mem_gb', str(a.sv_mem_gb), '--no_claim']
    else:
        cmd = [PY, '-u', pj(HERE, 'flq_run.py'), '--step', 'fit', '--unit', spec, '--arm', arm, '--root', a.root, '--n_jobs', str(a.n_jobs)]
    for attempt in range(1, 4):
        with open(logf, 'a') as lf:
            lf.write(f'--- start {attempt} {time.strftime("%Y-%m-%d %H:%M:%S")} host={os.uname().nodename}\n')
            lf.flush()
            pos = lf.tell()
            p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, cwd=HERE)
            run_item.child = p
            t0, started = time.time(), False
            while p.poll() is None:
                time.sleep(5)
                if not started:
                    try:
                        with open(logf) as rf:
                            rf.seek(pos)
                            started = STARTED in rf.read()
                    except OSError:
                        pass
                    if not started and time.time() - t0 > 600:
                        try:
                            os.killpg(p.pid, signal.SIGKILL)
                        except OSError:
                            pass
                        p.wait()
                        lf.write(f'--- no start line after 600 s: stopped (start {attempt})\n')
                        break
            run_item.child = None
            if p.returncode is not None and (started or p.returncode != -9):
                return p.returncode, attempt
    return 99, 3


run_item.child = None


def wait_go(a):
    """Production jobs do nothing unless <root>/GO exists (RUNBOOK section 4); they wait up to 30 minutes for it."""
    if not a.need_go:
        return True
    t = time.time()
    while not os.path.exists(pj(a.root, 'GO')):
        if time.time() - t > a.go_wait * 60:
            log(f'no GO file after {a.go_wait:g} minutes: the gates have not been closed; nothing was computed; leaving')
            return False
        time.sleep(30)
    return True


def step_work(a):
    if not wait_go(a):
        return
    units = read_units(a.units)
    arms = a.arms.split(',') if a.arms else ARMS
    build_q = {int(x) for x in a.build_q.split(',')} if a.build_q else set()
    me = f"{os.environ.get('SLURM_ARRAY_JOB_ID', os.environ.get('SLURM_JOB_ID', 'pid' + str(os.getpid())))}_{os.environ.get('SLURM_ARRAY_TASK_ID', '0')}"
    if a.wid is not None:
        me += f'.{a.wid}'                                    # several workers in one job (flq_multi.sbatch)
    claims = Claims(a.root, me)
    os.makedirs(pj(a.root, 'logs', 'items'), exist_ok=True)
    os.makedirs(pj(a.root, 'parts', 'arms'), exist_ok=True)

    def on_term(signum, frame):
        p = run_item.child
        if p is not None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                pass
        claims.release()
        log(f'worker {me}: signal {signum}, claim released')
        os._exit(143)

    signal.signal(signal.SIGTERM, on_term)
    log(f'worker {me} host={os.uname().nodename} cpu={cpu_model()} n_jobs={a.n_jobs} units={len(units)} arms={arms} start={time.strftime("%Y-%m-%d %H:%M:%S")}')
    failed, idle_since, n_done = set(), None, 0
    while True:
        if not can_write(a.root):
            log(f'worker {me}: the scratch filesystem refuses writes; waiting')
            while not can_write(a.root):
                time.sleep(60)
            log(f'worker {me}: the scratch filesystem takes writes again')
        try:
            took, left, to_build = scan_and_take(a, units, arms, build_q, claims, failed)
        except OSError as e:
            log(f'worker {me}: {type(e).__name__}: {e}; trying again in a minute')
            time.sleep(60)
            continue
        if took is None:
            if left == 0:
                break
            idle_since = idle_since or time.time()
            if time.time() - idle_since > a.idle_exit * 60:
                log(f'worker {me}: nothing to take for {a.idle_exit} minutes ({left} items not finished), leaving')
                break
            time.sleep(60)
            continue
        idle_since = None
        spec, arm, key = took
        t = time.time()
        try:
            rc, attempts = run_item(a, spec, arm, pj(a.root, 'logs', 'items', key + '.log'))
        except OSError as e:
            rc, attempts = 98, 0
            log(f'worker {me}: {key} not run: {e}')
        try:
            claims.release()
        except OSError:
            pass
        n_done += int(rc == 0)
        if rc != 0 and can_write(a.root):
            failed.add(key)                                  # a failure while the filesystem refused writes is not held against the item
        log(f'worker {me}: {key} exit={rc} starts={attempts} [{time.time() - t:.0f}s]')
    log(f'worker {me}: done, {n_done} items finished here, {len(failed)} failed here {sorted(failed)} end={time.strftime("%Y-%m-%d %H:%M:%S")}')


def can_write(root):
    p = pj(root, 'tmp', f'.probe_{os.uname().nodename}_{os.getpid()}')
    try:
        os.makedirs(pj(root, 'tmp'), exist_ok=True)
        with open(p, 'w') as f:
            f.write('x')
        os.remove(p)
        return True
    except OSError:
        return False


def scan_and_take(a, units, arms, build_q, claims, failed):
    """The next item of this worker: a fit that is ready, else a unit to build.  Returns (item or None, number of
    items still open, units that could be built)."""
    if True:
        took, left, to_build, unbuilt = None, 0, [], set()
        order = [(u, arm) for u in units for arm in arms] if a.order == 'unit' else [(u, arm) for arm in arms for u in units]
        for (model, q, seed), arm in order:
            name = unit_name(model, q, seed)
            if not os.path.exists(pj(a.root, 'parts', 'build', name + '.json')):
                if name not in unbuilt:                      # not built yet
                    unbuilt.add(name)
                    left += 1
                    if q in build_q and f'{name}__build' not in failed:
                        to_build.append((model, q, seed, name))
                continue
            key = f'{name}__{arm}'
            if os.path.exists(pj(a.root, 'parts', 'arms', key + '.json')) or key in failed:
                continue
            if os.path.exists(pj(a.root, 'parts', 'build', name + '.degenerate')):
                continue
            left += 1
            if claims.take(key):
                if os.path.exists(pj(a.root, 'parts', 'arms', key + '.json')):     # finished by another worker in the meantime
                    claims.release()
                    continue
                took = (f'{model}:{q}:{seed}', arm, key)
                break
        if took is None:
            for model, q, seed, name in to_build:            # no fit is ready: build a unit on the CPUs of this worker
                if claims.take(f'{name}__build'):
                    if os.path.exists(pj(a.root, 'parts', 'build', name + '.json')):
                        claims.release()
                        continue
                    took = (f'{model}:{q}:{seed}', 'build', f'{name}__build')
                    break
        return took, left, to_build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--step', choices=['build', 'conc', 'svcheck', 'fit', 'work'], required=True)
    ap.add_argument('--unit', default=None, help='model:q:seed')
    ap.add_argument('--units', default=None, help='file with one model:q:seed per line (build, conc: all of them; work: the items)')
    ap.add_argument('--arm', choices=ARMS + ['mlpcheck', 'mlpcheck_full'])
    ap.add_argument('--arms', default=None)
    ap.add_argument('--root', default=pj(SCR, 'prod'))
    ap.add_argument('--method', choices=['sv', 'mps'], default=None)
    ap.add_argument('--gate', action='store_true')
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--stride', default=None, help='i/n: every n-th unit of the file starting at i (build, conc)')
    ap.add_argument('--need_go', action='store_true', help='production: do nothing unless <root>/GO exists')
    ap.add_argument('--go_wait', type=float, default=30.0, help='minutes a production job waits for the GO file')
    ap.add_argument('--wid', default=None, help='work: number of this worker inside a job that runs several')
    ap.add_argument('--suffix', default=None, help='mlpcheck: suffix of the part file (a repeat of the check)')
    ap.add_argument('--then_conc', default=None, help='build: afterwards, the concentration of the units of this file')
    ap.add_argument('--order', choices=['unit', 'arm'], default='unit', help='work: finish a unit first, or an arm over all units first')
    ap.add_argument('--build_q', default=None, help='work: qubit counts whose units a worker may build on its CPUs when no fit is ready')
    ap.add_argument('--no_claim', action='store_true', help='build of one unit started by a worker that already holds it')
    ap.add_argument('--only_q', default=None, help='comma list: only the units of the file with these q')
    ap.add_argument('--sv_mem_gb', type=float, default=40.0, help='memory the CPU state vectors may use')
    ap.add_argument('--idle_exit', type=float, default=20.0)
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    a = ap.parse_args()
    while True:                                              # a full scratch filesystem is waited out, not failed on
        try:
            for d in ['parts/build', 'parts/conc', 'parts/arms', 'logs', 'logs/items', 'claims', 'tmp']:
                os.makedirs(pj(a.root, d), exist_ok=True)
            if can_write(a.root):
                break
        except OSError:
            pass
        log('the scratch filesystem refuses writes; waiting a minute')
        time.sleep(60)
    if a.step == 'work':
        step_work(a)
        return
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    units = [parse_unit(a.unit)] if a.unit else read_units(a.units)
    if a.stride:
        i, n = (int(x) for x in a.stride.split('/'))
        units = units[i::n]
    if a.only_q:
        keep = {int(x) for x in a.only_q.split(',')}
        units = [u for u in units if u[1] in keep]
    if a.step == 'fit':
        for model, q, seed in units:
            step_fit(model, q, seed, a)
    else:
        # several build jobs may read the same list: a unit is taken by one of them
        me = f"{os.environ.get('SLURM_ARRAY_JOB_ID', os.environ.get('SLURM_JOB_ID', 'pid' + str(os.getpid())))}_{os.environ.get('SLURM_ARRAY_TASK_ID', '0')}"
        if not wait_go(a):
            return
        claims = Claims(a.root, me)
        log(f'{a.step}: {len(units)} units, host={os.uname().nodename} cpu={cpu_model()} gpu={gpu_name()} n_jobs={a.n_jobs}')
        for model, q, seed in units:
            name = unit_name(model, q, seed)
            if os.path.exists(pj(a.root, 'parts', a.step, name + '.json')):
                continue
            if a.step == 'svcheck' and not os.path.exists(pj(a.root, 'parts', 'build', name + '.json')):
                continue                                     # not built yet
            if a.no_claim:
                step_build(model, q, seed, a)
                continue
            if not claims.take(f'{name}__{a.step}'):
                continue
            try:
                (step_svcheck if a.step == 'svcheck' else step_build)(model, q, seed, a)
            finally:
                claims.release()
        if a.step in ('build', 'svcheck') and a.then_conc:
            # the same job goes on with the concentration of the kernel at the stored qubit counts (series of the README)
            a.step = 'conc'
            for model, q, seed in read_units(a.then_conc):
                name = unit_name(model, q, seed)
                if os.path.exists(pj(a.root, 'parts', 'conc', name + '.json')) or not claims.take(f'{name}__conc'):
                    continue
                try:
                    step_build(model, q, seed, a)
                finally:
                    claims.release()
    log('step done')


if __name__ == '__main__':
    main()
