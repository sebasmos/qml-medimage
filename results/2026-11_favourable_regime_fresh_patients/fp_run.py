#!/usr/bin/env python
"""
fp_run.py -- results/2026-11_favourable_regime_fresh_patients: the engineered-label comparison of the two-repetition
map bsp_r2 on draws of patients that are in none of the 20 stored subsets (RUNBOOK.md).

One unit = (source, encoder, q).  The source is a fresh draw ("draw:3", rows of fp_draws.py) or, for the smoke
test, a stored subset ("stored:0", rows and split of the stored run).  A unit runs in steps, each a process:

  --step build      rows, reduced features, standardised full embedding, quantum kernel, engineered label: the
                    lines of wg2_run.run_unit.  Features and labels are stored once per unit outside git (a
                    requeued job continues on the same numbers); the kernel goes to the node-local folder --tmp.
  --step svm        quantum SVM, RBF SVM and linear SVM over their stored stage 5 grids, with the stored caps
                    and with no cap (machinery of svc_run.py of the SVM folder: one child process per fit,
                    wall-clock limit for a fit with no cap, selection A of that folder).  Single-threaded.
  --step classical  the other stored candidates (logistic regression, full-embedding RBF SVM: wg2_run.py; random
                    forest, gradient boosting, perceptron of the original run: fv_run.py), the RBF kernel ridge
                    and the retuned gradient boosting (cmp_run.py).
  --step mlp        the perceptron on the stored stage grids, stage by stage as the stored ladder ran them
                    (qcp_run.py: cv_stage, pick_of, refit): stages 0 to 3 on the reduced features, 0 to 1 on the
                    full embedding.  The grids are the stored ones; the widening rule is not applied again.
  --step collect    one row of aggregates for the unit: every candidate, the best classical model, the lead.

Every estimator, grid and selection rule is the one of the stored folders, called from their code, imported
without change.  Per-row data (rows, features, labels, kernels) never leave the cluster and never enter git.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
REPO = os.path.dirname(RES)
FV = os.path.join(RES, '2026-11_favourable_regime')
CMP = os.path.join(RES, '2026-11_favourable_regime_comparators')
WG2 = os.path.join(RES, '2026-11_favourable_regime_widegrid2')
MLP = os.path.join(RES, '2026-11_favourable_regime_comparators_mlp')
SVC_DIR = os.path.join(RES, '2026-11_favourable_regime_svm_converged')
OUT = '/orcd/pool/005/sebasmos/qfx_controls/fresh_patients'
S5W = '/orcd/pool/005/sebasmos/s5_scale'
ENC = {'medsiglip-448': 'medsiglip', 'rad-dino': 'rad-dino'}
MODEL_LABEL = {'medsiglip-448': 'medsiglip-448-v2', 'rad-dino': 'rad-dino'}
VARIANT = 'bsp_r2'
SEED_BASE = 100                      # seed of draw d (folds, estimators) = 100 + d; the stored seeds are 0 to 19
MLP_LAST = {'pca': 3, 'full': 1}     # last stage of the stored ladder per feature set
METRICS = ['acc', 'bacc', 'f1', 'auc']
warnings.filterwarnings('ignore')

# candidates of the best classical model, in the order of the first maximum: (name, key of its CV accuracy, key of its test accuracy)
CANDIDATES = [('pca:logreg', 'k4_pca_logreg'), ('pca:svm_rbf', 'rbf_cap'), ('pca:rf', 'pca_rf'), ('pca:hgb', 'pca_hgb'), ('pca:mlp', 'pca_mlp'),
              ('full:logreg', 'k4_full_logreg'), ('full:svm_rbf', 'k4_full_rbf'), ('full:rf', 'full_rf'), ('full:hgb', 'full_hgb'), ('full:mlp', 'full_mlp'),
              ('pca:krr_rbf', 'krr_rbf'), ('pca:mlp_stage_grids', 'pca_mlpw'), ('pca:hgb_retuned', 'pca_hgb_rt'),
              ('full:mlp_stage_grids', 'full_mlpw'), ('full:hgb_retuned', 'full_hgb_rt'),
              ('pca:svm_rbf_no_cap', 'rbf_A'), ('pca:svm_linear_no_cap', 'lin_A')]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def code_md5():
    h = hashlib.md5()
    for f in [os.path.join(HERE, 'fp_run.py'), os.path.join(SVC_DIR, 'svc_run.py'), os.path.join(CMP, 'cmp_run.py'), os.path.join(WG2, 'wg2_run.py'),
              os.path.join(FV, 'fv_run.py'), os.path.join(MLP, 'qcp_run.py'), os.path.join(MLP, 'qcp_grid.py'), os.path.join(MLP, 'stage_grids.json'),
              os.path.join(REPO, 'qml_exact', 'data.py'), os.path.join(REPO, 'qml_exact', 'kernels.py'), os.path.join(REPO, 'qml_exact', 'geometry.py'),
              os.path.join(REPO, 'qve', 'process.py')]:
        with open(f, 'rb') as fh:
            h.update(fh.read())
    return h.hexdigest()


class Ctx:
    """Names, seed and files of one unit."""

    def __init__(self, a):
        self.kind, num = a.source.split(':')
        self.num = int(num)
        assert self.kind in ('draw', 'stored')
        self.model, self.q = a.model, a.q
        self.seed = SEED_BASE + self.num if self.kind == 'draw' else self.num
        tag = f'd{self.num}' if self.kind == 'draw' else f's{self.num}'
        self.name = f'{MODEL_LABEL[self.model]}_{VARIANT}_q{self.q}_{tag}'
        self.out, self.tmp, self.n_jobs, self.limit = a.out, a.tmp, a.n_jobs, a.limit
        self.cache = os.path.join(a.work, self.name + '.npz')
        for d in ['unit', 'fits', 'cv', 'arms']:
            os.makedirs(os.path.join(a.out, d), exist_ok=True)
        os.makedirs(a.work, exist_ok=True)

    def arm_path(self, arm):
        return os.path.join(self.out, 'arms', f'{self.name}_{arm}.json')

    def done(self, arm):
        return os.path.exists(self.arm_path(arm))

    def save(self, arm, d):
        tmp = self.arm_path(arm) + f'.tmp{os.getpid()}'
        with open(tmp, 'w') as f:
            json.dump(d, f, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
        os.replace(tmp, self.arm_path(arm))

    def load(self, arm):
        return json.load(open(self.arm_path(arm)))

    def arrays(self):
        z = np.load(self.cache, allow_pickle=False)
        return z['F_tr'], z['F_te'], z['G_tr'], z['G_te'], z['y_tr'], z['y_te'], json.loads(str(z['info']))

    def folds(self, y_tr):
        from sklearn.model_selection import StratifiedKFold
        return list(StratifiedKFold(n_splits=5, shuffle=True, random_state=self.seed).split(np.zeros(len(y_tr)), y_tr))


# ----------------------------------------------------------------------------- step build
def step_build(c):
    S = _load('svc_run', os.path.join(SVC_DIR, 'svc_run.py'))
    cmp, wg2 = S.load_code()
    from sklearn.metrics.pairwise import rbf_kernel
    from sklearn.preprocessing import StandardScaler
    data, kernels, geometry = cmp.data, cmp.kernels, cmp.geometry
    variant = kernels.variant_by_name(VARIANT)
    t0 = time.time()
    if os.path.exists(c.cache):
        F_tr, F_te, _, _, _, _, info = c.arrays()
        info['features_from_store'] = 1
        F_u = np.vstack([F_tr, F_te])
        Kq_u, _, _ = kernels.featuremap_kernels(variant, F_u, F_u[:1])
    else:
        if c.kind == 'draw':
            z = np.load(os.path.join(OUT, 'draws.npz'))
            p = np.load(f'{S5W}/pool_{ENC[c.model]}.npz', allow_pickle=True)
            X_tr = np.asarray(p['X'][z['train'][c.num]], dtype=np.float32)      # float32, as the stored loader gives them
            X_te = np.asarray(p['X'][z['test'][c.num]], dtype=np.float32)
        else:
            X, y_ins, _, _ = data.load_xy_model(c.model, c.num)
            X_tr, _, _, _, X_te, _ = data.split_like_qsvm(X, y_ins, c.num)
            del X
        # ---- from here on the lines of wg2_run.run_unit
        F_tr, F_te = data.prepare_features(c.q, X_tr, X_te)
        sc = StandardScaler().fit(X_tr)
        G_tr, G_te = sc.transform(X_tr).astype(np.float64), sc.transform(X_te).astype(np.float64)
        del X_tr, X_te
        N, n_te = len(F_tr), len(F_te)
        F_u = np.vstack([F_tr, F_te])
        Kq_u, _, _ = kernels.featuremap_kernels(variant, F_u, F_u[:1])
        s_pca = kernels.gamma_scale(F_tr)
        Kr_u = rbf_kernel(F_u, gamma=s_pca)
        syn = geometry.synthetic_labels(Kq_u, Kr_u, wg2.LAMBDA_MAIN)
        del Kr_u
        y01 = wg2.canonical(syn['huang'])
        y_tr, y_te = y01[:N], y01[N:]
        ok = (min(y_tr.sum(), N - y_tr.sum()) >= wg2.MIN_TRAIN_CLASS and min(y_te.sum(), n_te - y_te.sum()) >= wg2.MIN_TEST_CLASS)
        info = {'n_train': int(N), 'n_test': int(n_te), 'pos_frac_train': float(y_tr.mean()), 'pos_frac_test': float(y_te.mean()),
                'rbf_gamma_scale': float(s_pca), 'full_gamma_scale': float(1.0 / (G_tr.shape[1] * G_tr.var())), 'degenerate': int(not ok),
                'host_build': os.uname().nodename, 'features_from_store': 0}
        tmpf = c.cache + f'.tmp{os.getpid()}.npz'
        np.savez(tmpf, F_tr=F_tr, F_te=F_te, G_tr=G_tr, G_te=G_te, y_tr=y_tr, y_te=y_te, info=np.array(json.dumps(info)))
        os.replace(tmpf, c.cache)
    info['sec_build'] = round(time.time() - t0, 1)
    os.makedirs(c.tmp, exist_ok=True)
    np.save(os.path.join(c.tmp, c.name + '_Kq.npy'), Kq_u)
    print(f"{c.name} built: N={info['n_train']}/{info['n_test']} degenerate {info['degenerate']} features from store {info['features_from_store']} "
          f"[{info['sec_build']:.0f}s]", flush=True)


# ----------------------------------------------------------------------------- step svm
def step_svm(c):
    if c.done('svm'):
        print(f'{c.name} svm: done before', flush=True)
        return
    S = _load('svc_run', os.path.join(SVC_DIR, 'svc_run.py'))
    cmp, wg2 = S.load_code()
    t0 = time.time()
    F_tr, F_te, _, _, y_tr, y_te, info = c.arrays()
    if info['degenerate']:
        print(f'{c.name}: degenerate label, nothing fitted', flush=True)
        return
    Kq_u = np.load(os.path.join(c.tmp, c.name + '_Kq.npy'))
    N = len(y_tr)
    S.U.update({'seed': c.seed, 'F_tr': F_tr, 'F_te': F_te, 'y_tr': y_tr, 'y_te': y_te, 'K_tr': Kq_u[:N, :N], 'K_te': Kq_u[N:, :N],
                's_pca': cmp.kernels.gamma_scale(F_tr), 'folds': c.folds(y_tr)})
    S.U['cands'] = {arm: S.candidates(arm) for arm in S.ARMS}
    fits = S.Fits(os.path.join(c.out, 'fits', c.name + '.csv'), c.limit)
    cv = [(arm, pas, ci, f) for pas in ['cap', 'nocap'] for arm in S.ARMS for ci in range(len(S.U['cands'][arm])) for f in range(5)]
    fits.run([t for t in cv if t[1] == 'cap'], c.n_jobs, None)
    no = sorted([t for t in cv if t[1] == 'nocap'], key=lambda t: (-S.U['cands'][t[0]][t[2]][0], S.ARMS.index(t[0]), t[2], t[3]))
    fits.run(no, c.n_jobs, c.limit)
    out = {'limit_sec': c.limit}
    for arm in S.ARMS:
        cands = S.U['cands'][arm]
        idx = list(range(len(cands)))
        a_cap, hit, a_no, conv = S.cv_table(fits, arm, len(cands))
        cv_cap = np.average(a_cap, axis=1)
        i_cap = S.first_max_index(cv_cap, idx)
        a_A = np.where(conv == 1, a_no, a_cap)              # selection A of the SVM folder: no cap wherever the fit ended within the limit
        cv_A = np.average(a_A, axis=1)
        i_A = S.first_max_index(cv_A, idx)
        fits.run(list(dict.fromkeys([(arm, 'cap', i_cap, -1), (arm, 'nocap', i_A, -1)])), c.n_jobs, c.limit)
        r_cap, r_A = fits.get(arm, 'cap', i_cap, -1), fits.get(arm, 'nocap', i_A, -1)
        ended = int(r_A['status'] == 'ok')
        if not ended:
            fits.run([(arm, 'cap', i_A, -1)], c.n_jobs, None)
            r_A = fits.get(arm, 'cap', i_A, -1)
        ok_ = [fits.get(arm, 'nocap', ci, f) for ci in idx for f in range(5)]
        ok_ = [r for r in ok_ if r['status'] == 'ok']
        out.update({f'{arm}_n_cv_fits': int(a_cap.size), f'{arm}_cap_n_cv_hit': int(hit.sum()), f'{arm}_nocap_n_cv_not_ended': int(a_cap.size - conv.sum()),
                    f'{arm}_nocap_max_iter': int(max(r['n_iter'] for r in ok_)), f'{arm}_nocap_max_sec': float(max(r['sec'] for r in ok_)),
                    f'{arm}_cap_C': cands[i_cap][0], f'{arm}_cap_gamma': cands[i_cap][2], f'{arm}_cap_cv_acc': float(cv_cap[i_cap]),
                    f'{arm}_cap_pick_hit_cap': int(r_cap['hit_cap']), f'{arm}_A_C': cands[i_A][0], f'{arm}_A_gamma': cands[i_A][2],
                    f'{arm}_A_cv_acc': float(cv_A[i_A]), f'{arm}_A_refit_ended_without_cap': ended, f'{arm}_A_same_pick_as_cap': int(i_A == i_cap),
                    f'{arm}_A_C_lo': int(i_A < (12 if arm == 'rbf' else 1)), f'{arm}_A_C_hi': int(cands[i_A][0] == cands[-1][0])})
        out.update({f'{arm}_cap_{m}': float(r_cap[m]) for m in METRICS})
        out.update({f'{arm}_A_{m}': float(r_A[m]) for m in METRICS})
    fits.save()
    out['n_fits_failed'] = int(sum(str(r['status']).startswith('failed') for r in fits.rows.values()))
    out['svm_sec'], out['svm_host'] = round(time.time() - t0, 1), os.uname().nodename
    c.save('svm', out)
    print(f"{c.name} svm: RBF CV fits at the cap {out['rbf_cap_n_cv_hit']} of {out['rbf_n_cv_fits']}, fits with no cap not ended "
          f"{sum(out[f'{x}_nocap_n_cv_not_ended'] for x in S.ARMS)}, longest {out['rbf_nocap_max_sec']:.0f}s [{out['svm_sec']:.0f}s]", flush=True)


# ----------------------------------------------------------------------------- step classical
def step_classical(c):
    S = _load('svc_run', os.path.join(SVC_DIR, 'svc_run.py'))
    cmp, wg2 = S.load_code()
    from sklearn.metrics.pairwise import rbf_kernel
    F_tr, F_te, G_tr, G_te, y_tr, y_te, info = c.arrays()
    if info['degenerate']:
        print(f'{c.name}: degenerate label, nothing fitted', flush=True)
        return
    s_pca = cmp.kernels.gamma_scale(F_tr)
    F_u = np.vstack([F_tr, F_te])
    fv = None

    def run(arm, fn):
        if c.done(arm):
            return
        t = time.time()
        d = fn()
        d[arm + '_sec'], d[arm + '_host'] = round(time.time() - t, 1), os.uname().nodename
        c.save(arm, d)
        print(f'{c.name} {arm}: [{d[arm + "_sec"]:.0f}s]', flush=True)

    def pick(d, keep):
        return {k: v for k, v in d.items() if any(k.startswith(p) for p in keep)}
    run('pca_logreg', lambda: pick(wg2.arm_classical('pca_logreg', 'logreg', F_tr, y_tr, F_te, y_te, c.seed, c.n_jobs), ['k4_', 'pca_logreg_n_']))
    run('full_rbf', lambda: pick(wg2.arm_classical('full_rbf', 'rbf', G_tr, y_tr, G_te, y_te, c.seed, c.n_jobs, s=float(1.0 / (G_tr.shape[1] * G_tr.var())),
                                                   cap=wg2.CAP_FULL), ['k4_', 'full_rbf_n_']))
    run('full_logreg', lambda: pick(wg2.arm_classical('full_logreg', 'logreg', G_tr, y_tr, G_te, y_te, c.seed, c.n_jobs), ['k4_', 'full_logreg_n_']))
    for fs, A, B in [('pca', F_tr, F_te), ('full', G_tr, G_te)]:
        if not c.done('orig_' + fs):
            fv = fv or _load('fv_run', os.path.join(FV, 'fv_run.py'))
            run('orig_' + fs, lambda: fv.classical_arms(A, y_tr, B, y_te, c.seed, c.n_jobs, fs))       # the five classifiers of the original run; rf, hgb, mlp are used
    grams = [(name, num, (lambda g=num: rbf_kernel(F_u, gamma=g))) for name, _, num in wg2.gamma_list(wg2.K_MAX, s_pca)]
    run('krr_rbf', lambda: cmp.arm_krr('krr_rbf', grams, y_tr, y_te, c.seed))
    run('pca_hgb_rt', lambda: cmp.arm_grid('pca_hgb_rt', 'hgb', F_tr, y_tr, F_te, y_te, c.seed, c.n_jobs))
    run('full_hgb_rt', lambda: cmp.arm_grid('full_hgb_rt', 'hgb', G_tr, y_tr, G_te, y_te, c.seed, c.n_jobs))


# ----------------------------------------------------------------------------- step mlp
def step_mlp(c, last):
    sys.path.insert(0, MLP)
    import qcp_grid as G
    import qcp_run as R
    R.load_cmp()
    grids = G.load()
    F_tr, F_te, G_tr, G_te, y_tr, y_te, info = c.arrays()
    if info['degenerate']:
        print(f'{c.name}: degenerate label, nothing fitted', flush=True)
        return
    folds = c.folds(y_tr)
    for fs, A, B in [('pca', F_tr, F_te), ('full', G_tr, G_te)]:
        arm = fs + '_mlpw'
        if c.done(arm):
            continue
        t0 = time.time()
        path = os.path.join(c.out, 'cv', f'{c.name}_{fs}.csv')
        rows = R.load_table(path)
        st = {'n_new_fits_per_fold': 0, 'n_new_points': 0, 'n_recomputed_points': 0, 'recomputed_max_abs_diff': 0.0, 'cv_fits_at_limit': 0, 'max_cv_epochs': 0,
              'n_cv_fits_failed': 0}
        for k in range(last[fs] + 1):
            s_ = R.cv_stage(rows, path, A, y_tr, folds, grids['stages'][str(k)][fs], k, c.seed, c.n_jobs)
            for key in st:
                st[key] = max(st[key], s_[key]) if key in ('recomputed_max_abs_diff', 'max_cv_epochs') else st[key] + s_[key]
        bp, pool = R.pick_of(rows, last[fs])
        sc, ep, lim = R.refit(A, y_tr, B, y_te, bp, c.seed)
        d = {f'{arm}_cv_acc': float(bp['cv']), f'{arm}_alpha': float(bp['alpha']), f'{arm}_net': str(bp['net']), f'{arm}_lr': float(bp['lr']),
             f'{arm}_pat': int(bp['pat']), f'{arm}_pick_stage': int(bp['stage']), f'{arm}_n_pool': len(pool), f'{arm}_last_stage': last[fs],
             f'{arm}_refit_epochs': ep, f'{arm}_refit_at_limit': lim, f'{arm}_sec': round(time.time() - t0, 1), f'{arm}_host': os.uname().nodename}
        d.update({f'{arm}_{m}': v for m, v in sc.items()})
        d.update({f'{arm}_{k}': v for k, v in st.items()})
        c.save(arm, d)
        print(f"{c.name} {arm}: stages 0 to {last[fs]}, {len(pool)} points, {st['n_new_fits_per_fold']} fits per fold in this job, max epochs {st['max_cv_epochs']} "
              f"[{d[arm + '_sec']:.0f}s]", flush=True)


# ----------------------------------------------------------------------------- step collect
ARMS_NEEDED = ['svm', 'pca_logreg', 'full_rbf', 'full_logreg', 'orig_pca', 'orig_full', 'krr_rbf', 'pca_hgb_rt', 'full_hgb_rt', 'pca_mlpw', 'full_mlpw']


def step_collect(c):
    _, _, _, _, _, _, info = c.arrays()
    row = {'model': MODEL_LABEL[c.model], 'variant': VARIANT, 'q': c.q, 'source': c.kind, 'draw_or_seed': c.num, 'seed_used': c.seed, 'code_md5': code_md5()}
    row.update({k: info[k] for k in ['n_train', 'n_test', 'pos_frac_train', 'pos_frac_test', 'degenerate', 'host_build']})
    dest = os.path.join(c.out, 'unit', c.name + '.csv')
    if info['degenerate']:                                   # a class too small to fit and score: the unit is reported as such, with no lead
        pd.DataFrame([row]).to_csv(dest, index=False)
        print(f'{c.name} collected: degenerate label, no candidate fitted', flush=True)
        return
    for arm in ARMS_NEEDED:
        assert c.done(arm), f'{c.name}: arm {arm} is missing'
        row.update(c.load(arm))
    cv = np.array([row[p + '_cv_acc'] for _, p in CANDIDATES], dtype=float)
    j = int(np.argmax(cv))                                   # first maximum in the order of CANDIDATES
    row.update({'n_candidates': len(CANDIDATES), 'best_pick': CANDIDATES[j][0], 'best_cv_acc': float(cv[j]), 'best_acc': float(row[CANDIDATES[j][1] + '_acc']),
                'q_nc_acc': float(row['q_A_acc']), 'q_nc_cv_acc': float(row['q_A_cv_acc'])})
    row['lead'] = row['q_nc_acc'] - row['best_acc']
    tmp = dest + f'.tmp{os.getpid()}'
    pd.DataFrame([row]).to_csv(tmp, index=False)
    os.replace(tmp, dest)
    print(f'{c.name} collected: {len(CANDIDATES)} candidates, part file written', flush=True)   # no score in the log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--step', choices=['build', 'svm', 'classical', 'mlp', 'collect'], required=True)
    ap.add_argument('--source', required=True, help='draw:<d> or stored:<seed>')
    ap.add_argument('--model', choices=list(ENC), required=True)
    ap.add_argument('--q', type=int, required=True)
    ap.add_argument('--tmp', required=True)
    ap.add_argument('--out', default=os.path.join(OUT, 'parts'))
    ap.add_argument('--work', default=os.path.join(OUT, 'work', 'units'))
    ap.add_argument('--limit', type=float, default=7200.0)
    ap.add_argument('--mlp_last_pca', type=int, default=MLP_LAST['pca'], help='smoke test only: last stage of the reduced-feature perceptron')
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    a = ap.parse_args()
    c = Ctx(a)
    if a.step != 'collect' and os.path.exists(os.path.join(a.out, 'unit', c.name + '.csv')):
        print(f'skip (done): {c.name}', flush=True)
        return
    if a.step == 'build':
        step_build(c)
    elif a.step == 'svm':
        step_svm(c)
    elif a.step == 'classical':
        step_classical(c)
    elif a.step == 'mlp':
        step_mlp(c, {'pca': a.mlp_last_pca, 'full': MLP_LAST['full']})
    else:
        step_collect(c)
    print(f'step {a.step} done', flush=True)


if __name__ == '__main__':
    main()
