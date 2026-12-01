#!/usr/bin/env python
"""
run.py -- results/2026-11_method_encoding_range (R3).  Design: README.md in this folder (committed first).

  compute    python run.py compute --dataset mimic --model medsiglip-448-v2 --q 4 --seeds 0-9 [--out parts]
             python run.py compute --dataset breast_cancer --q 4 ;  --dataset synthetic_noisy --q 4
  aggregate  python run.py aggregate
  check      python run.py check
"""
import argparse
import glob
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, kernels, geometry, svm  # noqa: E402

data.MODELS['medsiglip-448-v2'] = (f'{data.BASE}/medsiglip-448-embeddings-v2/20-seeds', 'data_type9')
_spec = importlib.util.spec_from_file_location('qve_process_wt', os.path.join(REPO, 'qve', 'process.py'))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
data.data_prepare_cv = _mod.data_prepare_cv

PI = np.pi
LAM_REL = 1e-2
QS = [4, 8, 11]
FAMS = ['E0', 'E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E7']      # the 8 encoding families (E0t is a control, not a family)
MIMIC_MODELS = ['medsiglip-448-v2', 'rad-dino']


# ----------------------------------------------------------------------------- data
def load_xy(dataset, model, seed):
    if dataset == 'mimic':
        X, y, _, _ = data.load_xy_model(model, seed)
        return X, y
    from sklearn.datasets import load_breast_cancer, make_classification
    if dataset == 'breast_cancer':
        d = load_breast_cancer()
        return d.data.astype(np.float64), (1 - d.target).astype(int)         # positive = malignant (minority)
    if dataset == 'synthetic_noisy':                                          # SYNTHETIC, fixed data, only the split varies
        X, y = make_classification(n_samples=2000, n_features=40, n_informative=8, n_redundant=6, flip_y=0.10,
                                   class_sep=0.8, weights=[0.65, 0.35], random_state=0)
        return X, y
    raise ValueError(dataset)


def pca_features(q, Xtr, Xte):
    """qve.process.data_prepare_cv without the MinMax step: StandardScaler(train) -> PCA(q, full, rs=0)(train)."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    a, b = sc.transform(Xtr), sc.transform(Xte)
    pca = PCA(n_components=q, svd_solver='full', random_state=0).fit(a)
    return np.asarray(pca.transform(a), np.float64), np.asarray(pca.transform(b), np.float64)


# ----------------------------------------------------------------------------- encodings
def lin_map(Ztr, Zte, lo, hi):
    """Linear per-feature map of the TRAIN range to [lo, hi]; test clipped to [lo, hi]."""
    mn, mx = Ztr.min(0), Ztr.max(0)
    rg = np.where(mx > mn, mx - mn, 1.0)
    f = lambda Z: np.clip(lo + (hi - lo) * (Z - mn) / rg, lo, hi)
    return f(Ztr), f(Zte)


def quant_map(Ztr, Zte, dist, seed=0):
    from sklearn.preprocessing import QuantileTransformer
    qt = QuantileTransformer(n_quantiles=min(1000, len(Ztr)), output_distribution=dist, random_state=0).fit(Ztr)
    return qt.transform(Ztr), qt.transform(Zte)


def atan_map(Ztr, Zte, c):
    sd = Ztr.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    ttr, tte = np.arctan(c * Ztr / sd), np.arctan(c * Zte / sd)
    mn, mx = ttr.min(0), ttr.max(0)
    rg = np.where(mx > mn, mx - mn, 1.0)
    f = lambda T: np.clip(-PI / 2 + PI * (T - mn) / rg, -PI / 2, PI / 2)
    return f(ttr), f(tte)


def build(Ztr, Zte, F0tr, F0te):
    """cls: cl_key -> (Ctr, Cte) classical features; variants: list of dicts (quantum angles + reps + cl_key)."""
    cls = {'E0': (F0tr, F0te), 'E0t': lin_map(Ztr, Zte, -1.0, 1.0), 'E1': lin_map(Ztr, Zte, -PI, PI),
           'E2': lin_map(Ztr, Zte, -PI / 2, PI / 2)}
    u = quant_map(Ztr, Zte, 'uniform')
    cls['E5'] = (PI * (2 * u[0] - 1), PI * (2 * u[1] - 1))
    nrm = quant_map(Ztr, Zte, 'normal')
    cls['E7'] = tuple(PI * np.clip(a, -3, 3) / 3.0 for a in nrm)
    cls['E6c1'] = atan_map(Ztr, Zte, 1.0)
    cls['E6c2'] = atan_map(Ztr, Zte, 2.0)
    V = [dict(name='E0', cl='E0', src='E0', reps=1, A=cls['E0']),
         dict(name='E0t', cl='E0t', src='E0t', reps=1, A=cls['E0t']),
         dict(name='E1', cl='E1', src='E1', reps=1, A=cls['E1']),
         dict(name='E2', cl='E2', src='E2', reps=1, A=cls['E2'])]
    for n in (1, 2, 3, 4):
        V.append(dict(name=f'E3_n{n}', cl='E1', src='E1' if n == 1 else f'E3_n{n}', reps=n,
                      A=tuple(a / n for a in cls['E1'])))
    for n in (2, 3, 4):
        V.append(dict(name=f'E4_n{n}', cl='E0', src=f'E4_n{n}', reps=n, A=tuple(a / n for a in cls['E0'])))
    V.append(dict(name='E5', cl='E5', src='E5', reps=1, A=cls['E5']))
    V.append(dict(name='E6_c1', cl='E6c1', src='E6_c1', reps=1, A=cls['E6c1']))
    V.append(dict(name='E6_c2', cl='E6c2', src='E6_c2', reps=1, A=cls['E6c2']))
    V.append(dict(name='E7', cl='E7', src='E7', reps=1, A=cls['E7']))
    return cls, V


def qkernels(Atr, Ate, reps):
    if reps == 1:
        return kernels.quantum_kernels(Atr, Ate, 1.0)
    Ktr, Kte, _ = kernels.featuremap_kernels((f'bsp_r{reps}', 'bsp', dict(beta=1.0, reps=reps)), Atr, Ate)
    return Ktr, Kte


# ----------------------------------------------------------------------------- evaluation
def feat_eval(kernel, Ftr, ytr, Fte, yte, seed):
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    from sklearn.svm import SVC
    clf = SVC(kernel=kernel, C=1.0, gamma='scale', class_weight='balanced', random_state=seed).fit(Ftr, ytr)
    pred, dec = clf.predict(Fte), clf.decision_function(Fte)
    f1 = float(f1_score(yte, pred, pos_label=1, zero_division=0))
    return {'test_f1': f1, 'test_acc': float(accuracy_score(yte, pred)), 'test_auc': float(roc_auc_score(yte, dec)),
            'collapse': int(pred.sum() == 0 or f1 == 0.0), 'n_pred_pos': int(pred.sum())}


def geom(Ktr, eigR, ytr_pm):
    w, V = geometry.eigh_trace_normalised(Ktr)
    N = len(w)
    lam = LAM_REL * N
    wR, VR = eigR
    ww = np.clip(w, 0, None)
    p = ww / ww.sum()
    p = p[p > 1e-15]
    sQ, _ = geometry.model_complexity(w, V, ytr_pm, lam)
    sR, _ = geometry.model_complexity(wR, VR, ytr_pm, lam)
    return {'g_rbf_to_q': geometry.geometric_difference(wR, VR, w, V, lam), 's_q': sQ, 's_rbf': sR,
            'sq_over_srbf': sQ / sR if sR > 0 else np.nan, 'eff_rank': float(np.exp(-np.sum(p * np.log(p))))}


def run_cell(dataset, model, q, seeds, out_dir):
    from sklearn.metrics.pairwise import rbf_kernel
    os.makedirs(out_dir, exist_ok=True)
    tag = dataset if dataset != 'mimic' else model
    dest = os.path.join(out_dir, f'{dataset}_{tag}_q{q}.csv' if dataset == 'mimic' else f'{dataset}_q{q}.csv')
    rows = pd.read_csv(dest).to_dict('records') if os.path.exists(dest) else []
    done = {r['seed'] for r in rows}
    for seed in seeds:
        if seed in done:
            print(f'{tag} q={q} seed={seed} already done', flush=True)
            continue
        t0 = time.time()
        X, y = load_xy(dataset, model, seed)
        Xtr, ytr, _, _, Xte, yte = data.split_like_qsvm(X, y, seed)
        ytr, yte = np.asarray(ytr), np.asarray(yte)
        ytr_pm = 2.0 * ytr - 1.0
        F0tr, F0te = data.prepare_features(q, Xtr, Xte)                  # the paper's angles (MinMax on train + test)
        Ztr, Zte = pca_features(q, Xtr, Xte)
        mm = np.append(Ztr, Zte, axis=0)
        mn, mx = mm.min(0), mm.max(0)
        chk = np.abs((Ztr - mn) / (mx - mn) * 2 - 1 - F0tr).max()
        assert chk < 1e-5, f'E0 mismatch {chk}'
        cls, V = build(Ztr, Zte, F0tr, F0te)
        common = {'dataset': dataset, 'model': tag, 'q': q, 'seed': seed, 'n_train': len(ytr), 'n_test': len(yte)}
        eig = {}
        for key in sorted({v['cl'] for v in V}):
            Ctr, Cte = cls[key]
            Kr = rbf_kernel(Ctr, gamma=kernels.gamma_scale(Ctr))
            eig[key] = geometry.eigh_trace_normalised(Kr)
            for kn, kk in [('svm_linear_bal', 'linear'), ('svm_rbf_bal', 'rbf')]:
                rows.append({**common, 'kind': kn, 'variant': key, 'family': 'classical', 'cl_key': key, 'reps': 0,
                             **feat_eval(kk, Ctr, ytr, Cte, yte, seed)})
        cache = {}
        for v in V:
            if v['src'] not in cache:
                Ktr, Kte = qkernels(v['A'][0], v['A'][1], v['reps'])
                r = svm.fit_eval_raw(Ktr, ytr, Kte, yte, 'balanced')
                keep = {k: r[k] for k in ('test_f1', 'test_acc', 'test_auc', 'collapse', 'n_pred_pos', 'n_sv', 'train_f1')}
                off = float((Ktr.sum() - np.trace(Ktr)) / (len(Ktr) * (len(Ktr) - 1)))
                cache[v['src']] = {**keep, **geom(Ktr, eig[v['cl']], ytr_pm), 'offdiag_mean': off}
                del Ktr, Kte
            rows.append({**common, 'kind': 'qsvm', 'variant': v['name'], 'family': v['name'].split('_')[0],
                         'cl_key': v['cl'], 'reps': v['reps'], **cache[v['src']]})
        pd.DataFrame(rows).to_csv(dest, index=False)
        got = {r['variant']: r['test_f1'] for r in rows if r['seed'] == seed and r['kind'] == 'qsvm'}
        print(f'{tag} q={q} seed={seed} ' + ' '.join(f'{k}={v:.3f}' for k, v in got.items()) + f' | {time.time() - t0:.0f}s',
              flush=True)
    print('wrote', dest, len(rows), flush=True)


# ----------------------------------------------------------------------------- check
def check():
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    rng = np.random.RandomState(0)
    for n in (3, 4):
        A = rng.uniform(-3, 3, size=(4, n))
        sim = kernels.Sim(n)
        d1 = np.abs(sim.bsp_reps(A, 1) - kernels.bsp_statevectors(A)).max()
        print(f'n={n} bsp_reps(1) vs bsp_statevectors max|d|={d1:.2e}')
        for reps in (2, 3):
            mine = sim.bsp_reps(A, reps)
            worst = 0
            for s in range(len(A)):
                qc = QuantumCircuit(n)
                for _ in range(reps):
                    qc.h(range(n))
                    for k in range(n):
                        qc.rz(A[s, k], k)
                        qc.ry(A[s, k], k)
                    for i in range(n - 1):
                        qc.cx(i, i + 1)
                    for k in range(n):
                        qc.rz(A[s, k], k)
                ref = np.asarray(Statevector(qc).data.reshape([2] * n).transpose(list(range(n))[::-1]).reshape(-1))
                worst = max(worst, np.abs(ref - mine[s]).max())
            print(f'n={n} reps={reps} vs qiskit max|d|={worst:.2e}')
    # encodings on heavy-tailed synthetic features: ranges, clipping, concentration of the angles near 0
    Z = rng.standard_t(3, size=(600, 4)) * np.array([3, 2, 1, 0.5])
    Ztr, Zte = Z[:480], Z[480:]
    F0 = lin_map(np.vstack([Ztr, Zte]), np.vstack([Ztr, Zte]), -1, 1)[0][:480], lin_map(np.vstack([Ztr, Zte]), np.vstack([Ztr, Zte]), -1, 1)[0][480:]
    cls, V = build(Ztr, Zte, *F0)
    for k, (a, b) in cls.items():
        print(f'{k:5s} train[{a.min():+.2f},{a.max():+.2f}] test[{b.min():+.2f},{b.max():+.2f}] '
              f'median|angle|={np.median(np.abs(a)):.3f} frac|angle|<0.1={(np.abs(a) < 0.1).mean():.2f}')
    print('variants:', [(v['name'], v['reps'], v['cl']) for v in V])


# ----------------------------------------------------------------------------- statistics
_SIGNS = {}


def signflip(d):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 2:
        return np.nan, np.nan
    if n not in _SIGNS:
        import itertools
        _SIGNS[n] = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    null = _SIGNS[n] @ d / n
    obs = d.mean()
    return float(np.mean(null >= obs - 1e-12)), float(np.mean(np.abs(null) >= abs(obs) - 1e-12))


def boot_ci(d, n_iter=2000):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    rng = np.random.RandomState(42)
    m = d[rng.randint(0, len(d), size=(n_iter, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def holm(ps):
    ps = np.asarray(ps, float)
    out = np.full(len(ps), np.nan)
    ok = np.where(~np.isnan(ps))[0]
    order = ok[np.argsort(ps[ok])]
    m, run = len(order), 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * ps[j])
        out[j] = min(1.0, run)
    return out


# ----------------------------------------------------------------------------- aggregate
METRICS = {'offdiag': 'offdiag_mean', 'effrank': 'eff_rank', 'g': 'g_rbf_to_q', 'ratio': 'sq_over_srbf'}


def family_table(df):
    """Per (dataset, model, q, seed, family/variant): QSVM metrics and matched classical F1."""
    Q = df[df.kind == 'qsvm'].copy()
    B = df[df.kind != 'qsvm']
    lin = B[B.kind == 'svm_linear_bal'][['dataset', 'model', 'q', 'seed', 'cl_key', 'test_f1']].rename(columns={'test_f1': 'lin_own'})
    rbf = B[B.kind == 'svm_rbf_bal'][['dataset', 'model', 'q', 'seed', 'cl_key', 'test_f1']].rename(columns={'test_f1': 'rbf_own'})
    key = ['dataset', 'model', 'q', 'seed', 'cl_key']
    Q = Q.merge(lin, on=key).merge(rbf, on=key)
    e0 = lambda b, nm: b[b.cl_key == 'E0'][['dataset', 'model', 'q', 'seed', 'test_f1']].rename(columns={'test_f1': nm})
    Q = Q.merge(e0(B[B.kind == 'svm_linear_bal'], 'lin_e0'), on=['dataset', 'model', 'q', 'seed'])
    Q = Q.merge(e0(B[B.kind == 'svm_rbf_bal'], 'rbf_e0'), on=['dataset', 'model', 'q', 'seed'])
    return Q


def aggregate():
    parts = sorted(glob.glob(os.path.join(HERE, 'parts', '*.csv')))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(os.path.join(HERE, 'all_results.csv'), index=False)
    Q = family_table(df)
    num = ['test_f1', 'test_auc', 'collapse', 'n_sv', 'lin_own', 'rbf_own', 'lin_e0', 'rbf_e0'] + list(METRICS.values())
    grp = ['dataset', 'model', 'q', 'seed']
    fam = Q.groupby(grp + ['family'])[num].mean().reset_index()
    pooled = fam.groupby(['dataset', 'model', 'seed', 'family'])[num].mean().reset_index()
    pooled['q'] = 'pooled'
    fam['q'] = fam['q'].astype(str)
    fam = pd.concat([fam, pooled], ignore_index=True)
    var = Q[grp + ['variant', 'family'] + num].copy()
    pv = var.groupby(['dataset', 'model', 'seed', 'variant', 'family'])[num].mean().reset_index()
    pv['q'] = 'pooled'
    var['q'] = var['q'].astype(str)
    var = pd.concat([var, pv], ignore_index=True)
    comp, conc = [], []
    for (ds, md, q), g in fam.groupby(['dataset', 'model', 'q']):
        piv = lambda col, f: g[g.family == f].sort_values('seed')[col].values
        fams = [f for f in FAMS + ['E0t'] if (g.family == f).any()]
        base = piv('test_f1', 'E0')
        rows = {}
        for f in fams:
            a = piv('test_f1', f)
            r = {'dataset': ds, 'model': md, 'q': q, 'family': f, 'level': 'family', 'n_seeds': len(a),
                 'f1_mean': a.mean(), 'f1_sd': a.std(ddof=1), 'auc_mean': piv('test_auc', f).mean(),
                 'collapse_frac': piv('collapse', f).mean(), 'f1_lin_own': piv('lin_own', f).mean(),
                 'f1_rbf_own': piv('rbf_own', f).mean(), 'f1_lin_e0': piv('lin_e0', f).mean(),
                 'f1_rbf_e0': piv('rbf_e0', f).mean()}
            d = a - base
            p1, p2 = signflip(d)
            lo, hi = boot_ci(d)
            r.update({'d_vs_E0': d.mean(), 'ci_vs_E0': f'[{lo:.3f},{hi:.3f}]', 'W_vs_E0': f'{(d > 0).sum()}/{(d == 0).sum()}/{(d < 0).sum()}',
                      'p2_vs_E0': p2 if f != 'E0' else np.nan})
            tg = {'lin_own': piv('lin_own', f), 'rbf_own': piv('rbf_own', f), 'lin_e0': piv('lin_e0', f), 'rbf_e0': piv('rbf_e0', f)}
            tg['best'] = np.max(np.vstack(list(tg.values())), axis=0)
            for t, b in tg.items():
                dd = a - b
                r[f'd_{t}'], r[f'p1_{t}'] = dd.mean(), signflip(dd)[0]
                r[f'W_{t}'] = f'{(dd > 0).sum()}/{(dd == 0).sum()}/{(dd < 0).sum()}'
            for mk, col in METRICS.items():
                m = piv(col, f)
                r[f'{mk}_mean'] = np.nanmean(m)
                dm = m - piv(col, 'E0')
                r[f'{mk}_d_vs_E0'] = np.nanmean(dm)
                r[f'{mk}_p2_vs_E0'] = signflip(dm)[1] if f != 'E0' else np.nan
            rows[f] = r
        # Holm: vs E0 over the 7 non-reference families; vs classical over the 8 families
        nr = [f for f in FAMS if f != 'E0' and f in rows]
        for key, label in [('p2_vs_E0', 'holm_vs_E0')] + [(f'{mk}_p2_vs_E0', f'{mk}_holm_vs_E0') for mk in METRICS]:
            for f, h in zip(nr, holm([rows[f][key] for f in nr])):
                rows[f][label] = h
        fm = [f for f in FAMS if f in rows]
        for t in ['lin_own', 'rbf_own', 'lin_e0', 'rbf_e0', 'best']:
            for f, h in zip(fm, holm([rows[f][f'p1_{t}'] for f in fm])):
                rows[f][f'holm_{t}'] = h
        for f in fm:
            r = rows[f]
            r['edge_own_both'] = bool(max(r['holm_lin_own'], r['holm_rbf_own']) < 0.05 and r['d_lin_own'] > 0 and r['d_rbf_own'] > 0)
            r['edge_best'] = bool(r['holm_best'] < 0.05 and r['d_best'] > 0)
        comp.extend(rows.values())
        for f in fams:
            r = rows[f]
            conc.append({'dataset': ds, 'model': md, 'q': q, 'family': f, 'level': 'family',
                         **{k: r[k] for k in r if k.split('_')[0] in METRICS and k.endswith(('_mean', '_vs_E0'))}})
    # variant level (descriptive, uncorrected)
    for (ds, md, q), g in var.groupby(['dataset', 'model', 'q']):
        base = g[g.variant == 'E0'].sort_values('seed')
        for v, h in g.groupby('variant'):
            h = h.sort_values('seed')
            d = h.test_f1.values - base.test_f1.values
            r = {'dataset': ds, 'model': md, 'q': q, 'family': h.family.iloc[0], 'variant': v, 'level': 'variant', 'n_seeds': len(h),
                 'f1_mean': h.test_f1.mean(), 'f1_lin_own': h.lin_own.mean(), 'f1_rbf_own': h.rbf_own.mean(),
                 'collapse_frac': h.collapse.mean(), 'd_vs_E0': d.mean(), 'p2_vs_E0': signflip(d)[1] if v != 'E0' else np.nan}
            for t in ('lin_own', 'rbf_own'):
                dd = h.test_f1.values - h[t].values
                r[f'd_{t}'], r[f'p1_{t}'] = dd.mean(), signflip(dd)[0]
            comp.append(r)
            c = {'dataset': ds, 'model': md, 'q': q, 'family': h.family.iloc[0], 'variant': v, 'level': 'variant'}
            for mk, col in METRICS.items():
                c[f'{mk}_mean'] = h[col].mean()
                dm = h[col].values - base[col].values
                c[f'{mk}_d_vs_E0'] = np.nanmean(dm)
                c[f'{mk}_p2_vs_E0'] = signflip(dm)[1] if v != 'E0' else np.nan
            conc.append(c)
    C = pd.DataFrame(comp)
    C.to_csv(os.path.join(HERE, 'comparison.csv'), index=False)
    K = pd.DataFrame(conc)
    K.to_csv(os.path.join(HERE, 'concentration.csv'), index=False)
    write_summary(C, K, df)


def write_summary(C, K, df):
    F = C[C.level == 'family']
    pd.set_option('display.width', 250)
    cols = ['family', 'f1_mean', 'collapse_frac', 'f1_lin_own', 'f1_rbf_own', 'f1_lin_e0', 'f1_rbf_e0', 'd_vs_E0', 'holm_vs_E0',
            'd_lin_own', 'holm_lin_own', 'd_rbf_own', 'holm_rbf_own', 'd_best', 'holm_best', 'edge_own_both', 'edge_best']
    kc = ['family', 'offdiag_mean', 'offdiag_d_vs_E0', 'offdiag_holm_vs_E0', 'effrank_mean', 'effrank_d_vs_E0', 'effrank_holm_vs_E0',
          'g_mean', 'g_d_vs_E0', 'g_holm_vs_E0', 'ratio_mean', 'ratio_d_vs_E0', 'ratio_holm_vs_E0']
    with open(os.path.join(HERE, 'summary.md'), 'w') as f:
        f.write('# R3 encoding range: balanced SVC C=1, raw kernels, seeds 0-9, exact sign-flip, Holm (vs E0: 7 families two-sided; '
                'vs classical: 8 families one-sided). d_* = paired mean F1 difference (QSVM minus). lin/rbf_own = classical on the '
                "encoding's own features, *_e0 = classical on the E0 features. edge_own_both: Holm p < 0.05 vs own linear AND own RBF.\n\n")
        f.write(f'Edge cells (family level): own-both {int(F.edge_own_both.fillna(False).sum())} / {int(F.edge_own_both.notna().sum())}, '
                f'best-of-four {int(F.edge_best.fillna(False).sum())} / {int(F.edge_best.notna().sum())}.\n\n')
        for (ds, md, q), g in F.groupby(['dataset', 'model', 'q'], sort=False):
            f.write(f'## {ds} / {md} / q={q}\n\n' + g[cols].round(4).to_markdown(index=False) + '\n\n')
            kk = K[(K.dataset == ds) & (K.model == md) & (K.q == q) & (K.level == 'family')]
            f.write('Concentration / geometry (vs E0, Holm over 7)\n\n' + kk[kc].round(4).to_markdown(index=False) + '\n\n')
        V = C[C.level == 'variant']
        f.write('## Variant level (pooled over q, uncorrected, descriptive)\n\n')
        vc = ['dataset', 'model', 'variant', 'f1_mean', 'f1_lin_own', 'f1_rbf_own', 'd_vs_E0', 'p2_vs_E0', 'd_lin_own', 'p1_lin_own', 'd_rbf_own', 'p1_rbf_own']
        f.write(V[V.q.astype(str) == 'pooled'][vc].round(4).to_markdown(index=False) + '\n')
    print(F[['dataset', 'model', 'q'] + cols].round(3).to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('--dataset', default='mimic')
    ap.add_argument('--model', default='')
    ap.add_argument('--q', type=int)
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    a = ap.parse_args()
    warnings.filterwarnings('ignore')
    if a.cmd == 'compute':
        run_cell(a.dataset, a.model, a.q, data.parse_seeds(a.seeds), a.out)
    elif a.cmd == 'check':
        check()
    else:
        aggregate()
