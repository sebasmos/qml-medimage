"""
Method S2 (issue #59): geometry-guided quantum kernel design.

  python run.py compute --index I [--out parts]        one (encoder, q, seed) task (index into the grid)
  python run.py compute --model rad-dino --q 4 --seed 0
  python run.py aggregate [--parts parts]               all_results / selection / comparison / summary

Per (encoder, q, seed): build a family of 36 kernels (train, validation and test blocks), score each on
the TRAINING rows only (g(RBF->Q) at lambda = 1e-2 N, effective rank, off-diagonal mean, s_Q, s_RBF, ratio),
validation cross-KTA on the validation fold, choose one kernel per rule
  A: max g(RBF->Q) among non-concentrated kernels
  B: min s_Q among non-concentrated kernels with g >= 1.3
  C: max validation KTA
and fit the balanced precomputed SVC once per rule on the TEST split.  For the oracle and random-pick bounds all
kernels are also evaluated on test (upper bound / expectation only, never selected on).
"""
import argparse
import os
_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 2))  # repo root
import sys
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
from qml_exact import data, geometry, kernels, stats, svm  # noqa: E402

data.MODELS['medsiglip-448-v2'] = (f'{data.BASE}/medsiglip-448-embeddings-v2/20-seeds', 'data_type9')
# baselines file uses 'medsiglip-v2' for the same data
BASELINE_KEY = {'medsiglip-448-v2': 'medsiglip-v2', 'rad-dino': 'rad-dino'}
MODELS = ['medsiglip-448-v2', 'rad-dino']
QS = [4, 6, 8, 11, 16]
SEEDS = list(range(10))
GRID = [(m, q, s) for q in (16, 11, 8, 6, 4) for m in MODELS for s in SEEDS]   # 100 tasks, q = 16 first
LAMBDA_REL = 1e-2
G_MIN = 1.3
N_PERM = 5
BETAS = [1.0, 0.5, 0.25, 0.125]


def family():
    """36 kernels: bsp reps 1-3, zz reps 1-3, hwe reps 1-2, projected bsp; each at beta in {1, 1/2, 1/4, 1/8}.
    Contains the 12 VARIANTS of the feature-map screen (bsp_b1/.5/.25, bsp_r2/r3, zz r1,r2 at b1,.5, proj_bsp,
    hwe_r2 at b1,.5)."""
    out = []
    for fam, reps_list in [('bsp', [1, 2, 3]), ('zz', [1, 2, 3]), ('hwe', [1, 2]), ('proj', [1])]:
        for r in reps_list:
            for b in BETAS:
                out.append((f'{fam}_r{r}_b{b:g}', fam, dict(beta=b, reps=r)))
    return out


FAMILY = family()
assert len(FAMILY) <= 40


# ----------------------------------------------------------------------------- features incl. validation
def features(model, q, seed):
    X, y, classes, fname = data.load_xy_model(model, seed)
    X_tr, y_tr, X_va, y_va, X_te, y_te = data.split_like_qsvm(X, y, seed)
    F_tr, F_te = data.prepare_features(q, X_tr, X_te)           # exactly the paper / baseline features
    std = StandardScaler().fit(X_tr)
    pca = PCA(n_components=q, svd_solver='full', random_state=0).fit(std.transform(X_tr))
    P = lambda Z: pca.transform(std.transform(Z))
    mm = MinMaxScaler(feature_range=(-1, 1)).fit(np.append(P(X_tr), P(X_te), axis=0))   # as data_prepare_cv
    assert np.allclose(mm.transform(P(X_tr)), F_tr, atol=1e-9) and np.allclose(mm.transform(P(X_te)), F_te, atol=1e-9)
    F_va = mm.transform(P(X_va))
    return F_tr, F_va, F_te, np.asarray(y_tr), np.asarray(y_va), np.asarray(y_te), fname


def eff_rank_from_w(w):
    """geometry.eff_rank on the eigenvalues of the trace-normalised kernel (scale-free, same formula)."""
    e = np.maximum(w, 0)
    s = e.sum()
    if s <= 0:
        return 1.0
    p = e / s
    p = p[p > 1e-15]
    return float(np.exp(-np.sum(p * np.log(p))))


def val_kta(Kv, yv_pm, yt_pm):
    """Centred alignment of the validation x train block with the label outer product (both label vectors
    centred by their own mean; the rectangular block is double-centred)."""
    Kc = Kv - Kv.mean(0, keepdims=True) - Kv.mean(1, keepdims=True) + Kv.mean()
    a, b = yv_pm - yv_pm.mean(), yt_pm - yt_pm.mean()
    den = np.linalg.norm(Kc) * np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ Kc @ b / den) if den > 0 else 0.0


def build_kernel(variant, F_tr, F_ev, q):
    name, fam, prm = variant
    if fam == 'bsp' and prm['reps'] == 1 and q >= 12:           # MPS contraction, validated max |dK| 4e-15
        A_tr, A_ev = prm['beta'] * F_tr, prm['beta'] * F_ev
        K_tr = kernels.mps_kernel(A_tr, A_tr, workers=1, unit_diag=True)
        K_ev = kernels.mps_kernel(A_ev, A_tr, workers=1)
        return K_tr, K_ev, {}
    return kernels.featuremap_kernels(variant, F_tr, F_ev)


def select(df, rule, ycol=None, kta_col='val_kta'):
    """Return (index label, fallback flag)."""
    ok = ~df['concentrated']
    if rule == 'A':
        if ok.any():
            return df.loc[ok, 'g_rbf_to_q'].idxmax(), 0
        return df['g_rbf_to_q'].idxmax(), 1
    if rule == 'B':
        s = ycol or 's_q'
        cand = ok & (df['g_rbf_to_q'] >= G_MIN)
        if cand.any():
            return df.loc[cand, s].idxmin(), 0
        if ok.any():
            return df.loc[ok, 'g_rbf_to_q'].idxmax(), 1
        return df['g_rbf_to_q'].idxmax(), 2
    if rule == 'C':
        return df[kta_col].idxmax(), 0
    raise ValueError(rule)


def compute(model, q, seed, out):
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, f'{model}_q{q}_seed{seed}_selected.csv')):
        print('already done', model, q, seed)
        return
    t0 = time.time()
    F_tr, F_va, F_te, y_tr, y_va, y_te, fname = features(model, q, seed)
    N, V = len(y_tr), len(y_va)
    ytr_pm, yva_pm = 2.0 * y_tr - 1, 2.0 * y_va - 1
    lam = LAMBDA_REL * N
    rng = np.random.RandomState(1000 * seed + q)
    perms = [(rng.permutation(len(y_tr)), rng.permutation(len(y_va))) for _ in range(N_PERM)]
    F_ev = np.vstack([F_va, F_te])

    gamma = kernels.gamma_scale(F_tr)
    Kr_tr = rbf_kernel(F_tr, gamma=gamma)
    wR, VR = geometry.eigh_trace_normalised(Kr_tr)
    sR_real, _ = geometry.model_complexity(wR, VR, ytr_pm, lam)
    sR_perm = [geometry.model_complexity(wR, VR, ytr_pm[pt], lam)[0] for pt, _ in perms]
    print(f'[{model} q={q} s={seed}] setup {time.time()-t0:.0f}s N={N} V={V} T={len(y_te)} s_rbf={sR_real:.3f}', flush=True)

    ckpt = os.path.join(out, f'{model}_q{q}_seed{seed}_ckpt.pkl')
    rows = pd.read_pickle(ckpt).to_dict('records') if os.path.exists(ckpt) else []   # resume after a timeout
    done = {r['kernel'] for r in rows}
    for variant in FAMILY:
        name, fam, prm = variant
        if name in done:
            continue
        tk = time.time()
        K_tr, K_ev, extra = build_kernel(variant, F_tr, F_ev, q)
        K_va, K_te = K_ev[:V], K_ev[V:]
        t_k = time.time() - tk
        w, Vv = geometry.eigh_trace_normalised(K_tr)
        off = K_tr[~np.eye(N, dtype=bool)]
        er = eff_rank_from_w(w)
        g = geometry.geometric_difference(wR, VR, w, Vv, lam)
        sQ, _ = geometry.model_complexity(w, Vv, ytr_pm, lam)
        row = {'model': model, 'q': q, 'seed': seed, 'kernel': name, 'family': fam, 'reps': prm['reps'],
               'beta': prm['beta'], 'N': N, 'offdiag_mean': float(off.mean()), 'eff_rank': er,
               'concentrated': bool(er > N / 2 or off.mean() < 1e-2),
               'g_rbf_to_q': g, 's_q': sQ, 's_rbf': sR_real, 'ratio': sR_real / (g ** 2 * sQ) if sQ > 0 else np.nan,
               'val_kta': val_kta(K_va, yva_pm, ytr_pm)}
        for p, (pt, pv) in enumerate(perms):
            row[f's_q_perm{p}'] = geometry.model_complexity(w, Vv, ytr_pm[pt], lam)[0]
            row[f'val_kta_perm{p}'] = val_kta(K_va, yva_pm[pv], ytr_pm[pt])
            row[f'ratio_perm{p}'] = sR_perm[p] / (g ** 2 * row[f's_q_perm{p}']) if row[f's_q_perm{p}'] > 0 else np.nan
        # test evaluation of every kernel (needed for the chosen one; oracle / random bounds use the rest)
        r = svm.fit_balanced_precomputed(K_tr, y_tr, K_te, y_te, seed)
        clf = SVC(kernel='precomputed', C=1.0, class_weight='balanced', random_state=seed).fit(K_tr, y_tr)
        row.update({'test_f1': r['test_f1'], 'test_accuracy': r['test_accuracy'], 'test_auc': r['auc_decision'],
                    'collapse': r['collapse'], 'n_sv': r['n_sv'],
                    'train_f1': float(f1_score(y_tr, clf.predict(K_tr), pos_label=1, zero_division=0))})
        row['sec_kernel'], row['sec_total'] = round(t_k, 1), round(time.time() - tk, 1)
        rows.append(row)
        pd.DataFrame(rows).to_pickle(ckpt)
        print(f'  {name:12s} kern {t_k:6.1f}s tot {time.time()-tk:6.1f}s g={g:.2f} er={er:.0f} off={off.mean():.3f} '
              f'sQ={sQ:.2f} kta={row["val_kta"]:.3f} f1={r["test_f1"]:.3f}', flush=True)
        del K_tr, K_ev, K_va, K_te, w, Vv
    df = pd.DataFrame(rows)
    df = df.set_index(pd.Index([r['kernel'] for r in rows]), drop=False)
    df = df.loc[[v[0] for v in FAMILY]].reset_index(drop=True)   # family order regardless of resume

    sel_rows = []

    def add(rule, idx, flag, tag):
        r = df.loc[idx]
        sel_rows.append({'model': model, 'q': q, 'seed': seed, 'rule': rule, 'kind': tag, 'kernel': r['kernel'],
                         'family': r['family'], 'fallback': flag, 'g_rbf_to_q': r['g_rbf_to_q'], 's_q': r['s_q'],
                         's_rbf': r['s_rbf'], 'ratio': r['ratio'], 'eff_rank': r['eff_rank'],
                         'offdiag_mean': r['offdiag_mean'], 'val_kta': r['val_kta'], 'test_f1': r['test_f1'],
                         'test_accuracy': r['test_accuracy'], 'test_auc': r['test_auc'], 'collapse': r['collapse'],
                         'train_f1': r['train_f1'], 'n_candidates': int((~df['concentrated']).sum())})

    for rule in 'ABC':
        i, fl = select(df, rule)
        add(rule, i, fl, 'real')
    # oracle (test-F1 upper bound, never a result)
    add('oracle', df['test_f1'].idxmax(), 0, 'bound')
    # permuted-label null: selection with permuted train (and validation) labels, kernel then validated as usual
    for p in range(N_PERM):
        d = df.copy()
        d['s_q'] = df[f's_q_perm{p}']
        d['val_kta'] = df[f'val_kta_perm{p}']
        for rule in 'BC':
            i, fl = select(d, rule)
            add(rule, i, fl, f'null{p}')
    sel = pd.DataFrame(sel_rows)
    sel.insert(5, 'random_mean_f1', float(df['test_f1'].mean()))
    base = f'{model}_q{q}_seed{seed}'
    df.to_csv(os.path.join(out, base + '_kernels.csv'), index=False)
    sel.to_csv(os.path.join(out, base + '_selected.csv'), index=False)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    print(f'[{model} q={q} s={seed}] done {time.time()-t0:.0f}s', flush=True)


# ----------------------------------------------------------------------------- aggregation
def aggregate(parts, outdir):
    ks = pd.concat([pd.read_csv(os.path.join(parts, f)) for f in sorted(os.listdir(parts)) if f.endswith('_kernels.csv')])
    sl = pd.concat([pd.read_csv(os.path.join(parts, f)) for f in sorted(os.listdir(parts)) if f.endswith('_selected.csv')])
    ks.to_csv(os.path.join(outdir, 'kernel_scores.csv'), index=False)
    real = sl[sl.kind.isin(['real', 'bound'])].copy()
    real.to_csv(os.path.join(outdir, 'selection.csv'), index=False)
    rows = []
    for (m, q, s), g in sl.groupby(['model', 'q', 'seed']):
        for _, r in g[g.kind.isin(['real', 'bound'])].iterrows():
            rows.append({'model': m, 'q': q, 'seed': s, 'method': f'rule_{r["rule"]}' if r['rule'] in 'ABC' else 'oracle',
                         'test_f1': r['test_f1'], 'test_accuracy': r['test_accuracy'], 'test_auc': r['test_auc'],
                         'collapse': r['collapse'], 'train_f1': r['train_f1'], 'kernel': r['kernel'],
                         'g_rbf_to_q': r['g_rbf_to_q'], 'ratio': r['ratio'], 'eff_rank': r['eff_rank']})
        kk = ks[(ks.model == m) & (ks.q == q) & (ks.seed == s)]
        rows.append({'model': m, 'q': q, 'seed': s, 'method': 'random_pick', 'test_f1': kk['test_f1'].mean(),
                     'test_accuracy': kk['test_accuracy'].mean(), 'test_auc': kk['test_auc'].mean(),
                     'collapse': kk['collapse'].mean(), 'train_f1': kk['train_f1'].mean()})
        for rule in 'BC':
            nn = g[g.kind.str.startswith('null') & (g.rule == rule)]
            rows.append({'model': m, 'q': q, 'seed': s, 'method': f'null_{rule}', 'test_f1': nn['test_f1'].mean(),
                         'test_accuracy': nn['test_accuracy'].mean(), 'test_auc': nn['test_auc'].mean(),
                         'collapse': nn['collapse'].mean(), 'train_f1': nn['train_f1'].mean()})
    res = pd.DataFrame(rows)
    bpath = os.environ.get('BASELINES', os.path.join(_REPO, "results/2026-11_rerun_v2/all_results.csv"))
    b = pd.read_csv(bpath)
    inv = {v: k for k, v in BASELINE_KEY.items()}
    b = b[b.classifier.isin(['qsvm_bal', 'svm_linear_bal', 'svm_rbf_cv', 'svm_rbf_bal']) & b.q.isin(QS) & b.model.isin(inv)]
    b = b.assign(model=b.model.map(inv),
                 method=b.classifier.map({'qsvm_bal': 'qsvm_bal_beta1', 'svm_linear_bal': 'linear_bal',
                                          'svm_rbf_cv': 'rbf_cv_bal', 'svm_rbf_bal': 'rbf_bal'}))
    b = b[['model', 'q', 'seed', 'method', 'test_f1', 'test_accuracy', 'test_auc', 'collapse', 'train_f1']]
    # keep only (model, q, seed) cells that the method has
    cells = set(zip(sl.model, sl.q, sl.seed))
    b = b[[c in cells for c in zip(b.model, b.q, b.seed)]]
    res = pd.concat([res, b], ignore_index=True)
    res.to_csv(os.path.join(outdir, 'all_results.csv'), index=False)

    methods = ['rule_A', 'rule_B', 'rule_C', 'null_B', 'null_C', 'random_pick', 'oracle',
               'qsvm_bal_beta1', 'linear_bal', 'rbf_cv_bal', 'rbf_bal']
    crow, prow = [], []
    for (m, q), g in res.groupby(['model', 'q']):
        piv = g.pivot_table(index='seed', columns='method', values='test_f1')
        crow.append({'model': m, 'q': q, 'n_seeds': len(piv), **{k: piv[k].mean() for k in methods if k in piv}})
        for meth in ['rule_A', 'rule_B', 'rule_C']:
            for base in ['qsvm_bal_beta1', 'linear_bal', 'rbf_cv_bal', 'random_pick', 'null_B', 'null_C']:
                if meth in piv and base in piv:
                    d = piv[[meth, base]].dropna()
                    ps = stats.paired_summary(d[meth].values, d[base].values)
                    prow.append({'model': m, 'q': q, 'method': meth, 'baseline': base, 'n': len(d),
                                 'mean_method': d[meth].mean(), 'mean_baseline': d[base].mean(), **ps})
    comp = pd.DataFrame(crow)
    comp.to_csv(os.path.join(outdir, 'comparison.csv'), index=False)
    pd.DataFrame(prow).to_csv(os.path.join(outdir, 'paired_stats.csv'), index=False)
    return ks, sl, res, comp, pd.DataFrame(prow)


def summary(outdir, ks, sl, res, comp, pst):
    L = ['# Method S2: geometry-guided kernel design, summary', '']
    cols = ['rule_A', 'rule_B', 'rule_C', 'qsvm_bal_beta1', 'linear_bal', 'rbf_cv_bal', 'random_pick', 'oracle', 'null_B', 'null_C']
    L += ['## Mean test F1 per (encoder, q)', '',
          '| encoder | q | n seeds | ' + ' | '.join(cols) + ' |', '|' + '---|' * (len(cols) + 3)]
    for _, r in comp.sort_values(['model', 'q']).iterrows():
        L.append(f'| {r["model"]} | {r["q"]} | {r["n_seeds"]} | ' + ' | '.join(f'{r[c]:.3f}' for c in cols) + ' |')
    L += ['', '## Mean over all cells', '', '| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols),
          '| ' + ' | '.join(f'{comp[c].mean():.4f}' for c in cols) + ' |', '']
    for m, g in comp.groupby('model'):
        L.append(f'- {m}: ' + ', '.join(f'{c}={g[c].mean():.4f}' for c in cols))
    L += ['', '## Cells where a rule differs from a baseline (sign-flip two-sided p < 0.05)', '']
    sig = pst[(pst.p_signflip_two_sided < 0.05)].sort_values(['method', 'baseline', 'model', 'q'])
    if len(sig) == 0:
        L.append('None.')
    else:
        L += ['| encoder | q | method | baseline | delta | wins/ties/losses | p two-sided | CI95 |', '|---|---|---|---|---|---|---|---|']
        for _, r in sig.iterrows():
            L.append(f'| {r["model"]} | {r["q"]} | {r["method"]} | {r["baseline"]} | {r["delta_mean"]:+.4f} | '
                     f'{r["wins"]}/{r["ties"]}/{r["losses"]} | {r["p_signflip_two_sided"]:.4f} | '
                     f'[{r["ci_low_95"]:+.4f}, {r["ci_high_95"]:+.4f}] |')
    L += ['', f'Number of (cell, rule, baseline) tests: {len(pst)}; with p < 0.05 two-sided: {len(sig)} '
          f'(expected by chance at 5 %: {0.05*len(pst):.1f}). No multiplicity correction.', '']
    real = sl[sl.kind == 'real']
    fams = sorted(real.family.unique())
    L += ['## Selected family (share of cells x seeds)', '', '| rule | ' + ' | '.join(fams) + ' | fallback share |',
          '|' + '---|' * (len(fams) + 2)]
    for rule, g in real.groupby('rule'):
        fam = g.family.value_counts(normalize=True)
        L.append(f'| {rule} | ' + ' | '.join(f'{fam.get(f, 0):.2f}' for f in fams) + f' | {(g.fallback > 0).mean():.2f} |')
    L += ['', '## Selected kernel (top 8 per rule)', '']
    for rule, g in real.groupby('rule'):
        L.append(f'- rule {rule}: ' + ', '.join(f'{k} ({v})' for k, v in g.kernel.value_counts().head(8).items()))
    L += ['', '## Geometry of the selected kernel (means)', '', '| rule | g(RBF->Q) | s_Q | s_Q/s_RBF | ratio r | eff rank |', '|---|---|---|---|---|---|']
    for rule, g in sl[sl.kind.isin(['real', 'bound'])].groupby('rule'):
        L.append(f'| {rule} | {g.g_rbf_to_q.mean():.2f} | {g.s_q.mean():.2f} | {(g.s_q/g.s_rbf).mean():.3f} | '
                 f'{g.ratio.mean():.3f} | {g.eff_rank.mean():.1f} |')
    L += ['', '## Gap closed between random pick and oracle (cell means)', '']
    for rule in ['rule_A', 'rule_B', 'rule_C', 'null_B', 'null_C']:
        gap = (comp[rule] - comp['random_pick']) / (comp['oracle'] - comp['random_pick'])
        L.append(f'- {rule}: mean over cells {gap.mean():.3f} (random_pick = 0, oracle = 1)')
    L += ['', '## Collapse rate (share of runs with no positive prediction or F1 = 0)', '']
    for meth, g in res.groupby('method'):
        L.append(f'- {meth}: {g.collapse.mean():.3f}')
    open(os.path.join(outdir, 'summary.md'), 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute', 'aggregate'])
    ap.add_argument('--index', type=int)
    ap.add_argument('--model')
    ap.add_argument('--q', type=int)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--parts', default=os.path.join(HERE, 'parts'))
    a = ap.parse_args()
    if a.cmd == 'compute':
        if a.index is not None:
            m, q, s = GRID[a.index]
        else:
            m, q, s = a.model, a.q, a.seed
        compute(m, q, s, a.out)
    else:
        ks, sl, res, comp, pst = aggregate(a.parts, HERE)
        summary(HERE, ks, sl, res, comp, pst)
        print(open(os.path.join(HERE, 'summary.md')).read())
