#!/usr/bin/env python
"""
run_entangling.py -- follow-up C4 of issue #60: entangling feature maps (ZZ, hardware-efficient) at q = 64, 128, 256 on GPUs.
Fidelity and projected kernels from a batched matrix-product-state simulation (mps_general.py, checked against the exact simulator),
evaluated like stage 2 (same split, balanced SVC C=1, same classical bar and kernel sets).
Version 2 (the first version reported only the default-threshold F1 and compared the projected kernels with fidelity kernels at three fixed angle scales):
AUC next to F1; the exponential of the fidelity kernel at the median footing, exp(-g (1 - K)) with its median off-diagonal entry at exp(-1) (positive semi-definite; the footing of the median-gamma projected kernel); the fidelity kernel
with its angle scale chosen by CV on a grid that extends the one of follow-up B down to 1/128, and the projected kernel tuned on the same grid times five gamma
multipliers (seeds below EXTRA_BETA_SEEDS); a hybrid set built on the exponential-footing fidelity kernels (HEx);
where the raw fidelities sit relative to float64 resolution. Results of version 1 are not mixed with version 2 (the aggregator refuses parts without AUC).
Version 3 (3 Nov, after an independent review): the Gram is no longer rounded to 8 decimals (that set every off-diagonal of a concentrated Gram to 0); the median power K^t of versions 1 and 2
is replaced by the exponential footing because K^t of a fidelity kernel is not positive semi-definite; every tuned choice (projected kernel gamma, angle scale, RBF width, CV selection rule) is made by
cross-validated AUC, the primary metric, instead of CV-F1.
Tuned kernels (fid_<circuit>_cv, pqk_<circuit>_cvgrid): seeds 0 to 9 were run first with the grid as widened after their edge shares were seen; seeds 10 to 19 were run afterwards with the same final grid (EXTRA_BETA_SEEDS was 10 for the first batch).

  compute    python run_entangling.py compute --model rad-dino --q 128 --seeds 0 --out parts_ent [--gpu]
  aggregate  python run_entangling.py aggregate
Aggregates only (no per-patient values; PhysioNet DUA).
"""
import argparse
import glob
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as s1  # noqa: E402  (stage 1 helpers: scale_pair, cka, cv_f1, combine, pqk_from_bloch, holm, md_table, classical_kernels)
import run_b as RB  # noqa: E402  (eval_full, oof_scores: the same AUC evaluation as follow-up B)
import mps_general as M  # noqa: E402
from qml_exact import data, geometry, stats, svm  # noqa: E402

# (name, circuit, reps, chi, scaling): scaling 'b0.5' / 'b1' = fixed factor on the angles, 'rule' = 1 / sqrt(q / 16)
COMBOS = [('zz2_b0.5', 'zz', 2, 4, 0.5), ('zz2_rule', 'zz', 2, 4, 'rule'), ('hwe2_b1', 'hwe', 2, 4, 1.0), ('hwe2_rule', 'hwe', 2, 4, 'rule'),
          ('hwe3_b1', 'hwe', 3, 8, 1.0), ('hwe3_rule', 'hwe', 3, 8, 'rule')]
CIRCUITS = {'zz2': ('zz', 2, 4), 'hwe2': ('hwe', 2, 4), 'hwe3': ('hwe', 3, 8)}      # name: (circuit, repetitions, bond dimension)
BETA_GRID = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 'rule']   # angle-scale grid: that of follow-up B plus 1/16 down to 1/128 (version 3a stopped at 1/32 and the CV pick of the ZZ circuit sat there in 63 percent of the runs, 100 percent at 256 qubits)
GRID_MULTS = [0.25, 0.5, 1.0, 2.0, 4.0]       # gamma multipliers of the projected kernel on the same grid (median-distance gamma times these; version 3a had 0.5, 1, 2 and the pick sat at an end in 23 to 46 percent of the runs)
EXTRA_BETA_SEEDS = 20                            # the full grid is computed for seeds below this: seeds 0 to 9 first (the grid was widened after their edge shares were seen), seeds 10 to 19 afterwards with the final grid
RULES2 = ['avg', 'cka_select', 'cv_select']
C9 =['rbf_g1/16', 'rbf_g1/2', 'rbf_g0.25', 'rbf_g1', 'rbf_g2', 'rbf_g4', 'linear', 'poly2', 'laplacian']
RBF7 = ['rbf_g1/16', 'rbf_g1/2', 'rbf_g0.25', 'rbf_g1', 'rbf_g2', 'rbf_g4', 'rbf_g16']
CLASSICAL2 = ['linear', 'rbf_scale', 'rbf_cv'] + [f'C9_{r}' for r in RULES2]


def off_stats(K):
    o = K[~np.eye(len(K), dtype=bool)]
    return {'off_mean': float(o.mean()), 'off_std': float(o.std()), 'frac_below_1e-3': float((o < 1e-3).mean())}


def kernels_for(A_tr, A_te, circ, reps, chi, use_gpu, rb, cb):
    T_tr, d1 = M.build(A_tr, circ, reps, chi, use_gpu)
    T_te, d2 = M.build(A_te, circ, reps, chi, use_gpu)
    K_tr = M.fidelity_gram(T_tr, T_tr, rb, cb, symmetric=True)
    K_te = M.fidelity_gram(T_te, T_tr, rb, cb)
    B_tr, B_te = M.bloch(T_tr), M.bloch(T_te)
    out = [K_tr, K_te, B_tr, B_te]
    if use_gpu:
        out = [x.get() for x in out]
    K_tr, K_te, B_tr, B_te = out
    np.fill_diagonal(K_tr, 1.0)       # version 3: no rounding (rounding to 8 decimals set every off-diagonal of a concentrated Gram to 0 and made the fidelity kernels look worse than they are)
    return K_tr, K_te, B_tr, B_te, max(d1, d2), K_tr, K_te


def raw_stats(K):
    """Where the raw off-diagonal fidelities sit relative to float64 resolution (amplitudes carry about 1e-16 absolute error, so squared overlaps below about 1e-30 are numerical noise)."""
    o = np.clip(K[~np.eye(len(K), dtype=bool)], 1e-300, None)
    return {'log10_median_raw': float(np.log10(np.median(o))), 'frac_raw_below_1e-16': float((o < 1e-16).mean()), 'frac_raw_below_1e-30': float((o < 1e-30).mean())}


def exp_footing(K_tr, K_te):
    """exp(-g (1 - K)) with g = 1 / (1 - median off-diagonal of the training Gram): the exponential of the fidelity kernel, which is positive semi-definite (power series in K with
    non-negative coefficients), with its median off-diagonal entry at exp(-1): the footing of the median-distance projected kernel. (K ** t with t < 1 is NOT positive semi-definite.)"""
    off = K_tr[~np.eye(len(K_tr), dtype=bool)]
    med = float(np.clip(np.median(off), 0.0, 1.0 - 1e-12))
    g = 1.0 / (1.0 - med)
    return np.exp(-g * (1.0 - K_tr)), np.exp(-g * (1.0 - K_te)), g


def cv_auc(K_tr, ytr, folds):
    """5-fold cross-validated AUC of the balanced SVC (C = 1) on a precomputed training Gram: the criterion of every tuned choice in this driver."""
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(ytr, RB.oof_scores(K_tr, ytr, folds)))


def run_cell(model, q, seeds, out_dir, use_gpu, rb, cb):
    from sklearn.model_selection import StratifiedKFold
    rows, geo = [], []
    for seed in seeds:
        t0 = time.time()
        X, y, classes, fname = data.load_xy_model(model, seed)
        Ftr, Fte, ytr, yte = data.split_and_prepare(X, y, q, seed)
        del X
        y_pm = np.where(ytr == 1, 1.0, -1.0)
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Ftr, ytr))
        common = {'model': model, 'q': q, 'seed': seed, 'n_train': len(ytr), 'n_test': len(yte), 'train_pos': int(ytr.sum()), 'test_pos': int(yte.sum())}

        def emit(method, Ktr, Kte, detail=None, family=''):
            r = RB.eval_full(Ktr, ytr, Kte, yte, folds, thr=False)       # balanced SVC C = 1: f1 at the default threshold, auc, acc, npp
            rows.append({**common, 'method': method, 'family': family, **r, 'detail': json.dumps(detail) if detail else ''})

        KC = {k: v for k, v in s1.classical_kernels(Ftr, Fte).items() if k in set(C9) | set(RBF7)}
        KQ = {}
        disc_all, RAW, BLOCH = {}, {}, {}
        for name, circ, reps, chi, scl in COMBOS:
            beta = 1.0 / np.sqrt(q / 16.0) if scl == 'rule' else float(scl)
            tt = time.time()
            K_tr, K_te, B_tr, B_te, disc, raw_tr, raw_te = kernels_for(beta * Ftr, beta * Fte, circ, reps, chi, use_gpu, rb, cb)
            disc_all[name] = disc
            RAW[name] = raw_stats(raw_tr)
            BLOCH[name] = (B_tr, B_te)
            KQ['fid_' + name] = s1.scale_pair(K_tr, K_te)
            Mtr, Mte, g_exp = exp_footing(raw_tr, raw_te)          # exp(-g (1 - K)): positive semi-definite, median off-diagonal at exp(-1), the footing of the median-gamma projected kernel
            KQ['fidexp_' + name] = s1.scale_pair(Mtr, Mte)
            Ptr, Pte, gam = s1.pqk_from_bloch(B_tr, B_te, 1.0)
            KQ['pqk_' + name] = s1.scale_pair(Ptr, Pte)
            emit('fid_' + name, *KQ['fid_' + name], detail={'discarded_weight': disc}, family='fidelity')
            emit('fid_' + name + '_exp', *KQ['fidexp_' + name], detail={'g': g_exp, **RAW[name]}, family='fidelity')
            emit('pqk_' + name + '_med', Ptr, Pte, {'gamma': gam}, 'pqk')
            best = None
            for m in s1.PQK_MULTS:
                a_, b_, g_ = s1.pqk_from_bloch(B_tr, B_te, m)
                sc = cv_auc(a_, ytr, folds)
                if best is None or sc > best[0]:
                    best = (sc, m, a_, b_, g_)
            emit('pqk_' + name + '_cv', best[2], best[3], {'mult': best[1], 'gamma': best[4], 'cv_auc': best[0]}, 'pqk')
            print(f'   {model} q={q} seed={seed} {name}: {time.time() - tt:.0f}s (discarded weight {disc:.1e})', flush=True)
        # ---- bandwidth-tuned kernels, per circuit (the control of follow-up B): fidelity kernel with the angle scale chosen by CV-AUC on the training rows from BETA_GRID (`fid_<circuit>_cv`),
        # projected kernel with (angle scale, gamma multiplier) chosen by CV-AUC from BETA_GRID x GRID_MULTS (`pqk_<circuit>_cvgrid`): the same scale grid and a comparable tuning budget for both.
        # Only for seeds below EXTRA_BETA_SEEDS (GPU and CPU time); the combos above already cover two of the scales of each circuit and are reused.
        if seed < EXTRA_BETA_SEEDS:
            rule_b = 1.0 / np.sqrt(q / 16.0)
            have = {(n_.split('_')[0], round(rule_b if s_ == 'rule' else float(s_), 6)): n_ for n_, c_, r_, ch_, s_ in COMBOS}
            for cname, (circ, reps, chi) in CIRCUITS.items():
                cv_f, best_f = {}, None          # fidelity kernel: CV-AUC per angle scale
                cv_p, best_p = {}, None          # projected kernel: CV-AUC per (angle scale, gamma multiplier)
                for bsym in BETA_GRID:
                    bk = round(rule_b if bsym == 'rule' else float(bsym), 6)
                    if bk in cv_f:
                        continue
                    if (cname, bk) in have:
                        Kf = KQ['fid_' + have[(cname, bk)]]
                        Bt = BLOCH[have[(cname, bk)]]
                    else:
                        tt = time.time()
                        K_tr, K_te, B_tr, B_te, _, raw_tr, _ = kernels_for(bk * Ftr, bk * Fte, circ, reps, chi, use_gpu, rb, cb)
                        Kf, Bt = s1.scale_pair(K_tr, K_te), (B_tr, B_te)
                        print(f'   {model} q={q} seed={seed} {cname} beta={bk}: {time.time() - tt:.0f}s (log10 median raw fidelity {raw_stats(raw_tr)["log10_median_raw"]:.1f})', flush=True)
                    cv_f[bk] = cv_auc(Kf[0], ytr, folds)
                    if best_f is None or cv_f[bk] > cv_f[best_f[0]]:
                        best_f = (bk, Kf)
                    for m_ in GRID_MULTS:
                        a_, b_, g_ = s1.pqk_from_bloch(Bt[0], Bt[1], m_)
                        sc_ = cv_auc(a_, ytr, folds)
                        cv_p[(bk, m_)] = sc_
                        if best_p is None or sc_ > cv_p[best_p[0]]:
                            best_p = ((bk, m_), (a_, b_))
                emit('fid_' + cname + '_cv', *best_f[1], detail={'beta': best_f[0], 'cv_auc': {str(k_): v_ for k_, v_ in cv_f.items()}}, family='fidelity')
                emit('pqk_' + cname + '_cvgrid', *best_p[1], detail={'beta': best_p[0][0], 'mult': best_p[0][1], 'cv_auc': {f'{k_[0]}|{k_[1]}': v_ for k_, v_ in cv_p.items()}}, family='pqk')
        cache = {'cka': {}, 'cv': {}}
        for n_, (a, b) in {**KC, **KQ}.items():
            cache['cka'][n_] = s1.cka(a, y_pm)
            cache['cv'][n_] = cv_auc(a, ytr, folds)
        emit('rbf_scale', *KC['rbf_g1'], family='single')
        emit('linear', *KC['linear'], family='single')
        Ktr, Kte, det = s1.combine({n_: KC[n_] for n_ in RBF7}, 'cv_select', ytr, y_pm, folds, cache)
        emit('rbf_cv', Ktr, Kte, det, 'single')
        sets = {'HE': {**{n_: KQ[n_] for n_ in ['fid_zz2_rule', 'fid_hwe2_rule', 'fid_hwe3_rule', 'pqk_zz2_rule', 'pqk_hwe2_rule', 'pqk_hwe3_rule']}, **{n_: KC[n_] for n_ in ['rbf_g0.25', 'rbf_g1', 'rbf_g4']}},
                'HEx': {**{n_: KQ[n_] for n_ in ['fidexp_zz2_rule', 'fidexp_hwe2_rule', 'fidexp_hwe3_rule', 'pqk_zz2_rule', 'pqk_hwe2_rule', 'pqk_hwe3_rule']}, **{n_: KC[n_] for n_ in ['rbf_g0.25', 'rbf_g1', 'rbf_g4']}},
                'C9': {n_: KC[n_] for n_ in C9}}
        assert len(sets['HE']) == 9 and len(sets['HEx']) == 9 and len(sets['C9']) == 9
        for sname, kset in sets.items():
            for rule in RULES2:
                Ktr, Kte, det = s1.combine(kset, rule, ytr, y_pm, folds, cache)
                emit(f'{sname}_{rule}', Ktr, Kte, det, 'set')
        lam = s1.LAMBDA_REL * len(ytr)
        wR, VR = geometry.eigh_trace_normalised(KC['rbf_g1'][0])
        for nm in [k for k in KQ] + ['rbf_g1']:
            K = (KQ[nm] if nm in KQ else KC[nm])[0]
            r = {**common, 'kernel': nm, **off_stats(K), **(RAW.get(nm[4:], {}) if nm.startswith('fid_') else {}), 'eff_rank': geometry.eff_rank(K), 'cka': s1.cka(K, y_pm)}
            if nm != 'rbf_g1':
                wK, VK = geometry.eigh_trace_normalised(K)
                r['g_rbf_to_k'] = geometry.geometric_difference(wR, VR, wK, VK, lam)
                r['g_k_to_rbf'] = geometry.geometric_difference(wK, VK, wR, VR, lam)
            geo.append(r)
        res = {x['method']: x['auc'] for x in rows if x['seed'] == seed and x['q'] == q}
        keys = ['fid_zz2_rule', 'fid_zz2_rule_exp', 'pqk_zz2_rule_med', 'fid_hwe3_rule', 'fid_hwe3_rule_exp', 'pqk_hwe3_rule_med', 'rbf_scale', 'rbf_cv', 'HE_avg', 'HEx_avg', 'C9_avg']
        print(f'{model} q={q} seed={seed} AUC | ' + ' '.join(f'{k}={res[k]:.3f}' for k in keys) + f' | {time.time() - t0:.0f}s', flush=True)
        os.makedirs(out_dir, exist_ok=True)
        tag = f'{model}_q{q}_s{seed}'
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, f'res_{tag}.csv'), index=False)
        pd.DataFrame(geo).to_csv(os.path.join(out_dir, f'geo_{tag}.csv'), index=False)
        rows, geo = [], []


def _signflip(d):
    """Exact paired sign-flip p (two-sided) on the mean of d over all 2**m sign assignments, in chunks."""
    d = np.asarray(d, float)
    m = len(d)
    if m < 2 or np.allclose(d, 0):
        return 1.0
    obs, hits = abs(d.mean()), 0
    for st in range(0, 2 ** m, 2 ** 17):
        idx = np.arange(st, min(st + 2 ** 17, 2 ** m))
        sg = (((idx[:, None] >> np.arange(m)) & 1) * 2 - 1).astype(np.int8)
        hits += int((np.abs((sg * d).mean(axis=1)) >= obs - 1e-15).sum())
    return hits / 2 ** m


def _ci90(d, rng):
    d = np.asarray(d, float)
    b = d[rng.randint(0, len(d), size=(5000, len(d)))].mean(axis=1)
    return float(np.percentile(b, 5)), float(np.percentile(b, 95))


def _holm(ps):
    ps = np.asarray(ps, float)
    adj, run = np.empty(len(ps)), 0.0
    for rank, i in enumerate(np.argsort(ps)):
        run = max(run, (len(ps) - rank) * ps[i]); adj[i] = min(run, 1.0)
    return adj


def _contrast_pairs(m):
    """(label, comparator) pairs for method m."""
    out = []
    if m.startswith('pqk_') and m.endswith('_med'):
        base = m[4:-4]
        out += [('fidelity, exponential at the median footing (same footing)', f'fid_{base}_exp'), ('fidelity, as run', f'fid_{base}'), ('fidelity, bandwidth tuned by CV', f'fid_{base.split("_")[0]}_cv'), ('tuned RBF', 'rbf_cv')]
    elif m.startswith('pqk_') and m.endswith('_cv'):
        base = m[4:-3]
        out += [('own projected kernel, median gamma', f'pqk_{base}_med'), ('fidelity, exponential at the median footing', f'fid_{base}_exp'), ('fidelity, bandwidth tuned by CV', f'fid_{base.split("_")[0]}_cv'), ('tuned RBF', 'rbf_cv')]
    elif m.startswith('pqk_') and m.endswith('_cvgrid'):                   # pqk_zz2_cvgrid etc.: scale and gamma chosen by CV on the full grid (seeds below EXTRA_BETA_SEEDS)
        out += [('fidelity, bandwidth tuned by CV', f'fid_{m[4:-7]}_cv'), ('tuned RBF', 'rbf_cv')]
    elif m.startswith('fid_') and m.endswith('_exp'):
        out += [('tuned RBF', 'rbf_cv')]
    elif m.startswith('fid_') and m.endswith('_cv'):                       # fid_zz2_cv, fid_hwe2_cv, fid_hwe3_cv: scale chosen by CV (seeds below EXTRA_BETA_SEEDS)
        out += [('tuned RBF', 'rbf_cv')]
    elif m.startswith(('HE_', 'HEx_')):
        out += [('same rule on the classical set C9', 'C9_' + m.split('_', 1)[1])]
    return out


def aggregate(parts_dir, out_dir):
    res = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(parts_dir, 'res_*.csv')))], ignore_index=True)
    geo = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(parts_dir, 'geo_*.csv')))], ignore_index=True)
    assert 'auc' in res.columns and not res.auc.isna().any(), 'some parts were written by the first version of the driver (no AUC): move them away and recompute'
    assert not res.duplicated(['model', 'q', 'seed', 'method']).any(), 'duplicate (model, q, seed, method) rows'
    res.to_csv(os.path.join(out_dir, 'ent_all_results.csv'), index=False)
    rng = np.random.RandomState(13)
    rows = []
    # per cell (model, q) and pooled over the q cells of a model (per-seed mean of the paired differences)
    cells = {(model, q): g for (model, q), g in res.groupby(['model', 'q'])}
    for metric in ('auc', 'f1'):
        per_seed = {}                                   # (model, a, label, b) -> {seed: [deltas over q]}
        for (model, q), g in cells.items():
            piv = g.pivot(index='seed', columns='method', values=metric).sort_index()
            means = piv.mean()
            bar = max(CLASSICAL2, key=lambda m: means[m])          # best classical method of the cell on this metric, picked on test means: favours the classical side
            for m in [c for c in piv.columns if c.startswith(('fid_', 'pqk_', 'HE_', 'HEx_'))]:
                for label, b in [('best classical (post hoc)', bar)] + _contrast_pairs(m):
                    if b not in piv.columns or b == m:
                        continue
                    d = (piv[m] - piv[b]).dropna()
                    key = (model, m, label, 'bar of each cell' if label.startswith('best classical') else b)
                    for s_, v in d.items():
                        per_seed.setdefault(key, {}).setdefault(s_, []).append(v)
                    if len(d) >= 3:
                        lo, hi = _ci90(d.values, rng)
                        rows.append(dict(metric=metric, model=model, q=str(q), method=m, vs=label, vs_method=b, n_seeds=len(d), mean_method=float(piv[m].mean()), mean_vs=float(piv[b].mean()),
                                         mean_delta=float(d.mean()), lo90=lo, hi90=hi, wins=int((d > 0).sum()), p=_signflip(d.values)))
        for (model, m, label, b), by_seed in per_seed.items():
            d = np.array([np.mean(v) for _, v in sorted(by_seed.items())])
            if len(d) < 3:
                continue
            lo, hi = _ci90(d, rng)
            rows.append(dict(metric=metric, model=model, q='pooled', method=m, vs=label, vs_method=b, n_seeds=len(d), mean_method=float('nan'), mean_vs=float('nan'),
                             mean_delta=float(d.mean()), lo90=lo, hi90=hi, wins=int((d > 0).sum()), p=_signflip(d)))
    comp = pd.DataFrame(rows)
    for metric in ('auc', 'f1'):
        for q_kind in ('pooled', 'cell'):
            idx = comp.index[(comp.metric == metric) & ((comp.q == 'pooled') if q_kind == 'pooled' else (comp.q != 'pooled'))]
            comp.loc[idx, 'p_holm'] = _holm(comp.loc[idx, 'p'].values)
    comp.to_csv(os.path.join(out_dir, 'ent_comparison.csv'), index=False)

    L = ['# Entangling feature maps at q = 64, 128, 256 (issue #60, follow-up C4)', '',
         'Fidelity and projected kernels of the ZZ (2 repetitions, linear entanglement) and hardware-efficient (2 and 3 repetitions, open CZ chain) maps by a batched matrix-product-state simulation on GPUs '
         '(bond dimension 4 or 8; the discarded weight is stored per run). Balanced SVC, C = 1. The Gram is not rounded. `fid_*_exp` is exp(-g (1 - K)) of the fidelity kernel with g chosen so that its median off-diagonal entry is exp(-1) (positive semi-definite), '
         'the footing of the median-distance projected kernel. Tuned choices (`fid_<circuit>_cv`: angle scale; `pqk_*_cv`, `pqk_<circuit>_cvgrid`: gamma and angle scale; `rbf_cv`: width; the CV selection rules) are made by cross-validated AUC. `HEx` is the hybrid set with the exponential-footing fidelity kernels, `HE` the one with the fidelity kernels as run, '
         '`C9` the classical set of nine kernels. Contrasts: mean paired difference over seeds, 90 percent bootstrap interval, wins, exact paired sign-flip p (smallest possible 2 / 2^seeds); p_holm is Holm over ALL pooled contrasts of that metric (the full list, with the per-cell contrasts, is in `ent_comparison.csv`).', '']
    gcols = [c for c in ['off_mean', 'off_std', 'frac_below_1e-3', 'log10_median_raw', 'frac_raw_below_1e-16', 'frac_raw_below_1e-30', 'eff_rank', 'cka', 'g_rbf_to_k', 'g_k_to_rbf'] if c in geo.columns]
    gm = geo.groupby(['model', 'q', 'kernel'])[gcols].mean().round(4).reset_index()
    L += ['## Concentration and geometry of the training Gram (mean over seeds; raw = unrounded fidelity)', '', s1.md_table(list(gm.columns), [[str(x) for x in r] for r in gm.values.tolist()]), '']
    ed = res[res.method.isin(['fid_zz2_cv', 'fid_hwe2_cv', 'fid_hwe3_cv'])].copy()
    if len(ed):
        smallest = min(float(b_) for b_ in BETA_GRID if b_ != 'rule')
        ed['beta'] = ed.detail.map(lambda s_: float(json.loads(s_)['beta']))
        ed['at_smallest'] = ed.beta <= smallest + 1e-9
        tb = ed.groupby(['method', 'model', 'q']).agg(runs=('seed', 'count'), share_at_smallest_scale=('at_smallest', 'mean'), median_scale=('beta', 'median')).round(3).reset_index()
        L += [f'## Where the CV pick of the fidelity angle scale sits (smallest scale of the grid: {smallest}); a pick at the edge means the tuned kernel is a lower bound on what tuning can reach', '',
              s1.md_table(list(tb.columns), [[str(x) for x in r] for r in tb.values.tolist()]), '']
    key_vs = ['fidelity, exponential at the median footing (same footing)', 'fidelity, bandwidth tuned by CV', 'tuned RBF', 'same rule on the classical set C9', 'best classical (post hoc)']
    for metric, name in (('auc', 'AUC'), ('f1', 'F1 at the default threshold')):
        sub = comp[(comp.metric == metric) & (comp.q == 'pooled') & comp.vs.isin(key_vs)].copy()
        L += [f'## Key contrasts on {name}, pooled over q = 64, 128, 256 (per-seed mean of the three cells)', '']
        t = sub.sort_values(['vs', 'model', 'method'])
        L += [s1.md_table(['method', 'minus', 'encoder', 'seeds', 'mean delta', '90% CI', 'wins', 'p', 'p_holm'],
                          [[r.method, r.vs_method, r.model, str(r.n_seeds), f'{r.mean_delta:+.4f}', f'[{r.lo90:+.4f}, {r.hi90:+.4f}]', f'{r.wins}/{r.n_seeds}', f'{r.p:.4f}', f'{r.p_holm:.4f}'] for _, r in t.iterrows()]), '']
    for (model, q), g in cells.items():
        pa, pf = g.pivot(index='seed', columns='method', values='auc'), g.pivot(index='seed', columns='method', values='f1')
        ma = pa.mean().sort_values(ascending=False)
        L += [f'## {model}, q = {q} ({pa.shape[0]} seeds)', '']
        L += [s1.md_table(['method', 'mean AUC', 'mean F1'], [[m, f'{ma[m]:.3f}', f'{pf[m].mean():.3f}'] for m in ma.index]), '']
    open(os.path.join(out_dir, 'ent_summary.md'), 'w').write('\n'.join(L))
    print('wrote ent_all_results.csv, ent_comparison.csv, ent_summary.md;', len(res), 'rows,', res.seed.nunique(), 'seeds')


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['compute', 'aggregate'])
    ap.add_argument('--model', default='rad-dino')
    ap.add_argument('--q', type=int, default=128)
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--gpu', action='store_true')
    ap.add_argument('--rb', type=int, default=256)
    ap.add_argument('--cb', type=int, default=256)
    ap.add_argument('--out', default=os.path.join(HERE, 'parts_ent'))
    a = ap.parse_args()
    if a.cmd == 'compute':
        sd = a.seeds.split('-')
        run_cell(a.model, a.q, list(range(int(sd[0]), int(sd[-1]) + 1)), a.out, a.gpu, a.rb, a.cb)
    else:
        aggregate(a.out, HERE)
