#!/usr/bin/env python
"""
flq_aggregate.py -- results/2026-11_favourable_regime_large_q: tables, tests and the outcome of RUNBOOK.md.

  python flq_aggregate.py [--root /orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/qtn_large_q/prod] [--out .] [--partial]
  python flq_aggregate.py --smoke      (the reproduction tables of the smoke test and the gates only)

Reads the part files of this run (one JSON of aggregates per unit and arm, outside git) and tracked aggregates,
read only, of the stored folders (the combined table of results/2026-11_favourable_regime_svm_converged and the
geometry columns of results/2026-11_favourable_regime).  Writes the tracked CSV files of this folder and
decision.json.  No per-row data is read or written.  No git.
"""
import os
import sys

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import glob  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
FV = os.path.join(RES, '2026-11_favourable_regime')
WG = os.path.join(RES, '2026-11_favourable_regime_widegrid')
CMP = os.path.join(RES, '2026-11_favourable_regime_comparators')
MLP = os.path.join(RES, '2026-11_favourable_regime_comparators_mlp')
SVCD = os.path.join(RES, '2026-11_favourable_regime_svm_converged')
SCR = os.path.join(os.path.dirname(RES), 'work', 'qtn_large_q')     # working folder of this run, inside the clone, not tracked
MODELS = ['medsiglip-448-v2', 'rad-dino']
VARIANT = 'bsp_r2'
Q_STORED, Q_NEW = [4, 6, 8, 11, 16], [20, 24, 28, 32]
Q_HEAD = [20, 24]                               # the qubit counts the headline outcome is read on
SEEDSETS = {'s0-9': range(0, 10), 's10-19': range(10, 20), 's0-19': range(0, 20)}
FAMILY, ALPHA, RATIO_MIN, TIE_TOL = 12, 0.05, 0.5, 1e-12
EDGE_MAX, EXT_STAGES = 0.10, 3
CONC_MEAN, CONC_FRAC = 0.01, 0.5                # the kernel is called concentrated below / above these
KEYS = ['model', 'variant', 'q', 'seed']
ARMS = ['svm', 'qx', 'wg2x', 'orig', 'cmp_pca', 'cmp_full', 'mlp_full', 'mlp_pca']
# the 19 candidates of the combined table, in its order (first maximum of the CV accuracy): name, arm, prefix in the arm
POOL = [('pca:logreg', 'wg2x', 'k4_pca_logreg'), ('pca:svm_rbf', 'svm', 'rbf_cap'), ('pca:rf', 'orig', 'pca_rf'), ('pca:hgb', 'orig', 'pca_hgb'),
        ('pca:mlp', 'orig', 'pca_mlp'), ('full:logreg', 'wg2x', 'k4_full_logreg'), ('full:svm_rbf', 'wg2x', 'k4_full_rbf'), ('full:rf', 'orig', 'full_rf'),
        ('full:hgb', 'orig', 'full_hgb'), ('full:mlp', 'orig', 'full_mlp'),
        ('pca:krr_rbf', 'cmp_pca', 'krr_rbf'), ('pca:mlp_retuned', 'cmp_pca', 'pca_mlp_rt'), ('pca:hgb_retuned', 'cmp_pca', 'pca_hgb_rt'),
        ('full:mlp_retuned', 'cmp_full', 'full_mlp_rt'), ('full:hgb_retuned', 'cmp_full', 'full_hgb_rt'),
        ('pca:mlp_widest_stage', 'mlp_pca', 'mlp_pca'), ('full:mlp_widest_stage', 'mlp_full', 'mlp_full'),
        ('pca:svm_rbf_no_cap', 'svm', 'rbf_A'), ('pca:svm_linear_no_cap', 'svm', 'lin_A')]
# the same candidates in the tracked tables of the stored folders (columns <prefix>_cv_acc, <prefix>_acc)
STORED = {'pca:logreg': ('cmp', 'k5_pca_logreg'), 'pca:svm_rbf': ('cmp', 'k5_rbf'), 'pca:rf': ('cmp', 'stored_pca_rf'), 'pca:hgb': ('cmp', 'stored_pca_hgb'),
          'pca:mlp': ('cmp', 'stored_pca_mlp'), 'full:logreg': ('cmp', 'k5_full_logreg'), 'full:svm_rbf': ('cmp', 'k5_full_rbf'),
          'full:rf': ('cmp', 'stored_full_rf'), 'full:hgb': ('cmp', 'stored_full_hgb'), 'full:mlp': ('cmp', 'stored_full_mlp'),
          'pca:krr_rbf': ('cmp', 'krr_rbf'), 'pca:mlp_retuned': ('cmp', 'pca_mlp_rt'), 'pca:hgb_retuned': ('cmp', 'pca_hgb_rt'),
          'full:mlp_retuned': ('cmp', 'full_mlp_rt'), 'full:hgb_retuned': ('cmp', 'full_hgb_rt'),
          'pca:mlp_widest_stage': ('mlp', 's3_pca'), 'full:mlp_widest_stage': ('mlp', 's3_full'),
          'pca:svm_rbf_no_cap': ('svc', 'rbf_A'), 'pca:svm_linear_no_cap': ('svc', 'lin_A'),
          'quantum SVM, no cap': ('svc', 'q_A'), 'pca:svm_rbf, cap of the stored run, fitted again': ('svc', 'rbf_cap')}
ORDER = ['GROWS', 'PERSISTS', 'SHRINKS', 'NO LEAD', 'REVERSED']
WORDS = {'GROWS': 'the lead keeps growing beyond 16 qubits', 'PERSISTS': 'the lead persists without growing',
         'SHRINKS': 'the lead shrinks but stays above zero', 'NO LEAD': 'no lead', 'REVERSED': 'the lead is reversed'}


def slug(name):
    return 'c_' + name.replace(':', '_')


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wga = _load('wg_aggregate', os.path.join(WG, 'wg_aggregate.py'))     # the paired sign-flip test of the stored runs


def paired(a, b):
    """The stored test (wg_aggregate.paired: exact two-sided sign-flip test on the mean difference) with the counts
    of seeds ahead, tied and behind taken with the tolerance of the stored combined table."""
    r = wga.paired(a, b)
    d = np.asarray(a, float) - np.asarray(b, float)
    r.update({'wins': int((d > TIE_TOL).sum()), 'ties': int((np.abs(d) <= TIE_TOL).sum()), 'losses': int((d < -TIE_TOL).sum())})
    return r


def reading(delta, p_adj):
    return 'ahead' if (delta > 0 and p_adj < ALPHA) else 'behind' if (delta < 0 and p_adj < ALPHA) else 'tie'


def read_json(path):
    with open(path) as f:
        return json.load(f)


def unit_name(model, q, seed):
    return f'{model}_{VARIANT}_q{q}_s{seed}'


# ----------------------------------------------------------------------------- one row per unit
def load_units(root, qs, need_arms=ARMS):
    rows, missing = [], []
    for q in qs:
        for seed in range(20):
            for model in MODELS:
                name = unit_name(model, q, seed)
                bp = os.path.join(root, 'parts', 'build', name + '.json')
                if not os.path.exists(bp):
                    missing.append((name, 'build'))
                    continue
                b = read_json(bp)
                row = {'model': model, 'variant': VARIANT, 'q': q, 'seed': seed}
                row.update({k: b.get(k) for k in [
                    'n_train', 'n_test', 'pos_frac_train', 'pos_frac_test', 'degenerate', 'kernel_method', 'sv_device', 'backend', 'host_build',
                    'cpu_model_build', 'gpu_build', 'kernel_checks_largest', 'kernel_checks_within_tolerance', 'mps_chi', 'mps_discarded_weight_max',
                    'check_max_abs_mps_vs_circuit_tensor_network', 'check_max_abs_state_vector_vs_mps', 'check_max_abs_state_vector_vs_circuit_tensor_network',
                    'check_n_rounded_entries_differ_state_vector_vs_mps', 'check_n_rounded_entries_differ_mps_vs_circuit_tensor_network',
                    'sv_block_rows', 'sv_states_generated', 'sv_sec', 'sv_sample_rows', 'sv_sample_pairs', 'sv_sample_device',
                    'check_max_abs_state_vector_sample_vs_mps', 'check_n_rounded_entries_differ_state_vector_sample_vs_mps', 'offdiag_mean', 'offdiag_sd', 'offdiag_frac_lt_1e-3', 'offdiag_frac_lt_1e-2',
                    'offdiag_frac_rounded_to_zero', 'offdiag_unrounded_mean', 'offdiag_unrounded_sd', 'offdiag_unrounded_median', 'offdiag_unrounded_min',
                    'offdiag_unrounded_max', 'eff_rank', 'g_rbf_to_q', 'g_centred_rbf_to_q_union', 'min_eig_train_gram', 'rbf_gamma_scale']})
                row['build_sec'] = b.get('sec')
                sp = os.path.join(root, 'parts', 'svcheck', name + '.json')      # full state-vector kernel of a unit built with the matrix product state
                sv = read_json(sp) if os.path.exists(sp) else {}
                for k in ['svcheck_device', 'svcheck_max_abs_state_vector_vs_mps', 'svcheck_n_rounded_entries_differ_from_the_kernel_of_the_fits',
                          'svcheck_max_abs_rounded_vs_the_kernel_of_the_fits', 'svcheck_label_rows_differ', 'svcheck_within_tolerance']:
                    row[k] = sv.get(k)
                row['complete'] = 1
                if b.get('degenerate'):
                    row['complete'] = 0
                    rows.append(row)
                    continue
                arms = {}
                for arm in need_arms:
                    ap = os.path.join(root, 'parts', 'arms', f'{name}__{arm}.json')
                    if os.path.exists(ap):
                        arms[arm] = read_json(ap)
                    else:
                        missing.append((name, arm))
                        row['complete'] = 0
                for arm, d in arms.items():
                    row[f'{arm}_host'], row[f'{arm}_cpu_model'], row[f'{arm}_sec'], row[f'{arm}_n_cpus'] = d.get('host'), d.get('cpu_model'), d.get('sec'), d.get('n_cpus')
                if 'svm' in arms:
                    s = arms['svm']
                    for arm in ['q', 'rbf', 'lin']:
                        for k in ['n_cand', 'n_cv_fits', 'cap_n_cv_hit', 'cap_C', 'cap_gamma', 'cap_cv_acc', 'cap_acc', 'cap_pick_hit_cap', 'nocap_n_cv_ended',
                                  'nocap_n_cv_not_ended', 'nocap_max_iter_ended', 'nocap_max_sec_ended', 'nohit_n', 'nohit_max_absdiff_acc',
                                  'nohit_n_iterations_differ', 'A_C', 'A_gamma', 'A_cv_acc', 'A_acc', 'A_bacc', 'A_auc', 'A_same_pick_as_cap',
                                  'A_refit_ended_without_cap', 'A_pick_cv_fits_not_ended', 'A_C_lo', 'A_C_hi', 'B_same_pick_as_A', 'B_acc', 'A_cv_by_C']:
                            row[f'{arm}_{k}'] = s.get(f'{arm}_{k}')
                    for k in ['rbf_A_gamma_value', 'rbf_A_gamma_lo', 'rbf_A_gamma_hi']:
                        row[k] = s.get(k)
                if 'qx' in arms:
                    for k in ['qx_C', 'qx_cv_acc', 'qx_acc', 'qx_n_fits_not_ended_within_limit']:
                        row[k] = arms['qx'].get(k)
                for fs in ['pca', 'full']:
                    if f'mlp_{fs}' in arms:
                        d = arms[f'mlp_{fs}']
                        for k in ['alpha', 'net', 'lr', 'pat', 'pick_stage', 'refit_epochs', 'refit_at_limit', 'n_points', 'cv_fits_at_limit', 'n_cv_fits_failed']:
                            row[f'mlp_{fs}_{k}'] = d.get(f'mlp_{fs}_{k}')
                for name_, arm, pre in POOL:
                    if arm in arms:
                        row[slug(name_) + '_cv_acc'] = arms[arm].get(pre + '_cv_acc')
                        row[slug(name_) + '_acc'] = arms[arm].get(pre + '_acc')
                rows.append(row)
    return pd.DataFrame(rows), missing


def pick_best(df):
    """The best classical model of the fully enlarged set: first maximum of the CV accuracy in the stored order."""
    cv = np.column_stack([df[slug(n) + '_cv_acc'].to_numpy(float) for n, _, _ in POOL])
    acc = np.column_stack([df[slug(n) + '_acc'].to_numpy(float) for n, _, _ in POOL])
    assert not np.isnan(cv).any() and not np.isnan(acc).any(), 'a candidate is missing in a complete unit'
    i = np.argmax(cv, axis=1)
    df['best_all_pick'] = [POOL[j][0] for j in i]
    df['best_all_cv_acc'] = cv[np.arange(len(df)), i]
    df['best_all_acc'] = acc[np.arange(len(df)), i]
    df['lead_best'] = df.q_A_acc.astype(float) - df.best_all_acc
    df['lead_rbf'] = df.q_A_acc.astype(float) - df.rbf_A_acc.astype(float)
    return df


def contrast_rows(df, qcol, ccol, comparator, source):
    out = []
    for (m, q), g in df.groupby(['model', 'q']):
        for ss, seeds in SEEDSETS.items():
            s = g[g.seed.isin(list(seeds))].sort_values('seed')
            if len(s) == 0:
                continue
            r = paired(s[qcol].to_numpy(float), s[ccol].to_numpy(float))
            p_adj = float(min(1.0, FAMILY * r['p_two_sided']))
            out.append({'model': m, 'q': int(q), 'seedset': ss, 'comparator': comparator, 'source': source, 'n_seeds': r['n_seeds'],
                        'mean_quantum': r['mean_quantum'], 'mean_comparator': r['mean_comparator'], 'lead': r['delta_mean'], 'lead_sd': r['delta_sd'],
                        'seeds_ahead': r['wins'], 'seeds_tied': r['ties'], 'seeds_behind': r['losses'], 'p_two_sided': r['p_two_sided'],
                        'p_adjusted': p_adj, 'reading': reading(r['delta_mean'], p_adj)})
    return out


def category(c0, c1, call, ref0, ref1, refall):
    """The outcome of RUNBOOK section 6 for one encoder and one qubit count.  c0, c1, call: rows of the series for
    seeds 0 to 9, 10 to 19 and 0 to 19; ref*: the stored lead at 16 qubits in the same seed sets."""
    ahead = (c0['reading'] == 'ahead' and c1['reading'] == 'ahead')
    if ahead and c0['lead'] > ref0 and c1['lead'] > ref1:
        return 'GROWS'
    if ahead and call['lead'] >= RATIO_MIN * refall:
        return 'PERSISTS'
    if c0['lead'] > 0 and c1['lead'] > 0:
        return 'SHRINKS'
    if c0['reading'] == 'behind' and c1['lead'] < 0:
        return 'REVERSED'
    return 'NO LEAD'


def stage_pick(Cs, cv, lo, hi):
    """First maximum of the CV accuracy over the ladder values between 10^lo and 10^hi (C ascending)."""
    idx = [i for i, C in enumerate(Cs) if 10.0 ** lo * (1 - 1e-9) <= C <= 10.0 ** hi * (1 + 1e-9)]
    return idx[int(np.argmax([cv[i] for i in idx]))]


def extension(df):
    """The widening rule of the quantum C grid (RUNBOOK section 5.4), per qubit count over the units of both
    encoders: an end of the grid selected in more than 10 percent of the units is moved out by two decades, at
    most three times.  Returns the table of stages and, per unit, the pick and test accuracy at the last stage."""
    stages, final = [], {}
    for q, g in df.groupby('q'):
        lo, hi = -6, 8
        Cs = [float(x) for x in g.qx_C.iloc[0].split(';')]
        cvs = {i: [float(x) for x in r.qx_cv_acc.split(';')] for i, r in g.iterrows()}
        accs = {i: [float(x) for x in r.qx_acc.split(';')] for i, r in g.iterrows()}
        for st in range(EXT_STAGES + 1):
            picks = {i: stage_pick(Cs, cvs[i], lo, hi) for i in g.index}
            s_lo = float(np.mean([Cs[p] <= 10.0 ** lo * (1 + 1e-9) for p in picks.values()]))
            s_hi = float(np.mean([Cs[p] >= 10.0 ** hi * (1 - 1e-9) for p in picks.values()]))
            hit_lo, hit_hi = s_lo > EDGE_MAX, s_hi > EDGE_MAX
            last = (not (hit_lo or hit_hi)) or st == EXT_STAGES
            stages.append({'q': int(q), 'stage': st, 'n_units': int(len(g)), 'C_lowest': 10.0 ** lo, 'C_highest': 10.0 ** hi, 'share_at_lower_end': s_lo,
                           'share_at_upper_end': s_hi, 'lower_end_hit': int(hit_lo), 'upper_end_hit': int(hit_hi), 'stage_read': int(last)})
            if last:
                for i in g.index:
                    final[i] = (st, Cs[picks[i]], cvs[i][picks[i]], accs[i][picks[i]])
                break
            lo, hi = (lo - 2 if hit_lo else lo), (hi + 2 if hit_hi else hi)
    df['qext_stage'] = [final[i][0] for i in df.index]
    df['qext_C'] = [final[i][1] for i in df.index]
    df['qext_cv_acc'] = [final[i][2] for i in df.index]
    df['qext_acc'] = [final[i][3] for i in df.index]
    # stage 0 of the ladder is the stored grid: its pick must be the pick of the arm with the stored grid
    same = []
    for _, r in df.iterrows():
        Cs = [float(x) for x in r.qx_C.split(';')]
        cv = [float(x) for x in r.qx_cv_acc.split(';')]
        same.append(int(np.isclose(Cs[stage_pick(Cs, cv, -6, 8)], float(r.q_A_C), rtol=1e-9)))
    df['qext_stage0_same_pick'] = same
    return pd.DataFrame(stages), df


# ----------------------------------------------------------------------------- stored references
def stored_tables():
    comb = pd.read_csv(os.path.join(SVCD, 'combined_per_seed.csv'), float_precision='round_trip')
    svc = pd.read_csv(os.path.join(SVCD, 'per_seed.csv'), float_precision='round_trip')
    st = comb.merge(svc[KEYS + ['rbf_A_acc']], on=KEYS, validate='one_to_one')
    assert len(st) == 200
    # the stored combined table by qubit count must come out again from its per-unit file
    byq = pd.read_csv(os.path.join(SVCD, 'combined_by_q.csv'), float_precision='round_trip')
    chk = st.assign(d=st.q_A_acc - st.best_all_acc).groupby(['model', 'q']).d.mean().reset_index()
    chk = chk.merge(byq[['model', 'q', 'lead_over_the_best_classical_model']], on=['model', 'q'])
    assert len(chk) == 10 and np.allclose(chk.d, chk.lead_over_the_best_classical_model, atol=1e-12, rtol=0), 'stored combined table not reproduced'
    return st


def stored_geometry():
    fv = pd.read_csv(os.path.join(FV, 'per_seed.csv'), usecols=['model', 'variant', 'q', 'seed', 'label', 'offdiag_mean', 'offdiag_frac_lt_1e-3', 'eff_rank'])
    fv = fv[(fv.variant == VARIANT) & (fv.label == 'huang')]
    return fv.groupby(['model', 'q'])[['offdiag_mean', 'offdiag_frac_lt_1e-3', 'eff_rank']].mean().reset_index().rename(
        columns={'offdiag_mean': 'stored_offdiag_mean', 'offdiag_frac_lt_1e-3': 'stored_offdiag_frac_lt_1e-3', 'eff_rank': 'stored_eff_rank'})


# ----------------------------------------------------------------------------- gates and smoke test
def gates_table(out):
    rows = []
    for f in sorted(glob.glob(os.path.join(SCR, 'gate', '*.json'))):
        d = read_json(f)
        base = {'gate': {'exact': 'matrix product state against exact state vectors', 'bond': 'convergence in the bond dimension',
                         'sv28': 'extra: exact state vectors at 28 qubits'}[d['gate']] + (', full kernel of the unit' if d.get('full_kernel') else ', sample of pairs'),
                'model': d['model'], 'q': d['q'], 'seed': d['seed'], 'host': d.get('host'), 'cpu_model': d.get('cpu_model'), 'passed': d.get('passed')}
        for k, v in d.items():
            if k.startswith(('sample_', 'full_', 'discarded_', 'control_', 'exact_by', 'n_pairs', 'n_rows', 'tolerance')):
                rows.append({**base, 'quantity': k, 'value': v})
    for f in sorted(glob.glob(os.path.join(SCR, 'smoke', 'parts', 'build', '*.json'))):
        d = read_json(f)
        base = {'gate': 'new kernel code against the stored kernel code on the same node (stored unit)', 'model': d['model'], 'q': d['q'], 'seed': d['seed'],
                'host': d.get('host'), 'cpu_model': d.get('cpu_model'), 'passed': d.get('kernel_checks_within_tolerance')}
        for k, v in d.items():
            if k.startswith(('gate_', 'check_', 'kernel_method', 'sv_device', 'mps_discarded', 'tol_kernel', 'stored_svm_run_host_build')):
                rows.append({**base, 'quantity': k, 'value': v})
    g = pd.DataFrame(rows)
    g.to_csv(os.path.join(out, 'gates.csv'), index=False)
    return g


def smoke_tables(out):
    root = os.path.join(SCR, 'smoke')
    df, missing = load_units(root, [16])
    df = df[df.n_train.notna()]
    if len(df) == 0:
        return None
    cmp_ = pd.read_csv(os.path.join(CMP, 'per_seed.csv'), float_precision='round_trip')
    mlp = pd.read_csv(os.path.join(MLP, 'per_seed.csv'), float_precision='round_trip')
    svc = pd.read_csv(os.path.join(SVCD, 'per_seed.csv'), float_precision='round_trip')
    comb = pd.read_csv(os.path.join(SVCD, 'combined_per_seed.csv'), float_precision='round_trip')
    src = {'cmp': cmp_, 'mlp': mlp, 'svc': svc}
    rows = []
    for _, r in df.iterrows():
        key = (lambda t: t[(t.model == r.model) & (t.q == r.q) & (t.seed == r.seed)].iloc[0])
        mine = {n: (r.get(slug(n) + '_cv_acc'), r.get(slug(n) + '_acc')) for n, _, _ in POOL}
        mine['quantum SVM, no cap'] = (r.get('q_A_cv_acc'), r.get('q_A_acc'))
        mine['pca:svm_rbf, cap of the stored run, fitted again'] = (r.get('rbf_cap_cv_acc'), r.get('rbf_cap_acc'))
        for n, (cv, acc) in mine.items():
            if cv is None or (isinstance(cv, float) and np.isnan(cv)):
                continue
            tab, pre = STORED[n]
            s = key(src[tab])
            rows.append({'model': r.model, 'q': int(r.q), 'seed': int(r.seed), 'candidate': n, 'stored_table': {'cmp': 'comparators', 'mlp': 'comparators_mlp', 'svc': 'svm_converged'}[tab],
                         'stored_cv_acc': float(s[pre + '_cv_acc']), 'cv_acc': float(cv), 'absdiff_cv_acc': abs(float(cv) - float(s[pre + '_cv_acc'])),
                         'stored_test_acc': float(s[pre + '_acc']), 'test_acc': float(acc), 'absdiff_test_acc': abs(float(acc) - float(s[pre + '_acc']))})
        if r.complete:
            one = pick_best(pd.DataFrame([r]).copy()).iloc[0]
            s = key(comb)
            rows.append({'model': r.model, 'q': int(r.q), 'seed': int(r.seed), 'candidate': 'best classical model of the 19 (pick: ' + one.best_all_pick + '; stored pick: ' + s.best_all_pick + ')',
                         'stored_table': 'svm_converged (combined)', 'stored_cv_acc': float(s.best_all_cv_acc), 'cv_acc': float(one.best_all_cv_acc),
                         'absdiff_cv_acc': abs(float(one.best_all_cv_acc) - float(s.best_all_cv_acc)), 'stored_test_acc': float(s.best_all_acc),
                         'test_acc': float(one.best_all_acc), 'absdiff_test_acc': abs(float(one.best_all_acc) - float(s.best_all_acc))})
        # class shares against the stored unit
        s = key(svc)
        rows.append({'model': r.model, 'q': int(r.q), 'seed': int(r.seed), 'candidate': 'class share of the engineered label (training rows, test rows)',
                     'stored_table': 'svm_converged', 'stored_cv_acc': float(s.pos_frac_train), 'cv_acc': float(r.pos_frac_train),
                     'absdiff_cv_acc': abs(float(r.pos_frac_train) - float(s.pos_frac_train)), 'stored_test_acc': float(s.pos_frac_test),
                     'test_acc': float(r.pos_frac_test), 'absdiff_test_acc': abs(float(r.pos_frac_test) - float(s.pos_frac_test))})
    rep = pd.DataFrame(rows)
    rep['equal_1e-12'] = ((rep.absdiff_cv_acc <= 1e-12) & (rep.absdiff_test_acc <= 1e-12)).astype(int)
    rep.to_csv(os.path.join(out, 'smoke_reproduction.csv'), index=False)
    # the perceptron point by point: this run against the stored table of fits, and the same-node control
    prow = []
    for _, r in df.iterrows():
        name = unit_name(r.model, int(r.q), int(r.seed))
        for fs in ['pca', 'full']:
            mine_p, st_p = os.path.join(root, 'parts', 'cv', f'{name}_{fs}.csv'), os.path.join(MLP, 'parts', 'cv', f'{name}_{fs}.csv')
            if not (os.path.exists(mine_p) and os.path.exists(st_p)) or r.get(f'mlp_{fs}_alpha') is None or pd.isna(r.get(f'mlp_{fs}_alpha')):
                continue
            a_ = pd.read_csv(mine_p, dtype={'net': str, 'key': str}, float_precision='round_trip').set_index('key')
            b_ = pd.read_csv(st_p, dtype={'net': str, 'key': str}, float_precision='round_trip').set_index('key')
            top = 3
            b_ = b_[b_.stage <= top]
            common = a_.index.intersection(b_.index)
            f = [f'f{i}' for i in range(5)]
            d = (a_.loc[common, f].to_numpy(float) - b_.loc[common, f].to_numpy(float))
            dm = np.nanmax(np.abs(d), axis=1)
            prow.append({'model': r.model, 'q': int(r.q), 'seed': int(r.seed), 'check': f'perceptron, {fs}: fits of this run (one node) against the stored table of fits',
                         'n_points_stored': int(len(b_)), 'n_points_this_run': int(len(a_)), 'n_points_compared': int(len(common)),
                         'n_points_equal_in_all_five_folds': int((dm <= 1e-12).sum()), 'max_abs_diff_fold_accuracy': float(dm.max()),
                         'mean_abs_diff_cv_accuracy': float(np.abs(a_.loc[common, 'cv'].to_numpy(float) - b_.loc[common, 'cv'].to_numpy(float)).mean()),
                         'same_stage_and_order': int(((a_.loc[common, 'stage'] == b_.loc[common, 'stage']) & (a_.loc[common, 'order'] == b_.loc[common, 'order'])).sum()),
                         'host': r.get(f'mlp_{fs}_host')})
        for fs_, arm_ in [('pca', 'mlpcheck'), ('full', 'mlpcheck_full'), ('pca, repeated after the fits were put into one pool', 'mlpcheck_v2')]:
            cp = os.path.join(root, 'parts', 'arms', f'{name}__{arm_}.json')
            if not os.path.exists(cp):
                continue
            c = read_json(cp)
            prow.append({'model': r.model, 'q': int(r.q), 'seed': int(r.seed),
                         'check': f'perceptron, {fs_}: stored staged code (stages 0 and 1) against the single pass of this folder, same CPU model',
                         'n_points_stored': c['n_points_staged_stages_0_1'], 'n_points_this_run': c['n_points_staged_stages_0_1'],
                         'n_points_compared': c['n_points_staged_stages_0_1'], 'n_points_equal_in_all_five_folds': c['n_points_equal_in_all_five_folds'],
                         'max_abs_diff_fold_accuracy': c['max_abs_diff_fold_accuracy'], 'mean_abs_diff_cv_accuracy': np.nan,
                         'same_stage_and_order': c['n_points_same_stage_order_limit_epochs'], 'host': c.get('hosts_of_the_fits', c.get('host'))})
    pd.DataFrame(prow).to_csv(os.path.join(out, 'smoke_perceptron.csv'), index=False)
    cols = KEYS + ['complete', 'n_train', 'n_test', 'host_build', 'cpu_model_build'] + [f'{a}_{k}' for a in ARMS for k in ['host', 'cpu_model', 'sec']] + \
        [f'{a}_{k}' for a in ['q', 'rbf', 'lin'] for k in ['cap_n_cv_hit', 'nocap_n_cv_not_ended', 'nohit_n', 'nohit_max_absdiff_acc', 'nohit_n_iterations_differ',
                                                          'nocap_max_sec_ended', 'nocap_max_iter_ended']]
    df[[c for c in cols if c in df.columns]].to_csv(os.path.join(out, 'smoke_units.csv'), index=False)
    return rep


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.join(SCR, 'prod'))
    ap.add_argument('--out', default=HERE)
    ap.add_argument('--partial', action='store_true', help='test on the units finished so far: tables only, no outcome')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    gates_table(a.out)
    smoke_tables(a.out)
    if a.smoke:
        print('wrote gates.csv, smoke_reproduction.csv, smoke_perceptron.csv, smoke_units.csv')
        return
    raw, missing = load_units(a.root, Q_NEW)
    n_built = len(raw)
    n_deg = int(raw.degenerate.fillna(0).sum()) if n_built else 0
    df = raw[raw.complete == 1].copy().reset_index(drop=True)
    qs_complete = [q for q in Q_NEW if len(raw[(raw.q == q)]) == 40 and (raw[(raw.q == q) & (raw.degenerate.fillna(0) == 0)].complete == 1).all()]
    print(f'units built {n_built} of {len(Q_NEW) * 40}; complete {len(df)}; degenerate {n_deg}; qubit counts complete: {qs_complete}; items missing: {len(missing)}')
    if not a.partial:
        df = df[df.q.isin(qs_complete)].reset_index(drop=True)
    if len(df) == 0:
        raise SystemExit('no complete unit')
    df = pick_best(df)
    ext, df = extension(df)
    df['lead_best_ext'] = df.qext_acc - df.best_all_acc
    df = df.sort_values(KEYS).reset_index(drop=True)
    df.drop(columns=['complete']).to_csv(os.path.join(a.out, 'per_seed.csv'), index=False)
    ext.to_csv(os.path.join(a.out, 'extension.csv'), index=False)

    # ---- the series: stored qubit counts beside the new ones
    st = stored_tables()
    svc = pd.read_csv(os.path.join(SVCD, 'per_seed.csv'), float_precision='round_trip')
    ser = contrast_rows(st, 'q_A_acc', 'best_all_acc', 'best classical model (19 candidates)', 'stored') + \
        contrast_rows(st, 'q_A_acc', 'rbf_A_acc', 'tuned RBF SVM, no cap', 'stored') + \
        contrast_rows(df, 'q_A_acc', 'best_all_acc', 'best classical model (19 candidates)', 'this run') + \
        contrast_rows(df, 'q_A_acc', 'rbf_A_acc', 'tuned RBF SVM, no cap', 'this run') + \
        contrast_rows(df, 'qext_acc', 'best_all_acc', 'best classical model (19 candidates), quantum C grid after the widening rule', 'this run')
    ser = pd.DataFrame(ser).sort_values(['comparator', 'model', 'q', 'seedset']).reset_index(drop=True)
    ser.to_csv(os.path.join(a.out, 'series.csv'), index=False)

    # ---- concentration of the kernel, q = 4 .. 32 (training Gram, mean over the seeds)
    crow = []
    for f in sorted(glob.glob(os.path.join(a.root, 'parts', 'conc', '*.json'))):
        d = read_json(f)
        crow.append({k: d.get(k) for k in ['model', 'q', 'seed', 'n_train', 'offdiag_mean', 'offdiag_sd', 'offdiag_frac_lt_1e-3', 'offdiag_frac_lt_1e-2',
                                           'offdiag_frac_rounded_to_zero', 'offdiag_unrounded_median', 'eff_rank']})
    conc_u = pd.concat([pd.DataFrame(crow), raw[[c for c in ['model', 'q', 'seed', 'n_train', 'offdiag_mean', 'offdiag_sd', 'offdiag_frac_lt_1e-3',
                                                             'offdiag_frac_lt_1e-2', 'offdiag_frac_rounded_to_zero', 'offdiag_unrounded_median', 'eff_rank',
                                                             'g_rbf_to_q', 'pos_frac_train'] if c in raw.columns]]], ignore_index=True)
    conc_u['eff_rank_over_n'] = conc_u.eff_rank.astype(float) / conc_u.n_train.astype(float)
    num = [c for c in conc_u.columns if c not in ('model', 'q', 'seed')]
    conc_u[num] = conc_u[num].astype(float)
    conc = conc_u.groupby(['model', 'q'])[num].mean().reset_index().merge(conc_u.groupby(['model', 'q']).size().rename('n_units').reset_index(), on=['model', 'q'])
    conc = conc.merge(conc_u.groupby(['model', 'q']).offdiag_mean.std().rename('offdiag_mean_sd_over_seeds').reset_index(), on=['model', 'q'])
    conc = conc.merge(stored_geometry(), on=['model', 'q'], how='left')
    conc['concentrated'] = ((conc.offdiag_mean < CONC_MEAN) | (conc['offdiag_frac_lt_1e-3'] > CONC_FRAC)).astype(int)
    conc.to_csv(os.path.join(a.out, 'concentration.csv'), index=False)

    # ---- grid-end shares of the picks
    erow = []
    for scope, g0 in [('both encoders', df)] + [(m, df[df.model == m]) for m in MODELS]:
        for q, g in g0.groupby('q'):
            erow.append({'scope': scope, 'q': int(q), 'n_units': int(len(g)),
                         'quantum_C_at_lower_end': float(g.q_A_C_lo.astype(float).mean()), 'quantum_C_at_upper_end': float(g.q_A_C_hi.astype(float).mean()),
                         'quantum_C_median': float(g.q_A_C.astype(float).median()),
                         'rbf_C_at_lower_end': float(g.rbf_A_C_lo.astype(float).mean()), 'rbf_C_at_upper_end': float(g.rbf_A_C_hi.astype(float).mean()),
                         'rbf_gamma_at_lower_end': float(g.rbf_A_gamma_lo.astype(float).mean()), 'rbf_gamma_at_upper_end': float(g.rbf_A_gamma_hi.astype(float).mean()),
                         'quantum_grid_stage_read_after_the_widening_rule': int(g.qext_stage.max()),
                         'quantum_pick_changed_by_the_widening_rule': int((~np.isclose(g.qext_C.astype(float), g.q_A_C.astype(float), rtol=1e-9)).sum()),
                         'ladder_stage_0_pick_equals_stored_grid_pick': int(g.qext_stage0_same_pick.sum())})
    pd.DataFrame(erow).to_csv(os.path.join(a.out, 'edge_shares.csv'), index=False)

    # ---- which candidate is the best classical model; kernel checks; caps; cost
    prow = []
    for scope, g0 in [('both encoders', df)] + [(m, df[df.model == m]) for m in MODELS]:
        for q, g in g0.groupby('q'):
            for n, _, _ in POOL:
                prow.append({'scope': scope, 'q': int(q), 'candidate': n, 'n_units': int(len(g)), 'picked': int((g.best_all_pick == n).sum()),
                             'mean_cv_acc': float(g[slug(n) + '_cv_acc'].astype(float).mean()), 'mean_test_acc': float(g[slug(n) + '_acc'].astype(float).mean())})
    pd.DataFrame(prow).to_csv(os.path.join(a.out, 'picks.csv'), index=False)
    krow = []
    for (m, q), g in raw.groupby(['model', 'q']):
        def mx(c):
            return float(g[c].astype(float).max()) if c in g.columns and g[c].notna().any() else np.nan
        krow.append({'model': m, 'q': int(q), 'n_units': int(len(g)), 'kernel_by': '; '.join(sorted(set(g.kernel_method.astype(str)))),
                     'state_vectors_on': '; '.join(sorted(set(g.sv_device.dropna().astype(str)))) if 'sv_device' in g.columns else '',
                     'units_within_tolerance': int(g.kernel_checks_within_tolerance.astype(float).sum()), 'largest_difference_between_routines': mx('kernel_checks_largest'),
                     'largest_state_vector_vs_mps': mx('check_max_abs_state_vector_vs_mps'), 'largest_mps_vs_circuit_tensor_network': mx('check_max_abs_mps_vs_circuit_tensor_network'),
                     'largest_discarded_weight': mx('mps_discarded_weight_max'),
                     'units_with_state_vectors_on_a_sample_of_pairs': int(g.sv_sample_pairs.notna().sum()),
                     'pairs_in_the_sample_per_unit': mx('sv_sample_pairs'),
                     'largest_state_vector_sample_vs_mps': mx('check_max_abs_state_vector_sample_vs_mps'),
                     'units_with_full_state_vector_check_after_the_build': int(g.svcheck_within_tolerance.notna().sum()),
                     'of_these_within_tolerance': int(g.svcheck_within_tolerance.astype(float).fillna(0).sum()),
                     'largest_full_state_vector_vs_mps_after_the_build': mx('svcheck_max_abs_state_vector_vs_mps'),
                     'rounded_entries_that_differ_full_state_vector_vs_kernel_of_the_fits': mx('svcheck_n_rounded_entries_differ_from_the_kernel_of_the_fits'),
                     'label_rows_that_differ_with_the_full_state_vector_kernel': mx('svcheck_label_rows_differ'),
                     'rounded_entries_that_differ_state_vector_vs_mps': float(g.check_n_rounded_entries_differ_state_vector_vs_mps.astype(float).sum()) if g.check_n_rounded_entries_differ_state_vector_vs_mps.notna().any() else np.nan,
                     'rounded_entries_that_differ_mps_vs_circuit_tensor_network': float(g.check_n_rounded_entries_differ_mps_vs_circuit_tensor_network.astype(float).sum()),
                     'degenerate_units': int(g.degenerate.fillna(0).astype(float).sum()), 'cpu_models_build': '; '.join(sorted(set(g.cpu_model_build.astype(str)))),
                     'n_build_hosts': int(g.host_build.nunique())})
    pd.DataFrame(krow).to_csv(os.path.join(a.out, 'kernel_checks.csv'), index=False)
    caprow = []
    for q, g in df.groupby('q'):
        for arm, nm in [('q', 'quantum SVM'), ('rbf', 'RBF SVM'), ('lin', 'linear SVM')]:
            caprow.append({'q': int(q), 'arm': nm, 'n_units': int(len(g)), 'cv_fits': int(g[f'{arm}_n_cv_fits'].astype(float).sum()),
                           'cv_fits_at_the_stored_cap': int(g[f'{arm}_cap_n_cv_hit'].astype(float).sum()),
                           'cv_fits_not_ended_without_cap': int(g[f'{arm}_nocap_n_cv_not_ended'].astype(float).sum()),
                           'scored_fits_ended_without_cap': int(g[f'{arm}_A_refit_ended_without_cap'].astype(float).sum()),
                           'pick_changed_by_removing_the_cap': int((g[f'{arm}_A_same_pick_as_cap'].astype(float) == 0).sum()),
                           'selection_B_differs_from_A': int((g[f'{arm}_B_same_pick_as_A'].astype(float) == 0).sum()),
                           'fits_below_the_cap_whose_iterations_differ_between_the_passes': int(g[f'{arm}_nohit_n_iterations_differ'].astype(float).sum()),
                           'longest_fit_without_cap_sec': float(g[f'{arm}_nocap_max_sec_ended'].astype(float).max()),
                           'most_iterations_without_cap': float(g[f'{arm}_nocap_max_iter_ended'].astype(float).max())})
    pd.DataFrame(caprow).to_csv(os.path.join(a.out, 'cap_counts.csv'), index=False)
    cost = []
    for q, g in df.groupby('q'):
        for arm in ARMS:
            cost.append({'q': int(q), 'arm': arm, 'n_units': int(len(g)), 'cpu_hours': float((g[f'{arm}_sec'].astype(float) * g[f'{arm}_n_cpus'].astype(float)).sum() / 3600.0),
                         'median_minutes_per_unit': float(g[f'{arm}_sec'].astype(float).median() / 60.0), 'n_hosts': int(g[f'{arm}_host'].nunique()),
                         'cpu_models': '; '.join(sorted(set(g[f'{arm}_cpu_model'].astype(str))))})
    pd.DataFrame(cost).to_csv(os.path.join(a.out, 'cost.csv'), index=False)

    # ---- two descriptive tables, added by amendment 7 after the tables of part 1 had been seen; no part of the rule
    q_done = [] if a.partial else [q for q in Q_NEW if q in qs_complete]
    # (a) growth of the lead between qubit counts, paired by seed: lead of a seed at the later q minus its lead at the earlier q
    lead_u = pd.concat([st.assign(lead=st.q_A_acc.astype(float) - st.best_all_acc.astype(float))[['model', 'q', 'seed', 'lead']],
                        df.assign(lead=df.lead_best.astype(float))[['model', 'q', 'seed', 'lead']]], ignore_index=True)
    grow = []
    for m in MODELS:
        for qa, qb in [(16, q) for q in q_done] + list(zip(q_done[:-1], q_done[1:])):
            for ss, seeds in SEEDSETS.items():
                A = lead_u[(lead_u.model == m) & (lead_u.q == qa) & lead_u.seed.isin(list(seeds))].sort_values('seed')
                B = lead_u[(lead_u.model == m) & (lead_u.q == qb) & lead_u.seed.isin(list(seeds))].sort_values('seed')
                assert len(A) == len(B) == len(list(seeds)) and (A.seed.to_numpy() == B.seed.to_numpy()).all()
                r = paired(B.lead.to_numpy(float), A.lead.to_numpy(float))
                grow.append({'model': m, 'q_earlier': qa, 'q_later': qb, 'seedset': ss, 'n_seeds': r['n_seeds'], 'lead_at_the_earlier_q': r['mean_comparator'],
                             'lead_at_the_later_q': r['mean_quantum'], 'difference': r['delta_mean'], 'difference_sd': r['delta_sd'], 'seeds_up': r['wins'],
                             'seeds_equal': r['ties'], 'seeds_down': r['losses'], 'p_two_sided_unadjusted': r['p_two_sided']})
    pd.DataFrame(grow, columns=['model', 'q_earlier', 'q_later', 'seedset', 'n_seeds', 'lead_at_the_earlier_q', 'lead_at_the_later_q', 'difference', 'difference_sd',
                                'seeds_up', 'seeds_equal', 'seeds_down', 'p_two_sided_unadjusted']).to_csv(os.path.join(a.out, 'growth_paired.csv'), index=False)
    # (b) the perceptron of the widest stored stage on the reduced features: where its pick sits in the stored ladder and
    #     what each stored stage adds to its best CV accuracy (from the tables of fits of the units)
    lad = []
    for scope, ms in [('both encoders', MODELS)] + [(m, [m]) for m in MODELS]:
        for q in q_done:
            g = df[df.model.isin(ms) & (df.q == q)]
            best = []
            for _, r in g.iterrows():
                t = pd.read_csv(os.path.join(a.root, 'parts', 'cv', unit_name(r.model, int(r.q), int(r.seed)) + '_pca.csv'))
                best.append([float(t[t.stage.astype(float) <= k].cv.astype(float).max()) for k in range(4)])
            best = np.array(best)
            pat, lr, al, net = g.mlp_pca_pat.astype(float), g.mlp_pca_lr.astype(float), g.mlp_pca_alpha.astype(float), g.mlp_pca_net.astype(str)
            lad.append({'source': 'this run', 'scope': scope, 'qubits': str(int(q)), 'n_units': int(len(g)),
                        'units_where_it_is_the_best_classical_model': int((g.best_all_pick == 'pca:mlp_widest_stage').sum()),
                        'share_pick_at_the_longest_patience': float(np.isclose(pat, 400.0).mean()),
                        'share_pick_in_the_largest_networks': float(net.isin(['1024-512', '512-256-128']).mean()),
                        'share_pick_at_the_highest_learning_rate': float(np.isclose(lr, 0.1).mean()),
                        'share_pick_at_the_lowest_learning_rate': float(np.isclose(lr, 1e-4).mean()),
                        'share_pick_at_the_highest_alpha': float(np.isclose(al, 10.0).mean()),
                        'share_pick_at_alpha_zero': float((al == 0).mean()),
                        'best_cv_acc_stage_0': float(best[:, 0].mean()), 'best_cv_acc_up_to_stage_1': float(best[:, 1].mean()),
                        'best_cv_acc_up_to_stage_2': float(best[:, 2].mean()), 'best_cv_acc_up_to_stage_3': float(best[:, 3].mean()),
                        'cv_gain_stage_2_to_3': float((best[:, 3] - best[:, 2]).mean()),
                        'units_where_stage_3_raises_the_best_cv': int((best[:, 3] > best[:, 2] + 1e-12).sum()),
                        'largest_difference_best_cv_of_the_table_vs_cv_of_the_pick': float(np.abs(best[:, 3] - g.c_pca_mlp_widest_stage_cv_acc.astype(float).to_numpy()).max())})
    # the same quantities of the stored run at 4 to 16 qubits (its last stage, 3), read from its tracked files
    try:
        e3 = {(e['axis'], e['side']): float(e['share']) for e in read_json(os.path.join(MLP, 'stage_grids.json'))['log']['3']['pca']['edges']}
        gn = pd.read_csv(os.path.join(MLP, 'gains.csv'))
        gn = gn[(gn.arm == 'pca_mlp') & (gn.later == 'stage 3') & (gn.earlier == 'stage 2') & (gn.seedset == 's0-19')].set_index('model')
        for scope in ['both encoders'] + MODELS:
            row = {'source': 'stored run (comparators_mlp, stage 3)', 'scope': scope, 'qubits': '4 to 16', 'n_units': 200 if scope == 'both encoders' else 100,
                   'cv_gain_stage_2_to_3': float(gn.cv_acc_gain_mean.mean()) if scope == 'both encoders' else float(gn.cv_acc_gain_mean[scope])}
            if scope == 'both encoders':
                row.update({'share_pick_at_the_longest_patience': e3[('pat', 'upper')], 'share_pick_in_the_largest_networks': e3[('net', 'upper')],
                            'share_pick_at_the_highest_learning_rate': e3[('lr', 'upper')], 'share_pick_at_the_lowest_learning_rate': e3[('lr', 'lower')],
                            'share_pick_at_the_highest_alpha': e3[('alpha', 'upper')], 'share_pick_at_alpha_zero': e3[('alpha', 'lower')]})
            lad.append(row)
    except Exception as ex:                                  # the stored files are only a reference column
        print(f'stored perceptron reference not read: {type(ex).__name__}: {ex}')
    lcols = ['source', 'scope', 'qubits', 'n_units', 'units_where_it_is_the_best_classical_model', 'share_pick_at_the_longest_patience', 'share_pick_in_the_largest_networks',
             'share_pick_at_the_highest_learning_rate', 'share_pick_at_the_lowest_learning_rate', 'share_pick_at_the_highest_alpha', 'share_pick_at_alpha_zero',
             'best_cv_acc_stage_0', 'best_cv_acc_up_to_stage_1', 'best_cv_acc_up_to_stage_2', 'best_cv_acc_up_to_stage_3', 'cv_gain_stage_2_to_3',
             'units_where_stage_3_raises_the_best_cv', 'largest_difference_best_cv_of_the_table_vs_cv_of_the_pick']
    pd.DataFrame(lad, columns=lcols).to_csv(os.path.join(a.out, 'perceptron_ladder.csv'), index=False)

    # ---- two tables asked for after the report on 28 qubits (amendment 10); no new fit
    # (a) the task the classical models see: dimension of the reduced features (the number of qubits) and rows per unit
    trow = []
    te_new = raw[['model', 'q', 'seed', 'n_test']].copy() if 'n_test' in raw.columns else None
    te_st = (svc[svc.variant == VARIANT] if 'variant' in svc.columns else svc)[['model', 'q', 'seed', 'n_test']].copy() if 'n_test' in svc.columns else None
    for (m, q), g in conc_u.groupby(['model', 'q']):
        if int(q) not in Q_STORED and int(q) not in q_done:
            continue
        r = {'model': m, 'q': int(q), 'source': 'stored qubit count' if int(q) in Q_STORED else 'this run', 'dimension_of_the_reduced_features': int(q), 'n_units': int(len(g)),
             'n_train_min': int(g.n_train.min()), 'n_train_max': int(g.n_train.max()), 'n_train_mean': float(g.n_train.mean()), 'n_test_min': np.nan, 'n_test_max': np.nan}
        te = te_st if int(q) in Q_STORED else te_new
        if te is not None:
            h = te[(te.model == m) & (te.q == q)]
            if len(h):
                r.update({'n_test_min': int(h.n_test.min()), 'n_test_max': int(h.n_test.max())})
        trow.append(r)
    pd.DataFrame(trow).sort_values(['model', 'q']).to_csv(os.path.join(a.out, 'task_size.csv'), index=False)
    # (b) exact state vectors on CPUs for a sample of pairs at 28 and 32 qubits against the matrix product state kernel
    vrow = []
    for f in sorted(glob.glob(os.path.join(SCR, 'svcheck', 'parts', '*.json'))):
        d = read_json(f)
        lo_hi = d.get('smallest_and_largest_entry_of_the_sample', [np.nan, np.nan])
        vrow.append({'model': d['model'], 'q': int(d['q']), 'seed': int(d['seed']), 'n_rows': int(d['n_rows']), 'n_pairs': int(d['n_pairs']), 'routine': d['routine'],
                     'max_abs_state_vector_vs_mps': d['max_abs_state_vector_vs_mps'], 'max_abs_state_vector_vs_tensor_network': d['max_abs_state_vector_vs_tensor_network'],
                     'max_abs_mps_vs_tensor_network': d['max_abs_mps_vs_tensor_network'], 'mps_discarded_weight_max': d['mps_discarded_weight_max'],
                     'tolerance': d['tolerance'], 'within_tolerance': int(d['within_tolerance']),
                     'n_rounded_entries_differ_state_vector_vs_stored_kernel': int(d['n_rounded_entries_differ_state_vector_vs_stored_kernel']),
                     'max_abs_rounded_state_vector_vs_stored_kernel': d['max_abs_rounded_state_vector_vs_stored_kernel'],
                     'n_rounded_entries_differ_mps_here_vs_stored_kernel': int(d['n_rounded_entries_differ_mps_here_vs_stored_kernel']),
                     'lean_max_abs_vs_sv_states_cpu': d.get('lean_max_abs_vs_sv_states_cpu', np.nan), 'lean_states_built': d.get('lean_states_built', np.nan),
                     'lean_max_states_in_memory': d.get('lean_max_states_in_memory', np.nan), 'max_abs_diag_minus_1': d['max_abs_diag_minus_1'],
                     'smallest_entry_of_the_sample': lo_hi[0], 'largest_entry_of_the_sample': lo_hi[1], 'host': d['host'], 'cpu_model': d['cpu_model'], 'sec': d['sec']})
    if vrow:
        pd.DataFrame(vrow).sort_values(['q', 'model', 'seed']).to_csv(os.path.join(a.out, 'sv_spot_check.csv'), index=False)

    # ---- the outcome (RUNBOOK section 6)
    def cell(comp, m, q, ss):
        r = ser[(ser.comparator == comp) & (ser.model == m) & (ser.q == q) & (ser.seedset == ss)]
        return r.iloc[0].to_dict() if len(r) else None
    BEST, BEXT = 'best classical model (19 candidates)', 'best classical model (19 candidates), quantum C grid after the widening rule'
    dec = {'complete_qubit_counts': qs_complete, 'units_complete': int(len(df)), 'units_degenerate': n_deg, 'partial': bool(a.partial),
           'stored_lead_at_16': {}, 'per_qubit_count': {}, 'headline': {}, 'headline_after_the_widening_rule': {}, 'concentrated': {}}
    for comp, tag in [(BEST, 'per_qubit_count'), (BEXT, 'per_qubit_count_after_the_widening_rule')]:
        dec[tag] = {}
        for m in MODELS:
            ref = {ss: cell(BEST, m, 16, ss)['lead'] for ss in SEEDSETS}
            dec['stored_lead_at_16'][m] = ref
            dec[tag][m] = {}
            for q in sorted(set(df.q)):
                c0, c1, ca = cell(comp, m, q, 's0-9'), cell(comp, m, q, 's10-19'), cell(comp, m, q, 's0-19')
                if c0 is None or c1 is None or c0['n_seeds'] < 10 or c1['n_seeds'] < 10:
                    continue
                cat = category(c0, c1, ca, ref['s0-9'], ref['s10-19'], ref['s0-19'])
                dec[tag][m][str(int(q))] = {
                    'outcome': cat, 'words': WORDS[cat], 'lead': {'s0-9': c0['lead'], 's10-19': c1['lead'], 's0-19': ca['lead']},
                    'reading': {'s0-9': c0['reading'], 's10-19': c1['reading'], 's0-19': ca['reading']},
                    'p_adjusted': {'s0-9': c0['p_adjusted'], 's10-19': c1['p_adjusted'], 's0-19': ca['p_adjusted']},
                    'seeds_ahead': {'s0-9': c0['seeds_ahead'], 's10-19': c1['seeds_ahead'], 's0-19': ca['seeds_ahead']},
                    'ratio_to_the_stored_lead_at_16': ca['lead'] / ref['s0-19'],
                    'above_the_stored_lead_at_16': {'s0-9': bool(c0['lead'] > ref['s0-9']), 's10-19': bool(c1['lead'] > ref['s10-19'])},
                    'replicated_on_the_second_seed_set': bool(c0['reading'] == c1['reading'])}
    for tag_h, tag in [('headline', 'per_qubit_count'), ('headline_after_the_widening_rule', 'per_qubit_count_after_the_widening_rule')]:
        for m in MODELS:
            cats = [dec[tag][m].get(str(q), {}).get('outcome') for q in Q_HEAD]
            dec[tag_h][m] = None if (None in cats or a.partial) else max(cats, key=ORDER.index)
        hs = [dec[tag_h][m] for m in MODELS]
        dec[tag_h]['both encoders'] = None if None in hs else (hs[0] if hs[0] == hs[1] else 'MIXED: ' + '; '.join(f'{m}: {h}' for m, h in zip(MODELS, hs)))
    for _, r in conc.iterrows():
        dec['concentrated'].setdefault(r.model, {})[str(int(r.q))] = int(r.concentrated)
    dec['quantum_grid'] = {str(int(r.q)): {'stage_read': int(r.stage), 'share_at_lower_end': float(r.share_at_lower_end), 'share_at_upper_end': float(r.share_at_upper_end)}
                           for _, r in ext[ext.stage_read == 1].iterrows()}
    dec['quantum_grid_stage0'] = {str(int(r.q)): {'share_at_lower_end': float(r.share_at_lower_end), 'share_at_upper_end': float(r.share_at_upper_end)}
                                  for _, r in ext[ext.stage == 0].iterrows()}
    with open(os.path.join(a.out, 'decision.json'), 'w') as f:
        json.dump(dec, f, indent=1)
    print(json.dumps({k: dec[k] for k in ['complete_qubit_counts', 'units_complete', 'headline', 'headline_after_the_widening_rule']}, indent=1))
    print('wrote per_seed.csv series.csv concentration.csv edge_shares.csv extension.csv picks.csv kernel_checks.csv cap_counts.csv cost.csv decision.json '
          'gates.csv smoke_reproduction.csv smoke_perceptron.csv smoke_units.csv growth_paired.csv perceptron_ladder.csv task_size.csv sv_spot_check.csv')


if __name__ == '__main__':
    main()
