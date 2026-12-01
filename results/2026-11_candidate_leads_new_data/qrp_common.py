#!/usr/bin/env python
"""
qrp_common.py -- results/2026-11_candidate_leads_new_data: what the scripts of this folder share.

  * the 16 candidate cells of the census (results/2026-11_lead_census_all_runs/lca_lead_candidates.csv), each with
    the arm, the comparator of the stored lead, the strongest comparator of the cell (census column
    strongest_comparator_in_table), the metric and the units it is pooled over;
  * the source modules, loaded from their files and never edited: run.py, run_b.py, run_c7m.py and run_b_public.py
    of results/2026-11_method_hybrid_kernels_pqk, fs_run.py of results/2026-11_finite_shot through fsl_run.py of
    results/2026-11_finite_shot_large_q;
  * the data replacement for a draw of new patients.  As in run_b_public.py ("only the data loader is replaced"),
    the loader and the split are replaced and nothing else: run_b.load_xy / qml_exact.data.load_xy_model return
    the rows of the draw (training block first, then the test block), qml_exact.data.split_like_qsvm returns these
    two blocks instead of drawing a random split.  Kernels, grids, cross-validation, selection and weighting rules
    and classifiers are the functions of the source files;
  * the recorder of the selected member and of the unrounded weights (wrappers that call the source functions and
    keep what they return).

No fit is made at import.  Nothing here writes into git: draws and per-row identifiers live under work/qrp_candidates.
"""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
REPO = os.path.dirname(RES)
SRC = os.path.join(RES, '2026-11_method_hybrid_kernels_pqk')
FP = os.path.join(RES, '2026-11_favourable_regime_fresh_patients')
FSL = os.path.join(RES, '2026-11_finite_shot_large_q')
CENSUS = os.path.join(RES, '2026-11_lead_census_all_runs', 'lca_lead_candidates.csv')
WORK = os.environ.get('QRP_WORK', os.path.join(REPO, 'work', 'qrp_candidates'))
S5W = '/orcd/pool/005/sebasmos/s5_scale'
META = '/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-metadata.csv.gz'
POOL_FILE = {'medsiglip-448-v2': 'pool_medsiglip.npz', 'rad-dino': 'pool_rad-dino.npz'}
FP_DRAWS = '/orcd/pool/005/sebasmos/qfx_controls/fresh_patients/draws.npz'
MAX_DRAWS = 20
N_SMALL = 20                                    # draws of family A and of the approximate reading C
SEED_SMALL, SEED_C = 20261122, 20261123         # seeds of the 20 test sets and blocks (A20) and of the training sets of C20
PUBLIC_SEEDS = list(range(1000, 1100))          # split seeds of the public cells: in no stored table (hybrid study: 0 to 99; q2sar replication, another pipeline: up to 999)
SCALINGS = ('source', 'train_only')             # source: MinMax fitted on training plus test rows (as stored); train_only: on training rows

# member lists of the kernel sets, in the order of run_b.py (lines "sets = {...}") and run_c7m.py; used only to name
# the recorded weights, and checked against the rounded weights that the source writes into its column `detail`
SETS = {
    'H7': ['fid_b1', 'fid_rule', 'pqk_med', 'pqk_rule', 'rbf_g0.25', 'rbf_g1', 'rbf_g4'],
    'HB': ['fid_cv', 'fid_exp', 'pqk_cv', 'pqk_rule', 'rbf_g0.25', 'rbf_g1', 'rbf_g4'],
    'C7': ['rbf_g1/16', 'rbf_g0.25', 'rbf_g1', 'rbf_g4', 'linear', 'poly2', 'laplacian'],
    'C7t': ['rbf_cv', 'rbf_g0.25', 'rbf_g1', 'rbf_g4', 'linear', 'poly2', 'laplacian'],
    'C7m': ['rbf_cv', 'lap_cv', 'rbf_med', 'lap_med', 'rbf_g0.25', 'rbf_g1', 'rbf_g4'],
}
QUANTUM_MEMBERS = {'fid_b1', 'fid_rule', 'fid_cv', 'fid_exp', 'pqk_med', 'pqk_rule', 'pqk_cv'}

# ----------------------------------------------------------------------------- the 16 cells
# no = row of lca_lead_candidates.csv plus one (the "No" of the census README table).
# family: b = run_b.py (and run_c7m.py for the structure-matched set), fs = finite-shot worker, pub = run_b_public.py.
# subs = training-subsample draws of run_b.py (--draw) that the stored cell is pooled over; qs = qubit counts it is pooled over.
_B = dict(family='b', ntrain=0, subs=[0])
# fam: A = small training sets (100 or 200 labelled rows), B = stored-size cells, P = public cells (PREREGISTRATION.md, section 2)
FAM = {1: 'A', 2: 'A', 3: 'A', 4: 'A', 12: 'P', 13: 'P'}
CELLS = [
    dict(no=1, model='medsiglip-448-v2', label='insurance', arm='fid_cv', comp='rbf_cv', strongest='rbf_cv', metric='f1', qs=[4, 8], family='b', ntrain=100, subs=[0]),
    dict(no=2, model='rad-dino', label='insurance', arm='fid_cv', comp='rbf_cv', strongest='rbf_cv', metric='f1', qs=[4, 8], family='b', ntrain=100, subs=[0]),
    dict(no=3, model='rad-dino', label='insurance', arm='HB_alignf', comp='C7t_alignf', strongest='C7t_alignf', metric='f1', qs=[4, 8], family='b', ntrain=200, subs=[0]),
    dict(no=4, model='medsiglip-448-v2', label='insurance', arm='fid_cv', comp='rbf_cv', strongest='rbf_cv', metric='auc', qs=[4, 8], family='b', ntrain=100, subs=[1, 2, 3, 4]),
    dict(no=5, model='rad-dino', label='Lung Opacity', arm='HB_alignf', comp='C7_alignf', strongest='C7t_alignf', metric='f1', qs=[4, 8, 12], **_B),
    dict(no=6, model='rad-dino', label='Lung Opacity', arm='HB_alignf', comp='C7t_alignf', strongest='C7t_alignf', metric='f1', qs=[4, 8, 12], **_B),
    dict(no=7, model='rad-dino', label='Cardiomegaly', arm='HB_cka_select', comp='C7t_cka_select', strongest='C7t_cka_select', metric='auc', qs=[64, 128, 256], **_B),
    dict(no=8, model='rad-dino', label='Lung Opacity', arm='HB_cka_select', comp='C7t_cka_select', strongest='C7t_cka_select', metric='auc', qs=[64, 128, 256], **_B),
    dict(no=9, model='medsiglip-448-v2', label='No Finding', arm='HB_alignf', comp='C7t_alignf', strongest='C7t_alignf', metric='auc', qs=[64, 128, 256], **_B),
    dict(no=10, model='medsiglip-448-v2', label='No Finding', arm='HB_cka_select', comp='C7t_cka_select', strongest='C7t_cka_select', metric='auc', qs=[64, 128, 256], **_B),
    dict(no=11, model='rad-dino', label='insurance', arm='q_exact', comp='rbf_cv', strongest='rbf_cv', metric='auc', qs=[128], family='fs', ntrain=0, subs=[0]),
    dict(no=12, model='dyrk1a', label='public', arm='HB_avg', comp='C7t_avg', strongest='C7t_avg', metric='auc', qs=[64], family='pub', ntrain=0, subs=[0]),
    dict(no=13, model='dyrk1a', label='public', arm='HB_avg', comp='rbf_cv', strongest='C7t_avg', metric='auc', qs=[64], family='pub', ntrain=0, subs=[0]),
    dict(no=14, model='rad-dino', label='Lung Opacity', arm='H7_cka_select', comp='C7_cka_select', strongest='C7_cka_select', metric='auc', qs=[4, 8, 12], **_B),
    dict(no=15, model='rad-dino', label='Lung Opacity', arm='H7_alignf', comp='C7_alignf', strongest='C7_alignf', metric='auc', qs=[4, 8, 12], **_B),
    dict(no=16, model='rad-dino', label='Support Devices', arm='H7_alignf', comp='C7_alignf', strongest='C7_alignf', metric='auc', qs=[4, 8, 12], **_B),
]
for _c in CELLS:
    _c['fam'] = FAM.get(_c['no'], 'B')
# Draw sets of new patients (qrp_draws.py):
#   B7   the 7 patient-disjoint draws of the stored size (1,896 training, 237 test), rule and rows of fp_draws.py
#   A20  20 patient-disjoint draws: 237 test patients and a training block of 546 patients (the largest block that fits 20 times)
#   C20  the 20 test sets of A20 with training sets of 1,896 drawn from the new patients outside all test sets (they overlap)
DSETS = ('B7', 'A20', 'C20')
# Readings: (name, family, draw set, scaling, role).  The first reading of a family is its primary reading.
READINGS = [
    ('A primary', 'A', 'A20', 'source', 'primary'),
    ('A training rows only', 'A', 'A20', 'train_only', 'secondary'),
    ('A stored-size construction', 'A', 'B7', 'source', 'sensitivity'),
    ('A stored-size construction, training rows only', 'A', 'B7', 'train_only', 'sensitivity'),
    ('B primary', 'B', 'B7', 'source', 'primary'),
    ('B training rows only', 'B', 'B7', 'train_only', 'secondary'),
    ('B approximate, 20 draws', 'B', 'C20', 'source', 'secondary, approximate'),
    ('public primary', 'P', 'P', 'source', 'primary'),
    ('public training rows only', 'P', 'P', 'train_only', 'secondary'),
]
# Equivalence bands of the sources (per metric).  Hybrid study: 90 percent bootstrap interval of the per-seed differences read
# against a margin (AUC: tie at 0.01, aggregate_b02.py and aggregate_b01.py; F1: 0.02 and 0.01, README.md of the folder).
# Finite-shot sweep: 0.02 on the Student t 90 percent interval, defined for F1 only (fsl_aggregate.py); none for AUC.
BANDS = {('b', 'auc'): (0.01, 'boot90', 'hybrid study: tie at 0.01 AUC, larger absolute end of the 90 percent bootstrap interval (aggregate_b02.py, aggregate_b01.py)'),
         ('pub', 'auc'): (0.01, 'boot90', 'hybrid study: tie at 0.01 AUC, larger absolute end of the 90 percent bootstrap interval (aggregate_b01.py)'),
         ('b', 'f1'): (0.02, 'boot90', 'hybrid study: 90 percent bootstrap interval read against 0.02 F1 (and 0.01 F1) (README.md of the source folder)'),
         ('fs', 'auc'): (None, 't90', 'none defined for AUC by the finite-shot sweep (its margin, 0.02 on the Student t 90 percent interval, is for F1)')}

# census names of the arms of the finite-shot row (the part files call them q_exact and rbf_cv)
CENSUS_NAME = {('fs', 'q_exact'): 'qsvm_rule (exact)', ('fs', 'rbf_cv'): 'svm_rbf_cv'}
CENSUS_STRONGEST = {('fs', 'rbf_cv'): 'svm_rbf_cv'}
# cells that are the same contrast in another metric, on other subsamples, against another comparator or under another rule
RELATED = {1: [4], 4: [1], 5: [6, 14, 15, 8], 6: [5, 14, 15, 8], 14: [15, 5, 6, 8], 15: [14, 5, 6, 8], 8: [5, 6, 14, 15], 9: [10], 10: [9], 12: [13], 13: [12],
           2: [], 3: [], 7: [], 11: [], 16: []}


def census_cells():
    """The 16 cells with their census columns; stops if the list above and the census file disagree."""
    c = pd.read_csv(CENSUS)
    assert len(c) == 16 == len(CELLS)
    out = []
    for i, (cell, (_, r)) in enumerate(zip(CELLS, c.iterrows())):
        assert cell['no'] == i + 1
        fam = cell['family']
        assert r['encoder'] == (cell['model'] if fam != 'pub' else 'none (descriptors)'), (cell, r['encoder'])
        assert r['data_or_label'] == (cell['label'] if fam != 'pub' else 'DYRK1A activity (ChEMBL)'), (cell, r['data_or_label'])
        assert r['metric'] == cell['metric']
        assert r['quantum_arm'] == CENSUS_NAME.get((fam, cell['arm']), cell['arm']), (cell, r['quantum_arm'])
        assert r['comparator'] == CENSUS_NAME.get((fam, cell['comp']), cell['comp']), (cell, r['comparator'])
        assert r['strongest_comparator_in_table'] == CENSUS_STRONGEST.get((fam, cell['strongest']), cell['strongest']), (cell, r['strongest_comparator_in_table'])
        out.append({**cell, 'cell_key': r['cell_key'], 'source_file': r['source_file'], 'census_cell': r['cell'], 'stored_lead': float(r['lead_main']),
                    'stored_seeds': int(r['seeds']), 'stored_p_holm': float(r['p_holm_main']), 'stored_family_size': int(r['family_size']),
                    'stored_difference_against_strongest': float(r['difference_against_it']), 'stored_interval_lo': float(r['interval_lo']),
                    'stored_interval_hi': float(r['interval_hi'])})
    return out


def unit_groups(fams=('A', 'B')):
    """The distinct units (family, model, label, ntrain, sub, q) that the MIMIC cells of the given families need for one draw."""
    seen, out = set(), []
    for c in CELLS:
        if c['family'] == 'pub' or c['fam'] not in fams:
            continue
        for sub in c['subs']:
            for q in c['qs']:
                k = (c['family'], c['model'], c['label'], c['ntrain'], sub, q)
                if k not in seen:
                    seen.add(k)
                    out.append(dict(family=c['family'], model=c['model'], label=c['label'], ntrain=c['ntrain'], sub=sub, q=q))
    return out


# ----------------------------------------------------------------------------- source modules
_MOD = {}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def source(family):
    """The source modules of a family, loaded once from their files.  b: (run, run_b, run_c7m); pub: the same after
    run_b_public.py replaced run_b.load_xy by the public loader; fs: fsl_run.py (which loads the stored fs_run.py)."""
    if family in _MOD:
        return _MOD[family]
    assert not _MOD, f'one family per process (loaded: {list(_MOD)}, asked: {family})'
    for p in (REPO, SRC):                    # SRC first on the path: run.py, run_b.py, run_c7m.py are taken from the source folder
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    if family in ('b', 'pub'):
        import run as s1
        import run_b as RB
        import run_c7m as RC
        m = {'s1': s1, 'RB': RB, 'RC': RC, 'data': RB.data}
        if family == 'pub':
            import run_b_public as RP
            assert RB.load_xy is RP.load_xy_public
            m['RP'] = RP
    elif family == 'fs':
        fsl = _load('fsl_run_stored', os.path.join(FSL, 'fsl_run.py'))
        fsl.fs.SHOTS = []                        # no sampled kernels: only the exact kernel and the classical rows of the stored worker are needed
        m = {'fsl': fsl, 'fs': fsl.fs, 'data': fsl.data}
    else:
        raise ValueError(family)
    _MOD[family] = m
    return m


# ----------------------------------------------------------------------------- recorder of picks and unrounded weights
REC = []


def install_recorder(m):
    """Wrap run_b.alignf_weights and run.combine: the wrappers call the source function and keep what it returned
    (all weights unrounded; for the selection rules the score of every member).  The results are unchanged."""
    RB, s1 = m['RB'], m['s1']
    if getattr(RB, '_qrp_recorder', False):
        return
    orig_alignf, orig_combine = RB.alignf_weights, s1.combine

    def alignf_weights(Ks, y_pm):
        w = orig_alignf(Ks, y_pm)
        REC.append({'kind': 'alignf', 'n': len(Ks), 'w': [float(x) for x in np.asarray(w, float)]})
        return w

    def combine(kset, rule, ytr, y_pm, folds, cache):
        out = orig_combine(kset, rule, ytr, y_pm, folds, cache)
        names = list(kset)
        key = {'cka_select': 'cka', 'cv_select': 'cv'}.get(rule)
        REC.append({'kind': 'combine', 'rule': rule, 'names': names, 'scores': {n: float(cache[key][n]) for n in names} if key else None,
                    'detail': dict(out[2])})
        return out

    RB.alignf_weights, s1.combine = alignf_weights, combine
    RB._qrp_recorder = True


def attach_picks(rows, rec):
    """Add the column `picks` (JSON) to the rows of the set arms of one unit: for alignf the unrounded weight of every
    member, for cka_select and cv_select the selected member and the score of every member, for avg the uniform weight.
    Each record is matched to its row and checked against the rounded values the source wrote into `detail`."""
    al = [r for r in rec if r['kind'] == 'alignf']
    cb = [r for r in rec if r['kind'] == 'combine']
    al_rows = [r for r in rows if r['method'].endswith('_alignf')]
    assert len(al) == len(al_rows), (len(al), len(al_rows))
    for r, a in zip(al_rows, al):
        names = SETS[r['method'].split('_')[0]]
        assert len(names) == a['n']
        w = dict(zip(names, a['w']))
        det = json.loads(r['detail']) if r['detail'] else {}
        assert det == {n: round(float(v), 3) for n, v in w.items() if v > 0.02}, (r['method'], det, w)
        r['picks'] = json.dumps({'rule': 'alignf', 'weights': w, 'weight_on_quantum_members': float(sum(v for n, v in w.items() if n in QUANTUM_MEMBERS))})
    for r in rows:
        meth = r['method']
        sname = meth.split('_')[0]
        rule = meth[len(sname) + 1:]
        if sname in SETS and rule in ('avg', 'cka_select', 'cv_select'):
            hit = [c for c in cb if c['rule'] == rule and c['names'] == SETS[sname]]
            assert len(hit) == 1, (meth, len(hit))
            det = json.loads(r['detail']) if r['detail'] else {}
            assert det == hit[0]['detail'], (meth, det, hit[0]['detail'])
            if rule == 'avg':
                r['picks'] = json.dumps({'rule': 'avg', 'weights': {n: 1.0 / len(SETS[sname]) for n in SETS[sname]},
                                         'weight_on_quantum_members': float(sum(1.0 / len(SETS[sname]) for n in SETS[sname] if n in QUANTUM_MEMBERS))})
            else:
                sel = [n for n, v in hit[0]['detail'].items() if v == 1.0]
                assert len(sel) == 1, (meth, hit[0]['detail'])
                r['picks'] = json.dumps({'rule': rule, 'selected': sel[0], 'selected_is_quantum': int(sel[0] in QUANTUM_MEMBERS), 'scores': hit[0]['scores']})
    for r in rows:
        r.setdefault('picks', '')
    return rows


# ----------------------------------------------------------------------------- data of a draw (new patients)
_POOL, _IDS, _DRAWS, STATE = {}, {}, {}, {}


def draws(dset):
    if 'z' not in _DRAWS:
        z = np.load(os.path.join(WORK, 'draws.npz'))
        _DRAWS['z'] = {k: z[k] for k in z.files}
    z = _DRAWS['z']
    return {'train': z[f'{dset}_train'], 'test': z[f'{dset}_test']}


def pool_ids():
    """Row-level identifiers of the pool (study and patient of every row), written by qrp_draws.py outside git."""
    if 'z' not in _IDS:
        z = np.load(os.path.join(WORK, 'pool_ids.npz'))
        _IDS['z'] = {k: z[k] for k in z.files}
    return _IDS['z']


def pool(model):
    if model not in _POOL:
        p = np.load(os.path.join(S5W, POOL_FILE[model]), allow_pickle=True)
        _POOL[model] = {'X': p['X'], 'y': np.asarray(p['y']).astype(int)}
    return _POOL[model]


def draw_blocks(model, dset, d):
    """Embeddings (float32, as the stored loader gives them), insurance labels, study and patient identifiers of the
    training block and of the test block of draw d of a draw set."""
    z, p, ids = draws(dset), pool(model), pool_ids()
    out = []
    for part in ('train', 'test'):
        rows = z[part][d]
        out.append({'X': np.asarray(p['X'][rows], dtype=np.float32), 'y': p['y'][rows], 'study_id': ids['study_id'][rows].astype(np.int64),
                    'subject_id': ids['subject_id'][rows].astype(np.int64)})
    return out


def finding_blocks(g2, blocks, label):
    """The finding label of the two blocks through the source function load_label of results/2026-11_method_chexpert_labels/run.py
    (positive 1.0; negative 0.0 or blank; uncertain rows and rows without a CheXpert match dropped).  Only its reader of the
    seed file (_raw) is replaced, by the rows of the block."""
    orig = g2._raw
    out = []
    try:
        for b in blocks:
            g2._raw = lambda model, seed, b=b: (b['X'], b['study_id'], b['subject_id'], 'pool_draw')
            X, y, info = g2.load_label('pool', -1, label)
            out.append((X, y, info))
    finally:
        g2._raw = orig
    return out


def install_draw_data(m, family, source_blocks):
    """Replace the loader and the split by the rows of a draw.  source_blocks(model, d, label) -> (X_tr, y_tr, X_te, y_te).
    The integer that the source calls `seed` is the draw number d: it still seeds the cross-validation folds, the training
    subsample and the classifiers, and no longer draws a split."""
    data = m['data']

    def load(model, seed, label):
        X_tr, y_tr, X_te, y_te = source_blocks(model, seed, label)
        STATE.update(n_tr=len(y_tr), n=len(y_tr) + len(y_te), model=model, d=seed, label=label)
        return np.concatenate([X_tr, X_te]), np.concatenate([y_tr, y_te]).astype(int)

    def split_blocks(X, y, seed):
        assert len(X) == STATE['n'] == len(y) and seed == STATE['d'], (len(X), STATE, seed)
        n = STATE['n_tr']
        return X[:n], y[:n], X[:0], y[:0], X[n:], y[n:]

    data.split_like_qsvm = split_blocks
    if family == 'b':
        m['RB'].load_xy = load
    elif family == 'fs':
        data.load_xy_model = lambda model, seed: (*load(model, seed, 'insurance'), ['Medicaid_Medicare', 'Private'], f'pool_draw_{seed}')
    else:
        raise ValueError(family)


def new_patient_blocks(m, dset):
    """source_blocks for the draws of new patients of one draw set."""
    def f(model, d, label):
        tr, te = draw_blocks(model, dset, d)
        if label == 'insurance':
            return tr['X'], tr['y'], te['X'], te['y']
        (Xa, ya, _), (Xb, yb, _) = finding_blocks(m['RB'].g2(), [tr, te], label)
        return Xa, ya, Xb, yb
    return f


def stored_split_blocks(m, family):
    """source_blocks that hand the stored split of a stored seed file to the replacement, as if it were a draw: the check
    that the replacement changes nothing else (the scores must equal those of the unmodified source on that seed)."""
    data = m['data']
    orig_split = data.split_like_qsvm
    orig_lxm = data.load_xy_model
    orig_load = m['RB'].load_xy if family == 'b' else (lambda model, seed, label: orig_lxm(model, seed)[:2])

    def f(model, seed, label):
        X, y = orig_load(model, seed, label)
        X_tr, y_tr, _, _, X_te, y_te = orig_split(X, y, seed)
        return X_tr, np.asarray(y_tr), X_te, np.asarray(y_te)
    return f


def install_train_only_scaling(m):
    """Secondary reading: the last scaling step (MinMax to [-1, 1]) fitted on the training rows only.  The source function
    qve/process.py::data_prepare_cv is called with fix_leakage=True instead of False; nothing else changes."""
    data = m['data']
    orig = data.data_prepare_cv

    def data_prepare_cv(n_dim, sample_train, sample_test, fix_leakage=None, **kw):
        return orig(n_dim, sample_train, sample_test, fix_leakage=True, **kw)

    data.data_prepare_cv = data_prepare_cv
