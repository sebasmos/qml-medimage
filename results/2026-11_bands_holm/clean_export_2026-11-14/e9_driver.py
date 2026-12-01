#!/usr/bin/env python
"""e9_driver.py: refit of the band tables from a clean export of origin/main (RUNBOOK.md of this folder).

The fitting and analysis code is not copied and not edited: refit.py, analyze.py and bands_auc.py of the export are
loaded as modules and only their path constants are set, so that nothing is written into the per-row store or the
result folders of the committed run:
  STORE (per-row predictions)  -> $QE9_WORK/store            (cluster only, outside git)
  result folders               -> $QE9_WORK/tables/<folder>  (aggregates)

  refit    rerun|bestcl --model M (--q Q | --fs FS) --seeds S --arm disc|holdout|smoke     (from the export)
  smokecheck                                                                               (from the export)
  analyze  disc holdout pooled20 compare                                                   (from the export)
  auc                                                                                      (from the export)
  env                                                                                      (anywhere)
  collect  --dest DIR      copy the aggregate tables from $QE9_WORK/tables to DIR          (anywhere)
  compare                  clean tables in ./clean_tables against the tracked tables       (from the clone)
Aggregates only are printed or written outside $QE9_WORK/store.
"""
import argparse
import glob
import importlib.util
import os
import shutil
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BH = os.path.dirname(HERE)
RESULTS = os.path.dirname(BH)
ROOT = os.path.dirname(RESULTS)
CLONE = '/orcd/pool/005/sebasmos/code/QML-MedImage-draft'
WORK = os.environ.get('QE9_WORK', '/orcd/pool/005/sebasmos/qe9_clean_refit')
STORE = os.path.join(WORK, 'store')
TAB = os.path.join(WORK, 'tables')
N_BH, N_HOLD, N_AUC = '2026-11_bands_holm', '2026-11_bands_holdout', '2026-11_bands_auc'
T_BH, T_HOLD, T_AUC = (os.path.join(TAB, n) for n in (N_BH, N_HOLD, N_AUC))
PARTS = {('disc', 'rerun'): os.path.join(T_BH, 'refit_rerun_v2', 'parts'),
         ('disc', 'bestcl'): os.path.join(T_BH, 'refit_best_classical', 'parts'),
         ('holdout', 'rerun'): os.path.join(T_HOLD, 'rerun_v2_holdout', 'parts'),
         ('holdout', 'bestcl'): os.path.join(T_HOLD, 'best_classical_holdout', 'parts')}
SMOKE = os.path.join(WORK, 'smoke')
LIMIT = 0.0042          # fixed in RUNBOOK.md: largest allowed change of a cell mean difference, in F1
TOL = 1e-12


def rp(p):
    return os.path.realpath(p)


def under(p, root):
    return rp(p) == rp(root) or rp(p).startswith(rp(root) + os.sep)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def require_export():
    assert not under(ROOT, CLONE), f'this mode must run from the export, not from the clone ({ROOT})'
    assert not os.path.exists(os.path.join(ROOT, '.git')), 'the export must not be a git clone or worktree'
    assert os.environ.get('QE9_EXPORT') and rp(os.environ['QE9_EXPORT']) == rp(ROOT), 'QE9_EXPORT must be the export root'
    assert rp(os.path.expanduser('~/orcd/pool/code/QML-MedImage')) == rp(ROOT), 'path hook not active (PYTHONPATH must hold pyhook)'
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)


def _probe():
    import qml_exact
    from qml_exact import data
    return qml_exact.__file__, data.data_prepare_cv.__code__.co_filename, data.REPO


def provenance():
    """Every project module of this process and of a joblib worker must come from the export."""
    bad = [(n, m.__file__) for n, m in list(sys.modules.items()) if getattr(m, '__file__', None) and under(m.__file__, CLONE)]
    assert not bad, f'modules loaded from the clone: {bad[:5]}'
    import qml_exact
    from qml_exact import data
    here = (qml_exact.__file__, data.data_prepare_cv.__code__.co_filename, data.REPO)
    from joblib import Parallel, delayed
    work = Parallel(n_jobs=2)(delayed(_probe)() for _ in range(2))
    for tup in [here] + list(work):
        assert all(under(p, ROOT) for p in tup), f'project code outside the export: {tup}'
    print(f'provenance ok: qml_exact, data_prepare_cv and REPO resolve to the export in this process and in 2 workers ({here[1]})', flush=True)


def versions():
    import platform
    import scipy
    import sklearn
    cpu = next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), '?')
    print(f'host={platform.node()} cpu="{cpu}" python={platform.python_version()} numpy={np.__version__} scipy={scipy.__version__} '
          f'sklearn={sklearn.__version__} pandas={pd.__version__} pandas_from={os.path.dirname(pd.__file__)} exe={sys.executable}', flush=True)
    print(f'root={ROOT} work={WORK} threads={os.environ.get("OMP_NUM_THREADS")} commit={open(os.path.join(WORK, "export_commit.txt")).read().strip()}', flush=True)


# ----------------------------------------------------------------------------- refit
def do_refit(a):
    require_export()
    versions()
    warnings.filterwarnings('ignore')
    RF = load('bands_refit', os.path.join(BH, 'refit.py'))
    RF.STORE = STORE
    if a.arm == 'smoke':
        a.out = os.path.join(SMOKE, a.kind)
    else:
        a.out = PARTS[(a.arm, a.kind)]
        lo, hi = (0, 9) if a.arm == 'disc' else (10, 19)
        from qml_exact import data
        assert all(lo <= s <= hi for s in data.parse_seeds(a.seeds)), 'seeds do not belong to this arm'
    os.makedirs(a.out, exist_ok=True)
    RF.do_rerun(a) if a.kind == 'rerun' else RF.do_bestcl(a)
    provenance()
    print('refit finished', flush=True)


def do_smokecheck():
    """Smoke parts against the tracked parts of the export: number of differing test F1 values (aggregates only)."""
    require_export()
    pairs = [(os.path.join(SMOKE, 'rerun', 'rad-dino_q4_s0.csv'), os.path.join(BH, 'refit_rerun_v2', 'parts', 'rad-dino_q4_s0.csv')),
             (os.path.join(SMOKE, 'rerun', 'rad-dino_q4_s10.csv'), os.path.join(RESULTS, N_HOLD, 'rerun_v2_holdout', 'parts', 'rad-dino_q4_s10.csv')),
             (os.path.join(SMOKE, 'bestcl', 'rad-dino_fs4_s0.csv'), os.path.join(BH, 'refit_best_classical', 'parts', 'rad-dino_fs4_s0.csv'))]
    for new, old in pairs:
        a, b = pd.read_csv(new), pd.read_csv(old)
        m = a.merge(b, on='classifier', suffixes=('_clean', '_tracked'))
        assert len(m) == len(a) == len(b), (len(m), len(a), len(b))
        d = (m.test_f1_clean - m.test_f1_tracked).abs()
        print(f'smoke {os.path.basename(new)}: {len(m)} fits, {int((d > TOL).sum())} with a different test F1, largest difference {d.max():.4g}', flush=True)
    for arm_kind in ('rerun', 'bestcl'):
        n = len(glob.glob(os.path.join(STORE, 'smoke', arm_kind, '*.npz')))
        print(f'smoke store {arm_kind}: {n} per-row files under {os.path.join(STORE, "smoke")} (cluster only)', flush=True)
    print('smokecheck finished', flush=True)


# ----------------------------------------------------------------------------- analysis
def patched_analyze(A):
    A.STORE, A.HERE, A.HOLD = STORE, T_BH, T_HOLD
    A.PARTS = dict(PARTS)
    A.OUTDIR = {'disc': T_BH, 'holdout': T_HOLD, 'pooled20': T_HOLD}
    assert under(A.RESULTS, ROOT)
    return A


def do_analyze(modes):
    require_export()
    versions()
    os.makedirs(T_BH, exist_ok=True); os.makedirs(T_HOLD, exist_ok=True)
    A = patched_analyze(load('bands_analyze', os.path.join(BH, 'analyze.py')))
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    for mode in modes:
        print(f'== analyze {mode}', flush=True)
        if mode == 'compare':
            A.compare()
        else:
            if mode in ('disc', 'holdout'):
                A.refit_aggregates(mode)
            T, CNT, FL = A.analyse(mode)
            if mode == 'disc':
                A.check_bandc_against_reported(T)
        print(f'analyze {mode} finished', flush=True)


def do_auc():
    """bands_auc.py of the export on the clean refit (secondary): family tables by AUC next to F1."""
    require_export()
    os.makedirs(T_AUC, exist_ok=True)
    B = load('bands_auc_mod', os.path.join(RESULTS, N_AUC, 'bands_auc.py'))
    patched_analyze(B.A)
    B.TRACKED = {'disc': (os.path.join(T_BH, 'cells.csv'), os.path.join(T_BH, 'family_level.csv')),
                 'holdout': (os.path.join(T_HOLD, 'cells.csv'), os.path.join(T_HOLD, 'family_level.csv')),
                 'pooled20': (os.path.join(T_HOLD, 'pooled20_cells.csv'), os.path.join(T_HOLD, 'pooled20_family_level.csv'))}
    out = [[] for _ in range(5)]
    for arm in B.ARMS:
        B.Boot.n_degenerate = 0
        res = B.analyse(arm, False)
        for lst, df in zip(out, res[:5]):
            lst.append(df)
        print(f'auc arm {arm}: {len(res[0])} cell rows, {len(res[1])} family rows, {res[5]}', flush=True)
    for name, lst in zip(('cells.csv', 'family_level.csv', 'counts.csv', 'levels.csv', 'f1_check.csv'), out):
        pd.concat(lst, ignore_index=True).to_csv(os.path.join(T_AUC, name), index=False)
    print('auc finished', flush=True)


def do_env():
    rec, sec = {}, False
    for line in open(os.path.join(RESULTS, 'ENVIRONMENT_qml-medimage.txt')):
        line = line.strip()
        if line.startswith('## '):
            sec = line.startswith('## pip')
        elif sec and '==' in line and not line.startswith('#'):
            k, v = line.split('==', 1)
            rec[k.lower().replace('_', '-')] = v
    now = {}
    for line in subprocess.run([sys.executable, '-m', 'pip', 'list', '--format=freeze'], capture_output=True, text=True).stdout.splitlines():
        if '==' in line:
            k, v = line.split('==', 1)
            now[k.lower().replace('_', '-')] = v
    key = ['numpy', 'scipy', 'scikit-learn', 'pandas', 'joblib', 'threadpoolctl', 'pyarrow']
    rows = [dict(package=k, recorded=rec.get(k, ''), now=now.get(k, ''), same=rec.get(k) == now.get(k), key_package=k in key)
            for k in sorted(set(rec) | set(now)) if k in key or rec.get(k) != now.get(k)]
    E = pd.DataFrame(rows)
    os.makedirs(TAB, exist_ok=True)
    E.to_csv(os.path.join(TAB, 'env_check.csv'), index=False)
    print(f'environment: {len(rec)} recorded pip packages, {len(now)} now, {int((~E.same).sum())} differ; python {sys.version.split()[0]}')
    print(E.to_string())


def do_collect(dest):
    n = 0
    for base, dirs, files in os.walk(TAB, followlinks=False):
        dirs[:] = [d for d in dirs if d != 'parts' and not os.path.islink(os.path.join(base, d))]
        for f in files:
            src = os.path.join(base, f)
            if os.path.islink(src) or not f.endswith(('.csv', '.md', '.tex')):
                continue
            dst = os.path.join(dest, os.path.relpath(src, TAB))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst); n += 1
    print(f'collected {n} aggregate files into {dest}')


# ----------------------------------------------------------------------------- comparison (from the clone, tracked files only)
def keyed(clean, tracked, keys):
    a, b = pd.read_csv(clean), pd.read_csv(tracked)
    keys = [k for k in keys if k in a.columns and k in b.columns]
    for k in keys:
        a[k], b[k] = a[k].astype(str), b[k].astype(str)
    assert not a.duplicated(keys).any() and not b.duplicated(keys).any(), (clean, keys)
    m = a.merge(b, on=keys, suffixes=('_clean', '_tracked'))
    assert len(m) == len(a) == len(b), (clean, len(m), len(a), len(b))
    return m


def do_compare():
    C = os.path.join(HERE, 'clean_tables')
    pair = lambda rel: (os.path.join(C, rel), os.path.join(RESULTS, rel))

    # 1. per-seed values
    rows, byc = [], []
    for arm, kind, rel in [('disc', 'rerun cells (bands A, B)', N_BH + '/refit_rerun_v2/all_results.csv'),
                           ('disc', 'best-classical cells (band C)', N_BH + '/refit_best_classical/all_results.csv'),
                           ('holdout', 'rerun cells (bands A, B)', N_HOLD + '/rerun_v2_holdout/all_results.csv'),
                           ('holdout', 'best-classical cells (band C)', N_HOLD + '/best_classical_holdout/all_results_classical.csv')]:
        m = keyed(*pair(rel), ['model', 'featureset', 'q', 'seed', 'classifier'])
        m['d_f1'] = (m.test_f1_clean - m.test_f1_tracked).abs()
        m['d_auc'] = (m.test_auc_clean - m.test_auc_tracked).abs()
        rows.append(dict(arm=arm, file=rel, kind=kind, rows=len(m), rows_differing_test_f1=int((m.d_f1 > TOL).sum()),
                         share_differing_test_f1=float((m.d_f1 > TOL).mean()), max_abs_diff_test_f1=float(m.d_f1.max()),
                         rows_differing_test_auc=int((m.d_auc > TOL).sum()), rows_test_auc_moved_above_0_001=int((m.d_auc > 1e-3).sum()),
                         max_abs_diff_test_auc=float(m.d_auc.max()),
                         rows_differing_hyperparams=int((m.hyperparams_clean.astype(str) != m.hyperparams_tracked.astype(str)).sum())))
        for clf, g in m.groupby('classifier'):
            byc.append(dict(arm=arm, kind=kind, classifier=clf, rows=len(g), rows_differing_test_f1=int((g.d_f1 > TOL).sum()),
                            max_abs_diff_test_f1=float(g.d_f1.max()), rows_differing_test_auc=int((g.d_auc > TOL).sum()),
                            rows_test_auc_moved_above_0_001=int((g.d_auc > 1e-3).sum()), max_abs_diff_test_auc=float(g.d_auc.max()),
                            rows_differing_hyperparams=int((g.hyperparams_clean.astype(str) != g.hyperparams_tracked.astype(str)).sum())))
    PS, BC = pd.DataFrame(rows), pd.DataFrame(byc)
    PS.to_csv(os.path.join(HERE, 'per_seed_differences.csv'), index=False)
    BC.to_csv(os.path.join(HERE, 'per_seed_differences_by_classifier.csv'), index=False)

    # 1b. test AUC of the unweighted models between runs (descriptive, added 14 Nov 2026 after the results were seen)
    runs = {'clean export refit': os.path.join(C, N_BH, 'refit_rerun_v2', 'all_results.csv'),
            'tracked refit': os.path.join(RESULTS, N_BH, 'refit_rerun_v2', 'all_results.csv'),
            'reported run': os.path.join(RESULTS, '2026-11_rerun_v2', 'all_results.csv')}
    ui = []
    for x, y in [('clean export refit', 'tracked refit'), ('tracked refit', 'reported run'), ('clean export refit', 'reported run')]:
        m = keyed(runs[x], runs[y], ['model', 'q', 'seed', 'classifier'])
        m['d_auc'] = (m.test_auc_clean - m.test_auc_tracked).abs(); m['d_f1'] = (m.test_f1_clean - m.test_f1_tracked).abs()
        for clf in ['svm_linear_unbal', 'qsvm_unbal', 'svm_rbf_unbal', 'svm_linear_bal', 'qsvm_bal', 'svm_rbf_bal']:
            g = m[m.classifier == clf]; big = g[g.d_auc > 1e-3]
            ui.append(dict(run_a=x, run_b=y, seeds='0 to 9', classifier=clf, fits=len(g), fits_test_f1_differs=int((g.d_f1 > TOL).sum()),
                           fits_test_auc_moved_above_0_001=len(big), max_abs_diff_test_auc=float(g.d_auc.max()),
                           of_those_no_positive_prediction_in_both_runs=int(((big.n_pred_pos_clean == 0) & (big.n_pred_pos_tracked == 0)).sum()),
                           mean_test_auc_run_a=float(g.test_auc_clean.mean()), mean_test_auc_run_b=float(g.test_auc_tracked.mean())))
    UI = pd.DataFrame(ui)
    UI.to_csv(os.path.join(HERE, 'auc_instability_unweighted.csv'), index=False)

    # 2. cells and 3. families, per arm
    cellrows, famrows, changed = [], [], []
    for arm, cells, fam in [('disc', N_BH + '/cells.csv', N_BH + '/family_level.csv'), ('holdout', N_HOLD + '/cells.csv', N_HOLD + '/family_level.csv'),
                            ('pooled20', N_HOLD + '/pooled20_cells.csv', N_HOLD + '/pooled20_family_level.csv')]:
        m = keyed(*pair(cells), ['family', 'model', 'q', 'quantum'])
        m['abs_change_delta'] = (m.delta_mean_clean - m.delta_mean_tracked).abs()
        for f, g in m.groupby('family', sort=False):
            r = dict(arm=arm, family=f, n_cells=len(g), cells_with_changed_delta=int((g.abs_change_delta > TOL).sum()),
                     max_abs_change_delta=float(g.abs_change_delta.max()), cells_above_limit=int((g.abs_change_delta > LIMIT).sum()))
            for v in ('verdict_raw', 'verdict_holm'):
                r[v + '_changed'] = int((g[v + '_clean'] != g[v + '_tracked']).sum())
                for side in ('tracked', 'clean'):
                    r[f'ahead_{v[8:]}_{side}'] = int((g[f'{v}_{side}'] == 'ahead').sum())
                    r[f'behind_{v[8:]}_{side}'] = int((g[f'{v}_{side}'] == 'behind').sum())
            for side in ('tracked', 'clean'):
                r[f'two90_above_{side}'] = int((g[f'two_lo90_{side}'] > 0).sum()); r[f'two90_below_{side}'] = int((g[f'two_hi90_{side}'] < 0).sum())
            cellrows.append(r)
        ch = m[(m.verdict_raw_clean != m.verdict_raw_tracked) | (m.verdict_holm_clean != m.verdict_holm_tracked) | (m.abs_change_delta > LIMIT)]
        for _, x in ch.iterrows():
            changed.append(dict(arm=arm, family=x.family, model=x.model, q=x.q, quantum=x.quantum, delta_mean_tracked=x.delta_mean_tracked,
                                delta_mean_clean=x.delta_mean_clean, abs_change_delta=x.abs_change_delta,
                                p_signflip_tracked=x.p_signflip_two_sided_tracked, p_signflip_clean=x.p_signflip_two_sided_clean,
                                verdict_raw_tracked=x.verdict_raw_tracked, verdict_raw_clean=x.verdict_raw_clean,
                                verdict_holm_tracked=x.verdict_holm_tracked, verdict_holm_clean=x.verdict_holm_clean))
        F = keyed(*pair(fam), ['family'])
        for _, x in F.iterrows():
            famrows.append(dict(arm=arm, family=x.family, headline=bool(x.headline_tracked), n_cells=int(x.n_cells_tracked),
                                mean_delta_tracked=x.mean_delta_tracked, mean_delta_clean=x.mean_delta_clean,
                                abs_change_mean_delta=abs(x.mean_delta_clean - x.mean_delta_tracked),
                                two_lo90_tracked=x.two_lo90_tracked, two_hi90_tracked=x.two_hi90_tracked, two_lo90_clean=x.two_lo90_clean, two_hi90_clean=x.two_hi90_clean,
                                wins_tracked=int(x.wins_tracked), wins_clean=int(x.wins_clean),
                                p_holm_band_tracked=x.p_holm_band_tracked, p_holm_band_clean=x.p_holm_band_clean,
                                verdict_tracked=x.verdict_tracked, verdict_clean=x.verdict_clean, verdict_changed=bool(x.verdict_tracked != x.verdict_clean)))
    CE, FA = pd.DataFrame(cellrows), pd.DataFrame(famrows)
    CH = pd.DataFrame(changed, columns=['arm', 'family', 'model', 'q', 'quantum', 'delta_mean_tracked', 'delta_mean_clean', 'abs_change_delta', 'p_signflip_tracked',
                                        'p_signflip_clean', 'verdict_raw_tracked', 'verdict_raw_clean', 'verdict_holm_tracked', 'verdict_holm_clean'])
    CE.to_csv(os.path.join(HERE, 'cell_changes.csv'), index=False)
    CH.to_csv(os.path.join(HERE, 'changed_cells.csv'), index=False)
    FA.to_csv(os.path.join(HERE, 'family_verdicts.csv'), index=False)

    # 4. replication table of the two arms
    R = keyed(*pair(N_HOLD + '/replication.csv'), ['family'])
    RP = pd.DataFrame([dict(family=x.family, headline=bool(x.headline_tracked), R1_tracked=bool(x.R1_tracked), R1_clean=bool(x.R1_clean), R2_tracked=bool(x.R2_tracked),
                            R2_clean=bool(x.R2_clean), replicates_tracked=bool(x.replicates_tracked), replicates_clean=bool(x.replicates_clean),
                            changed=bool((x.R1_tracked != x.R1_clean) or (x.R2_tracked != x.R2_clean))) for _, x in R.iterrows()])
    RP.to_csv(os.path.join(HERE, 'replication_check.csv'), index=False)

    # 5. AUC tables (secondary), if they were produced
    AU = None
    if os.path.exists(os.path.join(C, N_AUC, 'family_level.csv')):
        m = keyed(*pair(N_AUC + '/family_level.csv'), ['arm', 'metric', 'family'])
        AU = pd.DataFrame([dict(arm=x.arm, metric=x.metric, family=x.family, mean_delta_tracked=x.mean_delta_tracked, mean_delta_clean=x.mean_delta_clean,
                                abs_change_mean_delta=abs(x.mean_delta_clean - x.mean_delta_tracked), two_lo90_tracked=x.two_lo90_tracked, two_hi90_tracked=x.two_hi90_tracked,
                                two_lo90_clean=x.two_lo90_clean, two_hi90_clean=x.two_hi90_clean, p_holm_band_tracked=x.p_holm_band_tracked,
                                p_holm_band_clean=x.p_holm_band_clean, verdict_tracked=x.verdict_tracked, verdict_clean=x.verdict_clean,
                                verdict_changed=bool(x.verdict_tracked != x.verdict_clean)) for _, x in m.iterrows()])
        AU.to_csv(os.path.join(HERE, 'auc_family_verdicts.csv'), index=False)

    # 6. the fixed rule
    dec = []
    for arm in ['disc', 'holdout', 'pooled20']:
        ce, fa = CE[CE.arm == arm], FA[FA.arm == arm]
        mx, nch = float(ce.max_abs_change_delta.max()), int(fa.verdict_changed.sum())
        out = 'not reproduced' if nch else ('reproduced' if mx <= LIMIT else 'family verdicts reproduced, cell limit exceeded')
        dec.append(dict(scope=arm, role='primary' if arm == 'disc' else 'secondary', families=len(fa), family_verdicts_changed=nch,
                        headline_family_verdicts_changed=int(fa[fa.headline].verdict_changed.sum()), cells=int(ce.n_cells.sum()),
                        cells_with_changed_delta=int(ce.cells_with_changed_delta.sum()), max_abs_change_cell_delta=mx,
                        family_of_max=ce.loc[ce.max_abs_change_delta.idxmax(), 'family'], limit=LIMIT, cells_above_limit=int(ce.cells_above_limit.sum()),
                        raw_cell_verdicts_changed=int(ce.verdict_raw_changed.sum()), holm_cell_verdicts_changed=int(ce.verdict_holm_changed.sum()), outcome=out))
    dec.append(dict(scope='replication table (R1, R2 per family)', role='secondary', families=len(RP), family_verdicts_changed=int(RP.changed.sum()),
                    headline_family_verdicts_changed=int(RP[RP.headline].changed.sum()), outcome='not reproduced' if RP.changed.any() else 'reproduced'))
    if AU is not None:
        for met in ['f1', 'auc']:
            g = AU[AU.metric == met]
            dec.append(dict(scope=f'bands_auc family table, metric {met}, three seed sets', role='secondary', families=len(g),
                            family_verdicts_changed=int(g.verdict_changed.sum()), outcome='not reproduced' if g.verdict_changed.any() else 'reproduced'))
    D = pd.DataFrame(dec)
    D.to_csv(os.path.join(HERE, 'decision.csv'), index=False)
    # 7. summary.md, generated from the tables above
    L = ['# Clean-export refit against the tracked band tables (generated by e9_driver.py compare, aggregates only)', '',
         'Tracked = the refit tables of `results/2026-11_bands_holm` and `results/2026-11_bands_holdout`. Clean = the refit from the export.',
         'Difference = quantum minus comparator, test F1; interval = two-level 90 percent; p = Holm-adjusted sign-flip p in the band.', '',
         '## Fixed rule', '', '| Scope | Role | Family verdicts changed | Cells with a changed mean | Largest change of a cell mean | Family | Cells above 0.0042 | Raw cell verdicts changed | Holm cell verdicts changed | Outcome |',
         '|---|---|---|---|---|---|---|---|---|---|']
    f = lambda v, fmt='{:.0f}': '' if pd.isna(v) else fmt.format(v)
    for _, x in D.iterrows():
        L.append(f'| {x.scope} | {x.role} | {x.family_verdicts_changed} of {x.families} | {f(x.get("cells_with_changed_delta"))}{" of " + f(x.cells) if not pd.isna(x.get("cells")) else ""} | '
                 f'{f(x.get("max_abs_change_cell_delta"), "{:.4f}")} | {"" if pd.isna(x.get("family_of_max")) else x.family_of_max} | {f(x.get("cells_above_limit"))} | '
                 f'{f(x.get("raw_cell_verdicts_changed"))} | {f(x.get("holm_cell_verdicts_changed"))} | {x.outcome} |')
    L += ['', '## Per-seed test F1 values that differ', '', '| Seeds | Cells | Fits | Test F1 differs | Share | Largest difference | Tuned setting differs |', '|---|---|---|---|---|---|---|']
    for _, x in PS.iterrows():
        L.append(f'| {"0 to 9" if x.arm == "disc" else "10 to 19"} | {x.kind} | {x.rows} | {x.rows_differing_test_f1} | {100 * x.share_differing_test_f1:.1f} percent | {x.max_abs_diff_test_f1:.4f} | {x.rows_differing_hyperparams} |')
    names = {'disc': 'seeds 0 to 9 (primary)', 'holdout': 'seeds 10 to 19', 'pooled20': 'pooled 20 seeds'}
    for arm in ['disc', 'holdout', 'pooled20']:
        L += ['', f'## Families, {names[arm]}', '', '| Family | Tracked: mean (interval), p, verdict | Clean: mean (interval), p, verdict | Cells changed | Largest cell change | Raw verdicts changed | Holm verdicts changed |', '|---|---|---|---|---|---|---|']
        for _, x in FA[FA.arm == arm].iterrows():
            c = CE[(CE.arm == arm) & (CE.family == x.family)].iloc[0]
            L.append(f'| {x.family}{" (headline)" if x.headline else ""} | {x.mean_delta_tracked:+.4f} ({x.two_lo90_tracked:+.4f} to {x.two_hi90_tracked:+.4f}), p {x.p_holm_band_tracked:.3f}, {x.verdict_tracked} | '
                     f'{x.mean_delta_clean:+.4f} ({x.two_lo90_clean:+.4f} to {x.two_hi90_clean:+.4f}), p {x.p_holm_band_clean:.3f}, {x.verdict_clean} | {c.cells_with_changed_delta} of {c.n_cells} | '
                     f'{c.max_abs_change_delta:.4f} | {c.verdict_raw_changed} | {c.verdict_holm_changed} |')
    L += ['', '## Cells with a changed raw or Holm verdict, or a mean that moved by more than 0.0042', '', '| Seeds | Family | Encoder | q | Quantum variant | Tracked mean, raw p | Clean mean, raw p | Change | Raw verdict | Holm verdict |', '|---|---|---|---|---|---|---|---|---|---|']
    for _, x in CH.iterrows():
        L.append(f'| {names[x.arm]} | {x.family} | {x.model} | {x.q} | {x.quantum} | {x.delta_mean_tracked:+.4f}, {x.p_signflip_tracked:.3f} | {x.delta_mean_clean:+.4f}, {x.p_signflip_clean:.3f} | {x.abs_change_delta:.4f} | '
                 f'{x.verdict_raw_tracked} -> {x.verdict_raw_clean} | {x.verdict_holm_tracked} -> {x.verdict_holm_clean} |')
    with open(os.path.join(HERE, 'summary.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')

    pd.set_option('display.width', 250, 'display.max_columns', 60, 'display.max_rows', 200)
    for name, df in (('per_seed_differences', PS), ('auc_instability_unweighted', UI), ('per_seed_differences_by_classifier', BC[BC.rows_differing_test_f1 > 0]), ('cell_changes', CE),
                     ('changed_cells', CH), ('family_verdicts', FA), ('replication_check', RP), ('auc_family_verdicts (changed or first rows)', AU), ('decision', D)):
        print(f'\n== {name}')
        print('none' if df is None else df.to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='mode', required=True)
    r = sub.add_parser('refit')
    r.add_argument('kind', choices=['rerun', 'bestcl'])
    r.add_argument('--model', required=True)
    r.add_argument('--q', type=int)
    r.add_argument('--fs')
    r.add_argument('--seeds', required=True)
    r.add_argument('--arm', required=True, choices=['disc', 'holdout', 'smoke'])
    r.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    sub.add_parser('smokecheck')
    z = sub.add_parser('analyze')
    z.add_argument('modes', nargs='+', choices=['disc', 'holdout', 'pooled20', 'compare'])
    sub.add_parser('auc')
    sub.add_parser('env')
    c = sub.add_parser('collect')
    c.add_argument('--dest', required=True)
    sub.add_parser('compare')
    a = ap.parse_args()
    if a.mode == 'refit':
        do_refit(a)
    elif a.mode == 'smokecheck':
        do_smokecheck()
    elif a.mode == 'analyze':
        do_analyze(a.modes)
    elif a.mode == 'auc':
        do_auc()
    elif a.mode == 'env':
        do_env()
    elif a.mode == 'collect':
        do_collect(a.dest)
    else:
        do_compare()
