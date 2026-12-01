#!/usr/bin/env python
"""
qrp_run.py -- results/2026-11_candidate_leads_new_data: one job = a list of units, one output file.

A unit is one call of the source function of its family on one data unit:
  family b    run_b.one_seed (all arms of the hybrid study in one call) and, for q <= 12 and training subsample 0,
              run_c7m.one_seed (the structure-matched classical set of control H2)
  family fs   the stored finite-shot worker fs_run.run_s through fsl_run.py, with no sampled kernels: its exact
              kernel arm (q_exact) and its tuned RBF SVM (rbf_cv), 128 qubits, bandwidth rule
  family pub  run_b.one_seed after run_b_public.py replaced the loader (DYRK1A, 64 qubits)
and a mode:
  stored          the unmodified source on a stored seed file (pipeline check, compared with the stored part files)
  stored_as_draw  the same stored split handed to the data replacement of this folder as if it were a draw (check that
                  the replacement changes nothing else)
  draw            a draw of patients that are in none of the stored subsets (a draw set of qrp_draws.py); d is the draw number
  public          a split seed of the public data that is in no stored table; d is the seed
and a scaling: source (as stored: MinMax fitted on training plus test rows) or train_only (MinMax on training rows).

  python qrp_run.py --job NAME --units FILE [--out DIR]

Units file: one unit per line, tab separated: job family mode scaling dset model q label ntrain sub d (spaces of the label as _;
dset is the draw set B7, A20 or C20 of qrp_draws.py in mode draw and - otherwise);
the lines of the job named by --job are run.
All units of a job share family, mode, scaling and draw set (the replacements are process wide).
The output file <out>/<job>.csv is rewritten atomically after every unit, and a restarted job skips the units that are
in it.  It holds test metrics per arm, the selected member and the unrounded weights of the selecting and weighting
arms, and nothing per patient.
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np
import pandas as pd

import qrp_common as Q

KEY = ['family', 'mode', 'scaling', 'dset', 'model', 'q', 'label', 'ntrain_arg', 'sub', 'd']


def read_units(path, job):
    out = []
    for line in open(path):
        if not line.strip():
            continue
        f = line.rstrip('\n').split('\t')
        if f[0] != job:
            continue
        f = f[1:]
        out.append(dict(family=f[0], mode=f[1], scaling=f[2], dset=f[3], model=f[4], q=int(f[5]), label=f[6].replace('_', ' '), ntrain_arg=int(f[7]), sub=int(f[8]), d=int(f[9])))
    return out


def ukey(u):
    return tuple(str(u[k]) for k in KEY)


def write_atomic(df, dest):
    tmp = dest + f'.tmp{os.getpid()}'
    df.to_csv(tmp, index=False)
    os.replace(tmp, dest)


def rename(rows, src):
    out = []
    for r in rows:
        r = dict(r)
        r['method_family'] = r.pop('family', '')
        r['n_train'] = r.pop('ntrain')
        r.pop('draw', None); r.pop('seed', None); r.pop('model', None); r.pop('q', None); r.pop('label', None)
        r['src'] = src
        out.append(r)
    return out


def run_b_unit(u, m):
    a = argparse.Namespace(label=u['label'], planted='none', ntrain=u['ntrain_arg'], draw=u['sub'], flip=0.10)
    Q.REC.clear()
    rows, _ = m['RB'].one_seed(u['model'], u['q'], u['d'], a)
    assert rows, 'no rows'
    out = rename(Q.attach_picks(rows, list(Q.REC)), 'run_b')
    if u['family'] == 'b' and u['q'] <= 12 and u['sub'] == 0:
        Q.REC.clear()
        rows2 = m['RC'].one_seed(u['model'], u['q'], u['d'], a)
        out += rename(Q.attach_picks(rows2, list(Q.REC)), 'run_c7m')
    return out


def run_fs_unit(u, m, n_jobs):
    fsl, fs = m['fsl'], m['fs']
    assert u['model'] == 'rad-dino' and u['q'] == 128 and fs.ENCODERS[0] == 'rad-dino' and fs.CELLS[7] == (128, fsl.RULE) and fs.SHOTS == []
    # Deviation 1 (PREREGISTRATION.md): the source decodes its task index with its list of 10 seeds, so draw numbers 10 to 19
    # (draw set C20) decoded to another cell; the list is lengthened for this call only (unchanged for draws 0 to 9) and restored.
    seeds0 = fs.SEEDS
    fs.SEEDS = list(range(max(len(seeds0), u['d'] + 1)))
    task = fsl.task_of(0, 7, u['d'])
    e, rest = divmod(task, len(fs.CELLS) * len(fs.SEEDS))
    assert (e, *divmod(rest, len(fs.SEEDS))) == (0, 7, u['d']), 'task index decodes to another unit'
    tmp = tempfile.mkdtemp(prefix='qrp_fs_')
    try:
        fs.run_s(task, tmp, n_jobs, False)
        tag = f"rad-dino_q128_brule_s{u['d']}"
        s = pd.read_csv(os.path.join(tmp, f'S_{tag}.csv'))
        k = pd.read_csv(os.path.join(tmp, f'K_{tag}.csv')).iloc[0]
    finally:
        fs.SEEDS = seeds0
        shutil.rmtree(tmp, ignore_errors=True)
    out = []
    for _, r in s.iterrows():
        out.append({'method': r['arm'], 'method_family': 'quantum' if r['arm'].startswith('q_') else 'classical', 'f1': float(r['test_f1']), 'auc': float(r['test_auc']),
                    'npp': int(r['n_pred_pos']), 'n_train': int(r['n_train']), 'n_test': int(r['n_test']), 'test_pos': int(r['test_pos']), 'detail': str(r['hyperparams']),
                    'picks': '', 'src': 'fs_run', 'kernel_method': str(k['kernel_method']), 't_kernel_s': float(k['t_kernel_s']), 'conv_warn': int(r['conv_warn'])})
    return out


def main():
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('--job', required=True)
    ap.add_argument('--units', required=True)
    ap.add_argument('--out', default=os.path.join(Q.WORK, 'parts'))
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    a = ap.parse_args()
    units = read_units(a.units, a.job)
    assert units, f'no unit of job {a.job} in {a.units}'
    fam, mode, scaling, dset = ({u[k] for u in units} for k in ('family', 'mode', 'scaling', 'dset'))
    assert len(fam) == len(mode) == len(scaling) == len(dset) == 1, 'a job holds one family, one mode, one scaling and one draw set'
    fam, mode, scaling, dset = fam.pop(), mode.pop(), scaling.pop(), dset.pop()
    assert (mode == 'draw') == (dset in Q.DSETS), (mode, dset)
    assert scaling in Q.SCALINGS and mode in ('stored', 'stored_as_draw', 'draw', 'public')
    assert (fam == 'pub') == (mode == 'public') or (fam == 'pub' and mode == 'stored')
    os.makedirs(a.out, exist_ok=True)
    dest = os.path.join(a.out, f'{a.job}.csv')
    have = pd.read_csv(dest, dtype={'detail': str, 'picks': str}, keep_default_na=False) if os.path.exists(dest) else pd.DataFrame()
    done = set(tuple(str(x) for x in t) for t in have[KEY].drop_duplicates().itertuples(index=False)) if len(have) else set()
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=Q.REPO, capture_output=True, text=True).stdout.strip()
    host = socket.gethostname()
    print(f'job={a.job} units={len(units)} done={len(done)} family={fam} mode={mode} scaling={scaling} dset={dset} host={host} commit={commit} n_jobs={a.n_jobs} out={dest}', flush=True)
    todo = [u for u in units if ukey(u) not in done]
    if not todo:
        print('all units present', flush=True)
        return
    m = Q.source(fam)
    if fam in ('b', 'pub'):
        Q.install_recorder(m)
    if mode == 'stored_as_draw':
        Q.install_draw_data(m, fam, Q.stored_split_blocks(m, fam))
    elif mode == 'draw':
        Q.install_draw_data(m, fam, Q.new_patient_blocks(m, dset))
    if scaling == 'train_only':
        Q.install_train_only_scaling(m)
    frames = [have] if len(have) else []
    for u in todo:
        t0 = time.time()
        rows = run_fs_unit(u, m, a.n_jobs) if fam == 'fs' else run_b_unit(u, m)
        wall = time.time() - t0
        df = pd.DataFrame(rows)
        for k in KEY:
            df[k] = u[k]
        df['job'], df['wall_s'], df['host'], df['commit'] = a.job, round(wall, 1), host, commit
        frames.append(df)
        write_atomic(pd.concat(frames, ignore_index=True), dest)
        print(f'unit done {ukey(u)} rows={len(df)} wall={wall:.0f}s', flush=True)
    print('job done', flush=True)


if __name__ == '__main__':
    main()
