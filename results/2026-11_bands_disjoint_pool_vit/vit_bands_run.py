#!/usr/bin/env python
"""vit_bands_run.py: Tier 1b ViT-B/32 band runs on the 18 patient-disjoint subsets.

Imports results/2026-11_bands_disjoint_pool/dp_run.py directly without editing it,
registers vit-patch32-cls -> work/s5_scale/pool_vit-patch32-cls.npz, verifies
3-encoder partition alignment against step0_partition_check.json, and writes
414 aggregate unit CSVs (396 cell + 18 full) to parts/.
"""
import argparse
import fcntl
import importlib.util
import json
import os
import platform
import sys
import warnings

N_THREADS = int(os.environ.get('SLURM_CPUS_PER_TASK', '8'))
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
DP_DIR = os.path.join(RESULTS, '2026-11_bands_disjoint_pool')

spec = importlib.util.spec_from_file_location('dp_run', os.path.join(DP_DIR, 'dp_run.py'))
dp_run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dp_run)

MODEL_KEY = 'vit-patch32-cls'
dp_run.POOL_FILES[MODEL_KEY] = 'pool_vit-patch32-cls.npz'


def verify_three_encoder_partition(out_dir):
    out_json = os.path.join(out_dir, 'step3_vit_partition_check.json')
    if os.path.exists(out_json):
        return
    ref_path = os.path.join(DP_DIR, 'step0_partition_check.json')
    with open(ref_path) as f:
        ref = json.load(f)

    p_ms = np.load(os.path.join(dp_run.POOL_DIR, dp_run.POOL_FILES['medsiglip-v2']))
    p_rd = np.load(os.path.join(dp_run.POOL_DIR, dp_run.POOL_FILES['rad-dino']))
    p_vt = np.load(os.path.join(dp_run.POOL_DIR, dp_run.POOL_FILES[MODEL_KEY]))

    assert p_vt['X'].shape == (dp_run.N_POOL, 768), f"unexpected ViT shape: {p_vt['X'].shape}"
    assert np.isfinite(p_vt['X']).all(), 'non-finite values in pool_vit-patch32-cls.npz'
    assert np.array_equal(p_ms['y'], p_vt['y']) and np.array_equal(p_rd['y'], p_vt['y'])
    assert np.array_equal(p_ms['dicom_id'], p_vt['dicom_id']) and np.array_equal(p_rd['dicom_id'], p_vt['dicom_id'])

    subsets = dp_run.make_subsets(dp_run.N_POOL)
    prevs = [float(p_vt['y'][idx].mean()) for idx in subsets]
    assert round(min(prevs), 6) == ref['subset_pos_rate_min']
    assert round(max(prevs), 6) == ref['subset_pos_rate_max']

    rec = {
        **ref,
        'encoders': ['medsiglip-v2', 'rad-dino', MODEL_KEY],
        'vit_dim': int(p_vt['X'].shape[1]),
        'matches_2enc_partition_json': True,
    }
    os.makedirs(out_dir, exist_ok=True)
    tmp = out_json + f'.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(rec, f, indent=2)
    os.replace(tmp, out_json)
    print('3-encoder partition alignment verified against step0_partition_check.json', flush=True)


def run_vit_task(task_id, n_jobs, out_dir):
    assert 0 <= task_id < 30, f'task_id out of range 0..29: {task_id}'
    if task_id < 6:
        subset_ids = list(range(task_id * 3, (task_id + 1) * 3))
        dp_run.run_cell(MODEL_KEY, dp_run.QS_SMALL, subset_ids, dp_run.PREPS, n_jobs, out_dir)
    elif task_id < 24:
        k = task_id - 6
        dp_run.run_cell(MODEL_KEY, [16], [k], dp_run.PREPS, n_jobs, out_dir)
    else:
        chunk = task_id - 24
        subset_ids = list(range(chunk * 3, (chunk + 1) * 3))
        dp_run.run_full(MODEL_KEY, subset_ids, n_jobs, out_dir)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=int, required=True, help='0..29')
    ap.add_argument('--n_jobs', type=int, default=N_THREADS)
    a = ap.parse_args()

    parts_dir = os.path.join(HERE, 'parts')
    os.makedirs(parts_dir, exist_ok=True)
    with open(os.path.join(parts_dir, '.part_chk.lock'), 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        verify_three_encoder_partition(parts_dir)

    print(f'vit_bands_run task={a.task} host={platform.node()} n_jobs={a.n_jobs}', flush=True)
    run_vit_task(a.task, a.n_jobs, parts_dir)
    print(f'vit_bands_run task={a.task} finished', flush=True)
