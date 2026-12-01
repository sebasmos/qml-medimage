#!/usr/bin/env python3
"""ext_run.py: modular per-unit runner for results/2026-11_favourable_regime_controls_ext/.

Writes ONE atomic JSON file per (stage, design, model, q, unit_index) under <out>/<stage>/.
Skips already-finished valid JSON files cleanly so preempted/requeued Slurm tasks resume.
Zero per-row identifiers, embeddings, labels, kernels, or predictions are written or printed.

Examples:
  python ext_run.py --selftest
  python ext_run.py --smoke --backend cpu --n-jobs 4
  python ext_run.py --stage pca_mlp_s4 --units-file pilot_units.json --pilot-key pilot_20_units \\
      --backend gpu --out pilots/gpu_pilot/gpu --machine orcd
  python ext_run.py --stage full_hgb_rt --assignments unit_assignments.csv --machine orcd \\
      --task 0 --n-tasks 20 --backend cpu --n-jobs 4
"""
import argparse
import csv
import gc
import json
import os
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ext_common as C  # noqa: E402


def _is_valid_done(path, stage, unit_id):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    try:
        with open(path, 'r', encoding='utf-8') as f:
            d = json.load(f)
        return (
            d.get('schema_version') == 1
            and d.get('stage') == stage
            and d.get('unit_id') == unit_id
            and isinstance(d.get('scores'), dict)
            and 'acc' in d['scores']
            and 'cv_acc' in d['scores']
        )
    except Exception:
        return False


def _detect_machine(explicit):
    if explicit:
        return explicit
    host = socket.gethostname()
    if 'mit-critical-data' in host or host.startswith('brev'):
        return 'mit-critical-data-1'
    return 'orcd'


def _gpu_info(use_gpu):
    if not use_gpu:
        return 0, ''
    import torch
    if not torch.cuda.is_available():
        return 0, ''
    return 1, str(torch.cuda.get_device_name(0))


def run_one_unit(stage, unit_id, backend, n_jobs, out_dir, machine, data_base=None, pool_dir=None,
                 overwrite=False, commit_hash=None, code_hash=None):
    assert stage in C.STAGES, f'unknown stage: {stage}'
    meta = C.STAGE_META[stage]
    if backend == 'gpu' and not meta['gpu_capable']:
        raise ValueError(f'stage {stage} is CPU-only; GPU backend is not allowed')

    design, model_key, q, idx = C.parse_unit_id(unit_id)
    canon_id = C.format_unit_id(design, model_key, q, idx)
    dest = C.part_path(out_dir, stage, design, model_key, q, idx)
    os.makedirs(os.path.dirname(dest), exist_ok=True)

    if not overwrite and _is_valid_done(dest, stage, canon_id):
        print(f'skip (done): {stage} {os.path.basename(dest)}', flush=True)
        return None

    t0 = time.time()
    unit = C.build_unit(design, model_key, q, idx, data_base=data_base, pool_dir=pool_dir)
    gpu_used, gpu_name = _gpu_info(backend == 'gpu')

    if unit['degenerate']:
        res = {
            'hyperparams': {},
            'scores': {'cv_acc': float('nan'), 'acc': float('nan'), 'bacc': float('nan'),
                       'f1': float('nan'), 'auc': float('nan')},
            'diagnostics': {'degenerate': 1},
            'sec_cv': 0.0,
            'sec_refit': 0.0,
        }
        backend_label = 'gpu_fp64' if backend == 'gpu' else 'cpu_sklearn'
    elif stage == 'full_hgb_rt':
        res = C.run_full_hgb_rt(unit, n_jobs)
        backend_label = 'cpu_sklearn'
    elif backend == 'gpu':
        res = C.run_mlp_gpu(stage, unit, device='cuda')
        backend_label = 'gpu_fp64'
    else:
        res = C.run_mlp_cpu(stage, unit, n_jobs)
        backend_label = 'cpu_sklearn'

    elapsed_s = round(time.time() - t0, 3)
    record = {
        'schema_version': 1,
        'stage': stage,
        'design': design,
        'prep': 'train_only',
        'variant': C.VARIANT,
        'model': unit['model'],
        'model_key': model_key,
        'q': int(q),
        'unit_index': int(idx),
        'unit_id': canon_id,
        'label': 'huang',
        'shuffle_seed': unit['shuffle_seed'],
        'n_train': int(unit['n_train']),
        'n_test': int(unit['n_test']),
        'pos_frac_train': float(unit['pos_frac_train']),
        'pos_frac_test': float(unit['pos_frac_test']),
        'test_rows_outside_range': int(unit['test_rows_outside_range']),
        'max_abs_test_angle': float(unit['max_abs_test_angle']),
        'degenerate': int(unit['degenerate']),
        'host': socket.gethostname(),
        'machine': machine,
        'backend': backend_label,
        'gpu_used': int(gpu_used),
        'gpu_name': gpu_name,
        'cpu_threads': int(n_jobs),
        'git_commit': commit_hash or C.git_commit_hash(),
        'code_md5': code_hash or C.code_md5(),
        'elapsed_s': elapsed_s,
        'sec_prep': float(unit['sec_prep']),
        'sec_cv': float(res['sec_cv']),
        'sec_refit': float(res['sec_refit']),
        'hyperparams': res['hyperparams'],
        'scores': res['scores'],
        'diagnostics': res['diagnostics'],
    }
    tmp = f'{dest}.tmp.{os.getpid()}.{time.time_ns()}'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=2, sort_keys=True)
    os.replace(tmp, dest)
    print(
        f'done {stage} {canon_id} | backend={backend_label} host={record["host"]} '
        f'threads={n_jobs} gpu={gpu_used} | cv={record["scores"]["cv_acc"]:.4f} '
        f'acc={record["scores"]["acc"]:.4f} | prep={record["sec_prep"]:.1f}s '
        f'cv={record["sec_cv"]:.1f}s refit={record["sec_refit"]:.1f}s tot={elapsed_s:.1f}s',
        flush=True,
    )
    del unit
    gc.collect()
    return record


def _load_units_from_args(a):
    if a.units:
        return [u.strip() for u in a.units.split(',') if u.strip()]
    if a.units_file:
        if a.units_file.endswith('.json'):
            with open(a.units_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return list(data[a.pilot_key]) if isinstance(data, dict) else list(data)
        with open(a.units_file, 'r', encoding='utf-8') as f:
            return [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith('#')]
    if a.assignments:
        rows = []
        with open(a.assignments, 'r', encoding='utf-8', newline='') as f:
            for r in csv.DictReader(f):
                if r['stage'] != a.stage:
                    continue
                if a.machine and r['machine'] != a.machine:
                    continue
                if a.design and r['design'] != a.design:
                    continue
                if a.partition_tag and r.get('partition_tag', '') != a.partition_tag:
                    continue
                rows.append(r['unit_id'])
        return rows
    if a.design:
        return C.all_units_for_design(a.design)
    return C.all_units_both_designs()


def run_smoke(backend, n_jobs, machine, data_base=None, pool_dir=None):
    """Run 2 lightweight smoke units (one s20, one g18) and cross-check Phase 1 features/labels/s0."""
    import pandas as pd
    C.selftest(device='cuda' if backend == 'gpu' else 'cpu')
    smoke_dir = os.path.join(HERE, 'smoke')
    fdp_parts = os.path.join(C.RESULTS, '2026-11_favourable_regime_disjoint_pool', 'parts')

    checks = [
        ('s20:rad-dino:q4:0', os.path.join(fdp_parts, 's20_t2b_rad-dino_bsp_r2_q4_s00.csv')),
        ('g18:rad-dino:q4:0', os.path.join(fdp_parts, 't2b_rad-dino_bsp_r2_q4_k00.csv')),
    ]
    commit_hash = C.git_commit_hash()
    code_hash = C.code_md5()
    for uid, ref_csv in checks:
        design, mk, q, idx = C.parse_unit_id(uid)
        u = C.build_unit(design, mk, q, idx, data_base=data_base, pool_dir=pool_dir)
        if os.path.exists(ref_csv):
            ref = pd.read_csv(ref_csv).iloc[0]
            assert int(u['n_train']) == int(ref['n_train']) and int(u['n_test']) == int(ref['n_test'])
            assert abs(u['pos_frac_train'] - float(ref['pos_frac_train'])) < 1e-12
            assert abs(u['pos_frac_test'] - float(ref['pos_frac_test'])) < 1e-12
            assert int(u['test_rows_outside_range']) == int(ref['test_rows_outside_range'])
            assert abs(u['max_abs_test_angle'] - float(ref['max_abs_test_angle'])) < 1e-6
            print(f'smoke Phase-1 alignment PASSED for {uid}: exact counts/labels/range match', flush=True)
        run_one_unit('full_hgb_rt', uid, 'cpu', n_jobs, smoke_dir, machine,
                     data_base=data_base, pool_dir=pool_dir, overwrite=True,
                     commit_hash=commit_hash, code_hash=code_hash)
        run_one_unit('full_mlp_s1', uid, backend, n_jobs, smoke_dir, machine,
                     data_base=data_base, pool_dir=pool_dir, overwrite=True,
                     commit_hash=commit_hash, code_hash=code_hash)
    print('ext_run smoke PASSED', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--stage', choices=C.STAGES)
    ap.add_argument('--design', choices=C.DESIGNS, default=None)
    ap.add_argument('--units', default=None, help='Comma-separated unit_ids, e.g. s20:rad-dino:q4:0')
    ap.add_argument('--units-file', default=None, help='JSON or text file of unit_ids')
    ap.add_argument('--pilot-key', default='pilot_20_units', help='Key in JSON units file')
    ap.add_argument('--assignments', default=None, help='Path to unit_assignments.csv')
    ap.add_argument('--partition-tag', default=None, help='Optional filter on partition_tag column of assignments')
    ap.add_argument('--task', type=int, default=None, help='0-based task index for strided slicing')
    ap.add_argument('--n-tasks', type=int, default=None, help='Total number of tasks for strided slicing')
    ap.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    ap.add_argument('--n-jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    ap.add_argument('--out', default=os.path.join(HERE, 'parts'))
    ap.add_argument('--machine', default=None, help='orcd or mit-critical-data-1')
    ap.add_argument('--data-base', default=None, help='Override QML_DATA_BASE for s20 parquets')
    ap.add_argument('--pool-dir', default=None, help='Override QML_POOL_DIR for g18 pool npz files')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()

    machine = _detect_machine(a.machine)
    if a.selftest:
        C.selftest(device='cuda' if a.backend == 'gpu' else 'cpu')
        return
    if a.smoke:
        run_smoke(a.backend, a.n_jobs, machine, data_base=a.data_base, pool_dir=a.pool_dir)
        return
    if not a.stage:
        sys.exit('must specify --stage, --smoke, or --selftest')

    units = _load_units_from_args(a)
    if a.task is not None or a.n_tasks is not None:
        assert a.task is not None and a.n_tasks is not None and 0 <= a.task < a.n_tasks
        units = units[a.task::a.n_tasks]

    commit_hash = C.git_commit_hash()
    code_hash = C.code_md5()
    print(
        f'ext_run start | stage={a.stage} backend={a.backend} machine={machine} '
        f'host={socket.gethostname()} n_jobs={a.n_jobs} n_units={len(units)} out={a.out}',
        flush=True,
    )
    for uid in units:
        run_one_unit(
            a.stage, uid, a.backend, a.n_jobs, a.out, machine,
            data_base=a.data_base, pool_dir=a.pool_dir, overwrite=a.overwrite,
            commit_hash=commit_hash, code_hash=code_hash,
        )
    print('ext_run finished', flush=True)


if __name__ == '__main__':
    main()
