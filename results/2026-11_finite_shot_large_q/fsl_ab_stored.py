#!/usr/bin/env python
"""
fsl_ab_stored.py -- results/2026-11_finite_shot_large_q: same-node check of the code path (smoke).
Loads the stored worker results/2026-11_finite_shot/fs_run.py and calls its run_s UNTOUCHED (stored cell list,
stored task numbering, no change of any function) for stored tasks, writing the part files to a folder given
on the command line instead of the stored parts folder.  fsl_smoke_check.py then compares these part files
with the part files that fsl_run.py wrote for the same cells in the same job on the same node.  If the two are
identical, a difference between fsl_run.py and the stored part files comes from the node, not from the code.

  python fsl_ab_stored.py --out DIR [--tasks 50,110]      stored numbering: T = 60 * encoder + 10 * cell + seed
"""
import argparse
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
STORED = os.path.join(os.path.dirname(HERE), '2026-11_finite_shot', 'fs_run.py')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--tasks', default='50,110')
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location('fs_run_stored_untouched', STORED)
    fs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fs)
    assert len(fs.CELLS) == 6 and fs.N_TASKS_S == 120
    for t in [int(x) for x in a.tasks.split(',')]:
        print(f'stored worker, untouched: task {t} -> {a.out}', flush=True)
        fs.run_s(t, a.out, a.n_jobs, False)
