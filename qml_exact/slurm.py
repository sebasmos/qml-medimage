"""
qml_exact.slurm -- the ORCD cluster rules learned in the 2026-11 runs, and an sbatch header template.

Rules (see results/2026-11_README.md, section "cluster rules"):
  * CPU partitions: --partition=mit_normal,mit_preemptable (every 2026-11 array ran there; preemptable
    tasks were requeued or resubmitted, nothing was lost).
  * --exclude=node1700,node1801: both nodes have no lmod (`/usr/share/lmod/lmod/libexec/lmod: No such
    file`), so `module load` / `conda` / `python` are not found and the task dies with exit 127 after
    0-1 s (featuremap_screen 27402414: 22 tasks; tier3 27402612: tasks 3-7; noise 27404572).
  * Threads: export OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK.
    On the login node use 1 thread and q <= 6 only (smoke tests).
  * No `module load cuda/...` for CPU jobs: qve/__init__ imports cuquantum, so the exact CPU code loads
    qve/process.py from its file instead of importing qve; loading a cuda module next to the pip CUDA 12
    libraries of the env clashes (noise README, job 27404572 vs 27408751).  GPU jobs that need the env's
    own CUDA libs set LD_LIBRARY_PATH to the env and call the env python by absolute path.
  * Environment: module load miniforge/24.3.0-0 && conda activate qml-medimage (Aer: the clone at
    ~/orcd/pool/envs/qml-medimage-aer; qiskit-aer is not in qml-medimage).
  * Memory: q = 16 statevectors of 1,896 rows are 2 GB complex128; the 2026-11 arrays used 8 CPUs, 32 GB,
    MaxRSS 3.4-7.1 GB at q = 16.
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # clone root, from this file (was ~/orcd/pool/code/QML-MedImage, a link to it)
PARTITIONS = 'mit_normal,mit_preemptable'
EXCLUDE = 'node1700,node1801'
ENV_SETUP = 'module load miniforge/24.3.0-0\nconda activate qml-medimage'
ENV_SETUP_AER = 'module load miniforge/24.3.0-0\nconda activate /home/sebasmos/orcd/pool/envs/qml-medimage-aer'

TEMPLATE = """#!/bin/bash
#SBATCH --partition={partitions}
#SBATCH --exclude={exclude}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={time}
#SBATCH --job-name={name}
{array_line}#SBATCH --output={log_dir}/{name}_%A_%a.log
cd {repo}
{env_setup}
export OMP_NUM_THREADS={cpus} OPENBLAS_NUM_THREADS={cpus} MKL_NUM_THREADS={cpus}
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date)"
{command}
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
"""


def sbatch_script(name, command, log_dir, array=None, cpus=8, mem='32G', time='03:00:00', aer=False):
    """Render an sbatch file body following the cluster rules.  `command` is the python line
    (use "$SLURM_ARRAY_TASK_ID" for the array index)."""
    return TEMPLATE.format(
        partitions=PARTITIONS, exclude=EXCLUDE, cpus=cpus, mem=mem, time=time, name=name,
        array_line=f'#SBATCH --array={array}\n' if array else '',
        log_dir=log_dir, repo=REPO, env_setup=ENV_SETUP_AER if aer else ENV_SETUP, command=command)


def write_sbatch(path, **kw):
    with open(path, 'w') as f:
        f.write(sbatch_script(**kw))
    return path
