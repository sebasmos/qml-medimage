#!/bin/bash
#SBATCH --job-name=QS9R_worker
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:30:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_larger_n/S9_rerun/logs/%x_%j.out
# Same resources and thread settings as ../S9/s9_job.sbatch (8 CPUs, 64G, L40S, OMP 4, S9_THREADS 6); python is called by absolute path, no module is loaded.
# submit as: sbatch --job-name=QS9R_<what> --partition=mit_preemptable --gres=gpu:l40s:1 s9r_job.sbatch s9r_run.py worker fair
# Several commands in one job: S9RCMDS="s9r_run.py worker fair;;s9r_run.py worker cov covtune echo".  Only QS9R_ job names; at most 2 GPUs at a time.
set -u
ENVP=/home/sebasmos/orcd/pool/envs/${S9ENV:-qml-embed}
export PATH=$ENVP/bin:$PATH CONDA_PREFIX=$ENVP PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 S9_THREADS=${S9_THREADS:-6}
export TRITON_CACHE_DIR=/orcd/pool/005/sebasmos/s9r_triton_cache
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_larger_n/S9_rerun
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
run() { echo "== $*"; $ENVP/bin/python -u "$@"; echo "rc=$? $(date)"; }
if [ -n "${S9RCMDS:-}" ]; then
  IFS=';' read -ra CMDS <<< "${S9RCMDS//;;/;}"
  for c in "${CMDS[@]}"; do run $c; done
else
  run "$@"
fi
echo "end=$(date)"
