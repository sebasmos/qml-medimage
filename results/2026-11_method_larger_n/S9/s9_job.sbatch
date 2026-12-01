#!/bin/bash
#SBATCH --job-name=S9_worker
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --requeue
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_n5/results/2026-11_method_larger_n/S9/logs/%x_%j.out
# submit as: sbatch --job-name=S9_<what> --partition=mit_preemptable --gres=gpu:l40s:1 --export=ALL,S9ENV=qml-embed s9_job.sbatch s9_run.py pilot cov
# (typed GRES; only S9_ jobs; at most 2 GPUs at a time).  Everything is resumable (per-bandwidth CV cache, claim files, finished parts are skipped).
# Several commands: pass them in S9CMDS separated by ';;' instead of arguments, each as "ENV script args".
set -u
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 S9_THREADS=${S9_THREADS:-6}
cd /home/sebasmos/orcd/pool/code/quantum/_wt_n5/results/2026-11_method_larger_n/S9
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
run() { env=$1; shift; conda activate /home/sebasmos/orcd/pool/envs/$env; echo "== $env $*"; python -u "$@"; echo "rc=$? $(date)"; conda deactivate; }
if [ -n "${S9CMDS:-}" ]; then
  IFS=';' read -ra CMDS <<< "${S9CMDS//;;/;}"
  for c in "${CMDS[@]}"; do run $c; done
else
  run "${S9ENV:-qml-embed}" "$@"
fi
echo "end=$(date)"
