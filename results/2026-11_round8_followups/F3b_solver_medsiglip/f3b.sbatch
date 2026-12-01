#!/bin/bash
#SBATCH --job-name=F3_e4_check
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F3b_solver_medsiglip/logs/%x_%j.out
# submit: sbatch --partition=mit_preemptable --gres=gpu:a100:1 f3b.sbatch                      (production, N = 2000 8000, resumable per N)
# smoke:  sbatch --partition=mit_preemptable --gres=gpu:a100:1 --job-name=F3_e4_smoke --time=00:30:00 --export=ALL,F3B_SMOKE=1,NS=400 f3b.sbatch
set -u
export PATH=/home/sebasmos/orcd/pool/envs/qml-embed/bin:$PATH PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo host=$(hostname) job=$SLURM_JOB_ID $(date)
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F3b_solver_medsiglip
/home/sebasmos/orcd/pool/envs/qml-embed/bin/python -u f3b_check.py ${NS:-2000 8000}; echo rc=$?
# amendment 2 (14 Nov 2026): the repeat on an a100 writes its own result file and then regenerates the README and pushes
#   sbatch --partition=mit_preemptable --gres=gpu:a100:1 --job-name=F3_e4_a100 --export=ALL,F3B_TAG=_a100,F3B_FINALIZE=1 f3b.sbatch
[ -n "${F3B_FINALIZE:-}" ] && bash f3b_finalize.sh
