#!/bin/bash
#SBATCH --job-name=QNZ_noise
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/qnz_noise_v3_work/logs/%x_%A_%a.log
# Noise-model coverage, CPU only (Aer density matrix). Array index = nz_run.py task T (0 to 59),
# T = 30 * encoder + 10 * q index + seed. Finished chunks and finished tasks are skipped, so a requeued
# task resumes. EXTRA (optional) is passed to nz_run.py (for example EXTRA=--smoke, or
# EXTRA="--validate --q 8" with --array=0). BLAS threads are fixed at 8 whatever the CPU count, as in the pilot.
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/orcd/pool/envs/qml-medimage-aer/bin/python
cd "$CLONE" || exit 2
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "array_task=$SLURM_ARRAY_TASK_ID job=$SLURM_JOB_ID host=$(hostname) cpus=$SLURM_CPUS_PER_TASK start=$(date) commit=$(git rev-parse --short HEAD)"
"$PY" -u results/2026-11_noise_v3/nz_run.py --task "$SLURM_ARRAY_TASK_ID" --threads "$SLURM_CPUS_PER_TASK" ${EXTRA:-}
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
