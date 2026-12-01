#!/bin/bash
#SBATCH --job-name=QSEC_nza
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:30:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/qsec_runs/noise_v3_all_rows/logs/%x_%A_%a.log
# Noise model at 8 qubits on every training row, CPU only (Aer density matrix).  Array index = the stored task
# number T of results/2026-11_noise_v3: 20 to 29 (rad-dino, seeds 0 to 9) and 50 to 59 (medsiglip-448).
# Environment variables (nza_submit.sh sets them):
#   STAGE=all (production)       the stored run_task from start to end: kernel entries of every level of LEVELS
#                                (8 chunks per level, a finished chunk is skipped, so a requeued or resubmitted
#                                job resumes), then noiseless kernel, classical arms, exact-expectation and
#                                4,096-shot arms, kernel summaries, part files
#   STAGE=chunks LEVEL=<level>   kernel entries of one noise level only (not used in production)
#   STAGE=fits                   the fits only; needs every chunk of LEVELS on disk (not used in production)
#   LEVELS=<levels>              the levels of the run, comma separated (default base, the level of RUNBOOK.md)
# 8 CPUs, 8 simulator threads and 8 BLAS threads, the thread settings of the stored nz_job.sbatch.
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/orcd/pool/envs/qml-medimage-aer/bin/python
cd "$CLONE" || exit 2
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export QSEC_NZA_WORK=/orcd/pool/005/sebasmos/qsec_runs/noise_v3_all_rows/work
LEVELS=${LEVELS:-base}
T=$SLURM_ARRAY_TASK_ID
echo "array_task=$T job=$SLURM_JOB_ID host=$(hostname) cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) cpus=$SLURM_CPUS_PER_TASK stage=${STAGE:-} level=${LEVEL:-} levels=$LEVELS start=$(date) commit=$(git rev-parse --short HEAD)"
if [ "${STAGE:-}" = all ]; then
  "$PY" -u results/2026-11_noise_v3_all_rows/nza_run.py --task "$T" --rows all --levels "$LEVELS" --stage all --threads "$SLURM_CPUS_PER_TASK"; RC=$?
elif [ "${STAGE:-}" = chunks ]; then
  "$PY" -u results/2026-11_noise_v3_all_rows/nza_run.py --task "$T" --rows all --levels "$LEVELS" --stage chunks --level "$LEVEL" --threads "$SLURM_CPUS_PER_TASK"; RC=$?
elif [ "${STAGE:-}" = fits ]; then
  "$PY" -u results/2026-11_noise_v3_all_rows/nza_run.py --task "$T" --rows all --levels "$LEVELS" --stage fits --threads "$SLURM_CPUS_PER_TASK"; RC=$?
else
  echo "STAGE must be all, chunks or fits"; RC=2
fi
echo "exit=$RC end=$(date)"
exit $RC
