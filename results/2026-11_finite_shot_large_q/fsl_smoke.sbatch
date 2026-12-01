#!/bin/bash
#SBATCH --job-name=QSEC_fsl_smoke
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=/orcd/pool/005/sebasmos/qsec_runs/finite_shot_large_q/logs/%x_%j.log
# Smoke before production (RUNBOOK.md, "Seen before production").
# 1) reproduction: the stored cell q 64 with the bandwidth rule, seed 0, both encoders (fsl_run.py tasks 50
#    and 160, all shot counts, 20 replicates) into $REPRO, then compared with the stored part files;
# 2) same-node check of the code path (AB=1): the stored worker, untouched, writes the same two cells into
#    $REPRO/ab_stored in this job on this node, and the part files of step 1 are compared with them;
# 3) timing only (TIMING=1): the full-dimension cell, seed 0, both encoders, 2 replicates and 2 shot counts.
# Nothing written here is read by the aggregator.  The first smoke job (29764938) ran steps 1 and 3 only.
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
P=results/2026-11_finite_shot_large_q
BASE=/orcd/pool/005/sebasmos/qsec_runs/finite_shot_large_q
REPRO=$BASE/${REPRO_DIR:-smoke_repro}
cd "$CLONE" || exit 2
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "job=$SLURM_JOB_ID host=$(hostname) cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) start=$(date) commit=$(git rev-parse --short HEAD)"
FAIL=0
for T in 50 160; do
  "$PY" -u $P/fsl_run.py --task "$T" --n_jobs "$SLURM_CPUS_PER_TASK" --out "$REPRO" || { echo "task $T FAILED"; FAIL=1; }
done
echo "--- against the stored part files"
"$PY" -u $P/fsl_smoke_check.py --new "$REPRO" --out "$REPRO/smoke_repro_check.csv" || FAIL=1
if [ "${AB:-1}" = 1 ]; then
  echo "--- same node: stored worker untouched against fsl_run.py"
  "$PY" -u $P/fsl_ab_stored.py --out "$REPRO/ab_stored" --n_jobs "$SLURM_CPUS_PER_TASK" || FAIL=1
  "$PY" -u $P/fsl_smoke_check.py --strict --stored "$REPRO/ab_stored" --new "$REPRO" --out "$REPRO/smoke_ab_check.csv" && echo "SAME-NODE CODE PATH CHECK: PASS" || { echo "SAME-NODE CODE PATH CHECK: FAIL"; FAIL=1; }
fi
if [ "${TIMING:-0}" = 1 ]; then
  for T in 100 210; do
    "$PY" -u $P/fsl_run.py --task "$T" --n_jobs "$SLURM_CPUS_PER_TASK" --smoke || { echo "timing task $T FAILED"; FAIL=1; }
  done
fi
echo "exit=$FAIL end=$(date)"
exit $FAIL
