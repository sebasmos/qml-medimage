#!/bin/bash
# Aggregation of the unit files into the tracked tables (CPU, minutes). Submit from the clone root:
#   production:  sbatch results/2026-11_issues_55_56_57_exact/qfi_agg.sbatch
#   smoke:       sbatch --export=ALL,PARTS=/orcd/pool/005/sebasmos/qfi_issues_work/smoke/parts,OUT=/orcd/pool/005/sebasmos/qfi_issues_work/smoke/agg,EXPECTED=4 results/2026-11_issues_55_56_57_exact/qfi_agg.sbatch
#   README only: sbatch --export=ALL,EXTRA=--readme-only results/2026-11_issues_55_56_57_exact/qfi_agg.sbatch   (fills README.template.md from the tables of the last full run)
#SBATCH --job-name=QFI_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/qfi_issues_work/logs/%x_%j.log
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
WORK=/orcd/pool/005/sebasmos/qfi_issues_work
cd "$CLONE" || exit 1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPYCACHEPREFIX=/tmp/qfi_pyc_${SLURM_JOB_ID:-$$}
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
"$PY" -u results/2026-11_issues_55_56_57_exact/aggregate.py --parts "${PARTS:-$WORK/parts}" --out "${OUT:-results/2026-11_issues_55_56_57_exact}" --expected "${EXPECTED:-80}" --iters "${ITERS:-10000}" ${EXTRA:-}
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
