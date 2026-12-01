#!/bin/bash
#SBATCH --job-name=QFDP_csmk
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_disjoint_pool/logs/%x_%j.log
# Tier 2b smoke run on mit_quicktest: cmp.selftest + 1 unit (rad-dino, bsp_r2, q=4, k=0) + check_path into smoke/ only.
# Submit from clone root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_favourable_regime_disjoint_pool/fdp_ctrl_smoke.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
"$PY" -u results/2026-11_favourable_regime_disjoint_pool/fdp_ctrl_run.py --smoke --n_jobs "$SLURM_CPUS_PER_TASK"
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
