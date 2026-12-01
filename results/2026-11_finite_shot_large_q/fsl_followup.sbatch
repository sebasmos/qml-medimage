#!/bin/bash
#SBATCH --job-name=QSEC_fsl_followup
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node1702
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/orcd/pool/005/sebasmos/qsec_runs/finite_shot_large_q/logs/%x_%j.log
# Follow-up tables added after the results were seen (20 Nov 2026), in this order: (1) the R2 parity count with one
# replicate per seed against the mean of 20 replicates; (2) the one cell that reads ahead on AUC with exact kernels,
# set beside the stored scale tables.  Stored and tracked tables only; no simulation.  No git in this job.
# (The first submission, job 29808216, ran step 1 alone.)
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
export PYTHONDONTWRITEBYTECODE=1
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
"$PY" -u results/2026-11_finite_shot_large_q/fsl_followup_single_replicate.py; RC=$?
if [ $RC -eq 0 ]; then
  echo "--- the cell ahead on AUC with exact kernels, against the scale tables"
  "$PY" -u results/2026-11_finite_shot_large_q/fsl_followup_auc_cell.py; RC=$?
fi
echo "exit=$RC end=$(date)"
exit $RC
