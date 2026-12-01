#!/bin/bash
#SBATCH --job-name=QSEC_fsl_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/orcd/pool/005/sebasmos/qsec_runs/finite_shot_large_q/logs/%x_%j.log
# Aggregation of the part files into the tracked tables, README.md and paper_sentence.md, then the
# independent recount (fsl_recount.py, written from scratch), which must agree.  No git in this job.
# NOTES (optional) is passed to the README.
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
P=results/2026-11_finite_shot_large_q
cd "$CLONE" || exit 2
export PYTHONDONTWRITEBYTECODE=1
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) parts=$(ls /orcd/pool/005/sebasmos/qsec_runs/finite_shot_large_q/parts/S_*.csv 2>/dev/null | wc -l)"
"$PY" -u $P/fsl_aggregate.py --notes "${NOTES:-}"; RC=$?
echo "aggregate exit=$RC"
if [ $RC -eq 0 ]; then
  echo "--- independent recount"
  "$PY" -u $P/fsl_recount.py; RC=$?
  echo "recount exit=$RC"
fi
echo "exit=$RC end=$(date)"
exit $RC
