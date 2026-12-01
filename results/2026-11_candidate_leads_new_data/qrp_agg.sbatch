#!/bin/bash
#SBATCH --job-name=QRP_agg
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/qrp_candidates/logs/%x_%j.out
# STEP=check : the pipeline check (stored seeds) and the check of the cell definitions against the census; no new data.
# STEP=tables: the tables and verdicts from the production part files, then README.md and paper_sentence.md.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_candidate_leads_new_data || exit 2
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONDONTWRITEBYTECODE=1
echo "host=$(hostname) start=$(date) step=${STEP:?set STEP} commit=$(git rev-parse --short HEAD)"
if [ "$STEP" = check ]; then
  $PY -u qrp_check_stored.py && $PY -u qrp_aggregate.py --stored
elif [ "$STEP" = tables ]; then
  $PY -u qrp_aggregate.py && $PY -u qrp_readme.py
else
  echo "unknown step"; exit 2
fi
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
