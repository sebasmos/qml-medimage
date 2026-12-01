#!/bin/bash
#SBATCH --job-name=QSEC_nza_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/orcd/pool/005/sebasmos/qsec_runs/noise_v3_all_rows/logs/%x_%j.log
# Aggregation of the part files into the tracked tables, README.md and paper_sentence.md, then the
# independent recount (nza_recount.py, written from scratch), which must agree.  No git in this job.
# NOTES (optional) is passed to the README.
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
P=results/2026-11_noise_v3_all_rows
W=/orcd/pool/005/sebasmos/qsec_runs/noise_v3_all_rows/work
cd "$CLONE" || exit 2
export PYTHONDONTWRITEBYTECODE=1
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) parts=$(ls $W/parts/M_*.csv 2>/dev/null | wc -l)"
(cd $W/parts && md5sum M_*.csv K_*.csv) > $P/parts_checksums.md5
"$PY" -u $P/nza_aggregate.py --notes "${NOTES:-}"; RC=$?
echo "aggregate exit=$RC"
if [ $RC -eq 0 ]; then
  echo "--- independent recount"
  "$PY" -u $P/nza_recount.py; RC=$?
  echo "recount exit=$RC"
fi
echo "exit=$RC end=$(date)"
exit $RC
