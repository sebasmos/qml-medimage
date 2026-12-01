#!/bin/bash
#SBATCH --job-name=QCM_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_comparators/logs/%x_%j.out
# Aggregation only (no git): parts/*.csv and the tracked aggregates of the earlier folders (read only) -> CSVs, decision.json,
# README.md, checksums.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_comparators || exit 1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPYCACHEPREFIX=/tmp/qcm_pyc_${SLURM_JOB_ID}
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
echo "host=$(hostname) start=$(date) parts=$(ls parts | grep -c '_s[0-9]*.csv$')"
$PY -u cmp_aggregate.py || { echo "exit=1 aggregate failed"; exit 1; }
$PY -u cmp_readme.py || { echo "exit=1 readme failed"; exit 1; }
(cd parts && md5sum *_s*.csv) | sed 's#  #  parts/#' > parts_checksums.md5
md5sum RUNBOOK.md REPRODUCE.md README.md jobs_submitted.txt cmp_run.py cmp_aggregate.py cmp_readme.py cmp_smoke.sbatch cmp_array.sbatch cmp_agg.sbatch \
  per_seed.csv reproduction.csv arm_means.csv contrasts.csv descriptive_contrasts.csv edge_shares.csv by_q.csv best_classical_picks.csv \
  decision.json parts_checksums.md5 > checksums.md5
md5sum -c --quiet checksums.md5 && md5sum -c --quiet parts_checksums.md5 && echo "checksums OK ($(wc -l < checksums.md5) tracked, $(wc -l < parts_checksums.md5) parts)"
echo "exit=0 end=$(date)"
