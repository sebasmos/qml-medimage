#!/bin/bash
#SBATCH --job-name=QE2_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_widegrid2/logs/%x_%j.out
# Aggregation only (no git): part A from the stored widegrid aggregates, part B from parts/*.csv, README.md, checksums.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_widegrid2 || exit 1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX=/tmp/qe2_pyc_${SLURM_JOB_ID}   # bytecode cache on the node, see RUNBOOK amendment 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
echo "host=$(hostname) start=$(date) parts=$(ls parts | grep -c '_s[0-9]*.csv$')"
$PY -u wg2_stored.py || { echo "exit=1 part A failed"; exit 1; }
$PY -u wg2_aggregate.py || { echo "exit=1 aggregate failed"; exit 1; }
$PY -u wg2_readme.py || { echo "exit=1 readme failed"; exit 1; }
rm -rf __pycache__
(cd parts && md5sum *_s*.csv) | sed 's#  #  parts/#' > parts_checksums.md5
md5sum RUNBOOK.md REPRODUCE.md README.md jobs_submitted.txt wg2_stored.py wg2_run.py wg2_aggregate.py wg2_readme.py wg2_array.sbatch wg2_agg.sbatch \
  stored_cv_by_C.csv stored_plateau.csv stored_lead_subsets.csv per_seed.csv stage_table.csv map_level.csv edge_shares.csv \
  continuity.csv cv_by_C.csv cv_gamma_by_C.csv plateau.csv lead_subsets.csv decision.json parts_checksums.md5 > checksums.md5
md5sum -c --quiet checksums.md5 && md5sum -c --quiet parts_checksums.md5 && echo "checksums OK ($(wc -l < checksums.md5) tracked, $(wc -l < parts_checksums.md5) parts)"
echo "exit=0 end=$(date)"
