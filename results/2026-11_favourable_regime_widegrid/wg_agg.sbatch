#!/bin/bash
#SBATCH --job-name=QFW_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_widegrid/logs/%x_%j.out
# Aggregation only (no git): parts/*.csv -> per_seed.csv, edge_shares.csv, continuity.csv, map_level.csv, cells.csv,
# stage_table.csv, decision.json, summary.md; then README.md (wg_readme.py) and the two checksum files.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_widegrid || exit 1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
echo "host=$(hostname) start=$(date) parts=$(ls parts | grep -c '_s[0-9]*.csv$')"
$PY -u wg_aggregate.py || { echo "exit=1 aggregate failed"; exit 1; }
$PY -u wg_readme.py || { echo "exit=1 readme failed"; exit 1; }
rm -rf __pycache__
(cd parts && md5sum *_s*.csv) | sed 's#  #  parts/#' > parts_checksums.md5
md5sum RUNBOOK.md REPRODUCE.md README.md wg_run.py wg_aggregate.py wg_readme.py wg_array.sbatch wg_agg.sbatch per_seed.csv \
  stage_table.csv map_level.csv cells.csv edge_shares.csv continuity.csv decision.json summary.md parts_checksums.md5 > checksums.md5
md5sum -c --quiet checksums.md5 && md5sum -c --quiet parts_checksums.md5 && echo "checksums OK ($(wc -l < checksums.md5) tracked, $(wc -l < parts_checksums.md5) parts)"
echo "exit=0 end=$(date)"
