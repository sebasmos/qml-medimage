#!/bin/bash
#SBATCH --job-name=QCP_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1600,node1605,node3108,node2103,node2104,node2300,node1459
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_comparators_mlp/logs/%x_%j.out
# Aggregation only (no git): parts/ and the tracked aggregates of the earlier folders (read only) -> CSVs, decision.json,
# README.md, checksums.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_comparators_mlp || exit 1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPYCACHEPREFIX=/tmp/qcp_pyc_${SLURM_JOB_ID}
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
echo "host=$(hostname) start=$(date) unit parts=$(ls parts/unit | grep -c '_k[0-9]*.csv$')"
$PY -u qcp_aggregate.py || { echo "exit=1 aggregate failed"; exit 1; }
$PY -u qcp_readme.py || { echo "exit=1 readme failed"; exit 1; }
(cd parts && md5sum unit/*.csv cv/*.csv) | sed 's#  #  parts/#' > parts_checksums.md5
md5sum RUNBOOK.md REPRODUCE.md README.md $(ls paper_sentence.md run_closed.json 2>/dev/null) jobs_submitted.txt stage_grids.json qcp_grid.py qcp_run.py qcp_aggregate.py qcp_readme.py \
  qcp_smoke.sbatch qcp_array.sbatch qcp_units.sbatch qcp_takeover.sh qcp_rescue.sh qcp_agg.sbatch per_seed.csv stage_means.csv contrasts.csv gains.csv edge_shares.csv pick_shares.csv \
  profile.csv best_classical_picks.csv reproduction.csv decision.json parts_checksums.md5 > checksums.md5
md5sum -c --quiet checksums.md5 && md5sum -c --quiet parts_checksums.md5 && echo "checksums OK ($(wc -l < checksums.md5) tracked, $(wc -l < parts_checksums.md5) parts)"
echo "exit=0 end=$(date)"
