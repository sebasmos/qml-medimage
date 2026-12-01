#!/bin/bash
#SBATCH --job-name=QFX_s4_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/orcd/pool/005/sebasmos/qfx_controls/mlp_stage4/logs/%x_%j.out
# Aggregation only (no fit, no git): part files outside git and tracked aggregates of the earlier folders (read only) ->
# CSVs, decision.json, recount, README, checksums.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_comparators_mlp_stage4_subset || exit 1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPYCACHEPREFIX=/tmp/qfx_pyc_${SLURM_JOB_ID}
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
P=/orcd/pool/005/sebasmos/qfx_controls/mlp_stage4/parts
echo "host=$(hostname) start=$(date) stage 4 parts=$(ls $P/unit | grep -c '_k4.csv$')"
$PY -u s4_aggregate.py || { echo "exit=1 aggregate failed"; exit 1; }
$PY -u s4_recount.py || { echo "exit=1 recount failed or disagrees"; exit 1; }
$PY -u s4_readme.py || { echo "exit=1 readme failed"; exit 1; }
(cd "$P" && md5sum unit/*.csv cv/*.csv) | sed 's#  #  parts/#' > parts_checksums.md5
bash s4_checksums.sh
echo "exit=0 end=$(date)"
