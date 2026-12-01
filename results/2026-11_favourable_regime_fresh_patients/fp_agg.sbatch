#!/bin/bash
#SBATCH --job-name=QFX_fp_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/orcd/pool/005/sebasmos/qfx_controls/fresh_patients/logs/%x_%j.out
# Aggregation only (no fit, no git).  STEP=smoke: the smoke units against the stored tables.  Otherwise: the tables of the
# folder, recount, README, checksums.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_fresh_patients || exit 1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPYCACHEPREFIX=/tmp/qfx_pyc_${SLURM_JOB_ID}
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
B=/orcd/pool/005/sebasmos/qfx_controls/fresh_patients
echo "step=$STEP host=$(hostname) start=$(date)"
if [ "$STEP" = smoke ]; then
  $PY -u fp_aggregate.py --smoke $B/smoke/parts || { echo "exit=1 smoke table failed"; exit 1; }
else
  $PY -u fp_aggregate.py --parts $B/parts || { echo "exit=1 aggregate failed"; exit 1; }
  $PY -u fp_recount.py --parts $B/parts || { echo "exit=1 recount failed or disagrees"; exit 1; }
  $PY -u fp_readme.py || { echo "exit=1 readme failed"; exit 1; }
  (cd $B/parts && md5sum unit/*.csv fits/*.csv cv/*.csv arms/*.json) | sed 's#  #  parts/#' > parts_checksums.md5
  bash fp_checksums.sh
fi
echo "exit=0 end=$(date)"
