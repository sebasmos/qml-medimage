#!/bin/bash
#SBATCH --job-name=QFX_svc_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1600,node1605,node3108,node2103,node2104,node2300,node1459
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/orcd/pool/005/sebasmos/qfx_controls/svm_converged/logs/%x_%j.out
# Aggregation only (no git, no fit): the part files outside git and the tracked aggregates of the earlier folders (read
# only) -> CSVs, decision.json, the combined table (COMBINED=1, with MLP_FOLDER and MLP_STAGE), recount, README, checksums.
#   sbatch svc_agg.sbatch
#   COMBINED=1 MLP_FOLDER=<folder with the widest perceptron stage> MLP_STAGE=<k> sbatch --export=ALL svc_agg.sbatch
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_svm_converged || exit 1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPYCACHEPREFIX=/tmp/qfx_pyc_${SLURM_JOB_ID}
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
PARTS=/orcd/pool/005/sebasmos/qfx_controls/svm_converged/parts
echo "host=$(hostname) start=$(date) unit parts=$(ls $PARTS/unit | grep -c '.csv$')"
$PY -u svc_aggregate.py --parts "$PARTS" || { echo "exit=1 aggregate failed"; exit 1; }
if [ "$COMBINED" = 1 ]; then
  $PY -u svc_combined.py --mlp_folder "$MLP_FOLDER" --stage "$MLP_STAGE" || { echo "exit=1 combined failed"; exit 1; }
fi
$PY -u svc_recount.py --parts "$PARTS" || { echo "exit=1 recount failed or disagrees"; exit 1; }
$PY -u svc_readme.py || { echo "exit=1 readme failed"; exit 1; }
(cd "$PARTS" && md5sum unit/*.csv fits/*.csv) | sed 's#  #  parts/#' > parts_checksums.md5
bash svc_checksums.sh
echo "exit=0 end=$(date)"
