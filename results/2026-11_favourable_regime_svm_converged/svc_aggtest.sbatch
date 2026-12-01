#!/bin/bash
#SBATCH --job-name=QFX_svc_aggtest
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/orcd/pool/005/sebasmos/qfx_controls/svm_converged/logs/%x_%j.out
# Test of the aggregation scripts on the units finished so far (subset mode, no outcome), output outside the results
# folder. Only the exit status of each script is printed; the tables are not read.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_svm_converged || exit 1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPYCACHEPREFIX=/tmp/qfx_pyc_${SLURM_JOB_ID}
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
B=/orcd/pool/005/sebasmos/qfx_controls/svm_converged
T=$B/aggtest
mkdir -p $T
echo "host=$(hostname) start=$(date) unit parts=$(ls $B/parts/unit | grep -c '.csv$')"
$PY -u svc_aggregate.py --parts $B/parts --out $T --partial > $T/aggregate.log 2>&1; echo "aggregate exit=$?"; grep -E "Error|Traceback|assert" -A 3 $T/aggregate.log | tail -n 12
$PY -u svc_readme.py --dir $T > $T/readme.log 2>&1; echo "readme exit=$?"; grep -E "Error|Traceback|assert" -A 3 $T/readme.log | tail -n 12
echo "end=$(date)"
