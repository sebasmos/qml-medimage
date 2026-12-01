#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --job-name=QSC3x_scale
#SBATCH --array=0-65
#SBATCH --output=/orcd/pool/005/sebasmos/qsc3_scale_v3_s10to19/logs/scale_%A_%a.log
# scale v3, seeds 10 to 19: array task i runs the stored run.py --index i with --seeds 10-14 and with
# --seeds 15-19 side by side, 8 workers each; i = 33 * prep + 11 * encoder + q, as in the stored run.
# Resumable (finished seeds are kept on requeue).  The stored run.py is used unchanged (md5 checked).
# Submit from the clone root: sbatch results/2026-11_scale_v3_seeds10to19/run_ext.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
BASE=/orcd/pool/005/sebasmos/qsc3_scale_v3_s10to19
OUT=${QSC3X_OUT:-$BASE/parts}
LOGS=$BASE/logs
I=$SLURM_ARRAY_TASK_ID
cd "$CLONE" || exit 1
MD5=$(md5sum results/2026-11_scale_v3/run.py | cut -d" " -f1)
[ "$MD5" = "2986e039f0241e8fbe15fba9587767ee" ] || { echo "run.py md5 $MD5 differs from the stored one, stop"; exit 1; }
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "task=$I host=$(hostname) start=$(date) out=$OUT commit=$(git rev-parse --short HEAD)"
echo "cpu: $(lscpu | grep 'Model name' | sed 's/.*: *//')"
"$PY" -c "import numpy, threadpoolctl; print('openblas kernel:', sorted({str(d.get('architecture')) for d in threadpoolctl.threadpool_info()}))"
"$PY" -u results/2026-11_scale_v3/run.py --index "$I" --seeds 10-14 --workers 8 --out "$OUT" >> "$LOGS/task_${I}_s10-14.log" 2>&1 &
P1=$!
"$PY" -u results/2026-11_scale_v3/run.py --index "$I" --seeds 15-19 --workers 8 --out "$OUT" >> "$LOGS/task_${I}_s15-19.log" 2>&1 &
P2=$!
wait $P1; RC1=$?
wait $P2; RC2=$?
echo "exit=$RC1,$RC2 end=$(date)"
[ $RC1 -eq 0 ] && [ $RC2 -eq 0 ]
