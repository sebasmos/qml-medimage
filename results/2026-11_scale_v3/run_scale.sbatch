#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --job-name=QSC3_scale
#SBATCH --array=0-65
#SBATCH --output=/orcd/pool/005/sebasmos/qsc3_scale_v3/logs/scale_%A_%a.log
# scale v3 (X5): array task i runs run.py --index i (seeds 0-4) and --index i+66 (seeds 5-9) side by side,
# 8 workers each; i = 33 * prep + 11 * encoder + q. Resumable (finished seeds are kept on requeue).
# Submit from the clone root: sbatch results/2026-11_scale_v3/run_scale.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
OUT=${QSC3_OUT:-/orcd/pool/005/sebasmos/qsc3_scale_v3/parts}
LOGS=/orcd/pool/005/sebasmos/qsc3_scale_v3/logs
I=$SLURM_ARRAY_TASK_ID
cd "$CLONE" || exit 1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "task=$I host=$(hostname) start=$(date) out=$OUT"
"$PY" -u results/2026-11_scale_v3/run.py --index "$I" --workers 8 --out "$OUT" > "$LOGS/task_${I}_s0-4.log" 2>&1 &
P1=$!
"$PY" -u results/2026-11_scale_v3/run.py --index "$((I + 66))" --workers 8 --out "$OUT" > "$LOGS/task_${I}_s5-9.log" 2>&1 &
P2=$!
wait $P1; RC1=$?
wait $P2; RC2=$?
echo "exit=$RC1,$RC2 end=$(date)"
[ $RC1 -eq 0 ] && [ $RC2 -eq 0 ]
