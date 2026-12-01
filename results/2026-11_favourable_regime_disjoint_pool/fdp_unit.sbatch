#!/bin/bash
#SBATCH --job-name=QFDP_unit
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_disjoint_pool/logs/%x_%j.log
# Fallback straggler runner on mit_quicktest (check squeue cap <=8 jobs / <=48 CPUs before submitting):
#   MODE=t2a UNITS="train_only:bsp_r2:medsiglip-448:16:0"
#   MODE=t2b UNITS="medsiglip-448:16:0"
# Submit from clone root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" --export=ALL,MODE=t2a,UNITS="..." results/2026-11_favourable_regime_disjoint_pool/fdp_unit.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "mode=$MODE units=$UNITS job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
RC=0
if [ "$MODE" = "t2a" ]; then
  for u in $UNITS; do
    IFS=: read -r PREP VAR MOD Q SUB <<< "$u"
    "$PY" -u results/2026-11_favourable_regime_disjoint_pool/fdp_run.py --prep "$PREP" --variant "$VAR" --model "$MOD" --q "$Q" --subset "$SUB" --n_jobs "$SLURM_CPUS_PER_TASK" || RC=1
  done
elif [ "$MODE" = "t2b" ]; then
  for u in $UNITS; do
    IFS=: read -r MOD Q SUB <<< "$u"
    "$PY" -u results/2026-11_favourable_regime_disjoint_pool/fdp_ctrl_run.py --model "$MOD" --q "$Q" --subset "$SUB" --n_jobs "$SLURM_CPUS_PER_TASK" || RC=1
  done
else
  echo "ERROR: set MODE=t2a or MODE=t2b"
  exit 2
fi
echo "exit=$RC end=$(date)"
exit $RC
