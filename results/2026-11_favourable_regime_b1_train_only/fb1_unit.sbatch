#!/bin/bash
#SBATCH --job-name=QFB1_unit
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_b1_train_only/logs/%x_%j.out
# Smoke task and single-unit fallback: UNITS="rad-dino:4:0 medsiglip-448:16:0" (model:q:seed)
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_b1_train_only || exit 1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "units=$UNITS job=$SLURM_JOB_ID host=$(hostname) commit=$(git rev-parse --short HEAD) start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
RC=0
for u in $UNITS; do
  IFS=: read -r M Q S <<< "$u"
  /home/sebasmos/.conda/envs/qml-medimage/bin/python -u fb1_run.py --model "$M" --q "$Q" --seed "$S" --n_jobs "$SLURM_CPUS_PER_TASK" || RC=1
done
echo "exit=$RC end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit $RC
