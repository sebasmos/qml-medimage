#!/bin/bash
#SBATCH --job-name=QFTO_unit
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_train_only/logs/%x_%j.out
# The smoke task, and the fallback when the array does not start: the units named in UNITS, one after the other, e.g.
#   sbatch --export=ALL,UNITS="rad-dino:4:0" fto_unit.sbatch          (model:q:seed, several separated by spaces)
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_train_only || exit 1
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
echo "units=$UNITS host=$(hostname) start=$(date)"
RC=0
for u in $UNITS; do
  IFS=: read -r M Q S <<< "$u"
  /home/sebasmos/.conda/envs/qml-medimage/bin/python -u fto_run.py --model "$M" --q "$Q" --seed "$S" --n_jobs 16 || RC=1
done
echo "exit=$RC end=$(date)"
exit $RC
