#!/bin/bash
# Helper for slow workers of the wide-grid array (RUNBOOK amendment 3): the items of worker W (encoder W % 3,
# seed W / 3) in ascending q, the reverse of the worker order, so that worker and helper meet. Same run.py call.
#   sbatch --array=32,33 results/2026-11_bands_tuned_quantum_widegrid/run_help.sbatch
#SBATCH --job-name=QE6_help
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1320,node1404,node1316
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/qe6_bands_widegrid/logs/%x_%A_%a.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONPYCACHEPREFIX=/tmp/qe6_pyc_${SLURM_JOB_ID}
W=$SLURM_ARRAY_TASK_ID
MODELS=(medsiglip-v2 rad-dino vit-b32-timm); M=${MODELS[$((W % 3))]}; S=$((W / 3))
echo "helper for worker=$W model=$M seed=$S host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
RC=0
for Q in 2 3 4 5 6 8 9 10 11 12 16; do
  $PY -u results/2026-11_bands_tuned_quantum_widegrid/run.py cell --model "$M" --q "$Q" --seeds "$S" --n_jobs 8 || RC=1
done
echo "exit=$RC end=$(date)"
exit $RC
