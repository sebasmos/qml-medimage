#!/bin/bash
#SBATCH --job-name=QCP_smoke
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1600,node1605,node3108,node2103,node2104,node2300,node1459
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --array=0-9
#SBATCH --output=/orcd/pool/005/sebasmos/qcp_mlp_work/smoke/logs/%x_%A_%a.out
# Smoke test: ten units, stages 0 and 1, output outside the results folder and not used in any result; see RUNBOOK.md
# (sections 3.8, 4 and the disclosure). Stage 0 is also fitted with GridSearchCV as in the comparators run and compared.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_comparators_mlp || exit 1
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
export PYTHONPYCACHEPREFIX=/tmp/qcp_pyc_${SLURM_JOB_ID}   # bytecode cache on the node, nothing written into the code folders
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
UNITS=("medsiglip-448:4:0" "rad-dino:4:3" "medsiglip-448:6:11" "rad-dino:6:7" "medsiglip-448:8:5" "rad-dino:8:14" "medsiglip-448:11:18" "rad-dino:11:2" "medsiglip-448:16:9" "rad-dino:16:16")
U=${UNITS[$SLURM_ARRAY_TASK_ID]}
echo "task=$SLURM_ARRAY_TASK_ID unit=$U host=$(hostname) cpu=$(lscpu | grep 'Model name' | sed 's/.*: *//') start=$(date)"
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then $PY -u qcp_run.py --selftest || exit 1; fi
$PY -u qcp_run.py --units "$U" --stages 0,1 --check_path --n_jobs 16 --out /orcd/pool/005/sebasmos/qcp_mlp_work/smoke/parts --work /orcd/pool/005/sebasmos/qcp_mlp_work/smoke/units
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
