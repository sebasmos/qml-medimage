#!/bin/bash
# Smoke test of the finding-label run (RUNBOOK sections 7 and 9). No seed of 10 to 19 is fitted.
#  1. counts: the join of all 20 seeds, its checks and the clause (no model fitted)
#  2. stored insurance units refitted through this folder's run.py (label insurance), one of them at q = 16
#  3. finding-label units of seeds 0 and 1 (compared with the tracked rows of the stored finding-label run)
#  4. a resume pass and the comparison with the stored unit rows (smoke_check.csv)
# Output in separate smoke folders. Submit from the clone root:
#   sbatch results/2026-11_two_repetition_finding_labels/smoke.sbatch
#SBATCH --job-name=QFL_d1_smoke
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1386,node1605,node1928,node2613,node2621,node2627,node2633,node2635,node1320,node1404,node1312,node1702,node1632
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/orcd/pool/005/sebasmos/qfl_two_rep/logs/%x_%j.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/qfl_pyc_${SLURM_JOB_ID}
export QFL_D1_ROOT=/orcd/pool/005/sebasmos/qfl_two_rep/d1_smoke
export SLURM_CPUS_PER_TASK=8          # two processes side by side, 8 threads each
D=results/2026-11_two_repetition_finding_labels
L=/orcd/pool/005/sebasmos/qfl_two_rep/logs
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
RC=0
$PY -u $D/run.py item --label insurance --model medsiglip-v2 --seeds 0 --qs 16 --no_full > $L/QFL_d1_smoke_${SLURM_JOB_ID}_q16.log 2>&1 &
P1=$!
$PY -u $D/run.py counts || RC=1
$PY -u $D/run.py item --label insurance --model rad-dino --seeds 0,1 --qs 4,11 || RC=1
$PY -u $D/run.py item --label insurance --model vit-b32-timm --seeds 2 --qs 6 --no_full || RC=1
$PY -u $D/run.py item --label Atelectasis --model rad-dino --seeds 0,1 --qs 4,8 || RC=1
$PY -u $D/run.py item --label "No Finding" --model medsiglip-v2 --seeds 0 --qs 4,6 --no_full || RC=1
$PY -u $D/run.py item --label Atelectasis --model rad-dino --seeds 0,1 --qs 4,8 || RC=1
wait $P1 || RC=1
echo "== q16 log"; cat $L/QFL_d1_smoke_${SLURM_JOB_ID}_q16.log
$PY -u $D/run.py smoke_compare || RC=1
echo "exit=$RC end=$(date)"
exit $RC
