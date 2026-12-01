#!/bin/bash
# Smoke test of the wide-grid finding-label run (RUNBOOK section 9), on ONE node:
#  0  counts: the ViT-B/32 join of all 20 seeds, its checks and the clause (no model fitted)
#  A  same-node control: run.py of results/2026-11_two_repetition_finding_labels (unchanged) and run.py of this folder
#     fit the same stored units (Atelectasis, RAD-DINO, seeds 0 and 1, q = 4 and 8); transductive arm compared point by point
#  B  stored units through run.py of this folder compared with the stored production rows (other nodes), one ViT-B/32
#     item with its full-embedding candidates, and a resume pass
#  C  one stored unit at q = 16
# No seed of 10 to 19 is fitted. LIMIT (default 1800 s) is the wall-clock limit per fit of this job.
# Output in separate smoke folders. Submit from the clone root:  sbatch results/2026-11_two_repetition_finding_labels_widegrid/smoke.sbatch
#SBATCH --job-name=QFL_e2_smoke
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1386,node1605,node1928,node2613,node2621,node2627,node2633,node2635,node1320,node1404,node1312,node1702,node1632,node2805,node3207,node2003,node2010,node2501
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/orcd/pool/005/sebasmos/qfl_two_rep/logs/%x_%j.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/qfl_pyc_${SLURM_JOB_ID}
export QFL_TMP=/tmp/qfl_tmp_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}
mkdir -p "$QFL_TMP"; trap 'rm -rf "$QFL_TMP"' EXIT; trap 'rm -rf "$QFL_TMP"; exit 143' TERM
export SLURM_CPUS_PER_TASK=8          # streams side by side, 8 threads each
L=/orcd/pool/005/sebasmos/qfl_two_rep/logs
D=results/2026-11_two_repetition_finding_labels_widegrid
D1=results/2026-11_two_repetition_finding_labels
R=/orcd/pool/005/sebasmos/qfl_two_rep/e2_smoke
LIM=${LIMIT:-1800}
J=$SLURM_JOB_ID
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) limit=$LIM"
RC=0
$PY -u $D/run.py counts || RC=1
( QFL_D1_ROOT=$R/control_d1 $PY -u $D1/run.py item --label Atelectasis --model rad-dino --seeds 0,1 --qs 4,8 --no_full && QFL_E2_ROOT=$R/same_node $PY -u $D/run.py item --label Atelectasis --model rad-dino --seeds 0,1 --qs 4,8 --no_full --limit $LIM --n_jobs 8 ) > $L/QFL_e2_smoke_${J}_a.log 2>&1 &
PA=$!
( export QFL_E2_ROOT=$R/cross; $PY -u $D/run.py item --label "No Finding" --model medsiglip-v2 --seeds 2 --qs 6,11 --no_full --limit $LIM --n_jobs 8 && $PY -u $D/run.py item --label "Pleural Effusion" --model vit-b32-timm --seeds 3 --qs 4,8 --limit $LIM --n_jobs 8 && $PY -u $D/run.py item --label "No Finding" --model medsiglip-v2 --seeds 2 --qs 6,11 --no_full --limit $LIM --n_jobs 8 ) > $L/QFL_e2_smoke_${J}_b.log 2>&1 &
PB=$!
( QFL_E2_ROOT=$R/cross $PY -u $D/run.py item --label "Support Devices" --model rad-dino --seeds 4 --qs 16 --preps transductive --no_full --limit $LIM --n_jobs 8 ) > $L/QFL_e2_smoke_${J}_c.log 2>&1 &
PC=$!
wait $PA || RC=1; wait $PB || RC=1; wait $PC || RC=1
for s in a b c; do echo "== stream $s"; cat $L/QFL_e2_smoke_${J}_$s.log; done
echo "== same-node control"
QFL_E2_ROOT=$R/same_node QFL_E2_D1WORK=$R/control_d1/work QFL_E2_SMOKE_OUT=control_same_node.csv QFL_E2_SMOKE_TIMES=control_fit_times.csv $PY -u $D/run.py smoke_compare || RC=1
echo "== against the stored production rows"
QFL_E2_ROOT=$R/cross $PY -u $D/run.py smoke_compare || RC=1
echo "exit=$RC end=$(date)"
exit $RC
