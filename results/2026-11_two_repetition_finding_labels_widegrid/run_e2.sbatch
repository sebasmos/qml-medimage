#!/bin/bash
# Wide-grid finding-label run. The 360 (label, encoder, seed) items are split into 60 fixed worker shares (item index
# % 60, six items each); an item is the five qubit counts under both preprocessing arms (quantum and RBF grids, PCA
# candidates) and, for ViT-B/32, the full-embedding unit. Array task T of 30 runs two shares side by side, 8 CPUs each:
# T and T + 30. Resumable per unit. LIMIT (seconds of wall clock per fit) is required; ROUND, QCS and RBFCS name a later
# round with further values of C (an empty list is written as "none").
#   sbatch --export=ALL,LIMIT=<seconds> results/2026-11_two_repetition_finding_labels_widegrid/run_e2.sbatch
#SBATCH --job-name=QFL_e2
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1386,node1605,node1928,node2613,node2621,node2627,node2633,node2635,node1320,node1404,node1312,node1702,node1632,node2805,node3207,node2003,node2010,node2501
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --array=0-29
#SBATCH --output=/orcd/pool/005/sebasmos/qfl_two_rep/logs/%x_%A_%a.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/qfl_pyc_${SLURM_JOB_ID}
export QFL_TMP=/tmp/qfl_tmp_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}
mkdir -p "$QFL_TMP"; trap 'rm -rf "$QFL_TMP"' EXIT; trap 'rm -rf "$QFL_TMP"; exit 143' TERM
export SLURM_CPUS_PER_TASK=8          # streams side by side, 8 threads each
L=/orcd/pool/005/sebasmos/qfl_two_rep/logs
RUN=results/2026-11_two_repetition_finding_labels_widegrid/run.py
T=$SLURM_ARRAY_TASK_ID
[ -n "$LIMIT" ] || { echo "LIMIT is not set"; exit 1; }
EXTRA="--round ${ROUND:-r1}"
[ -n "$QCS" ] && EXTRA="$EXTRA --q_cs ${QCS/none/}"
[ -n "$RBFCS" ] && EXTRA="$EXTRA --rbf_cs ${RBFCS/none/}"
echo "task=$T host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) limit=$LIMIT $EXTRA"
$PY -u $RUN worker --index $T --of 60 --limit $LIMIT --n_jobs 8 $EXTRA >> $L/QFL_e2_${SLURM_ARRAY_JOB_ID}_${T}_a.log 2>&1 &
P1=$!
$PY -u $RUN worker --index $((T + 30)) --of 60 --limit $LIMIT --n_jobs 8 $EXTRA >> $L/QFL_e2_${SLURM_ARRAY_JOB_ID}_${T}_b.log 2>&1 &
P2=$!
wait $P1; R1=$?
wait $P2; R2=$?
echo "exit=$R1,$R2 end=$(date)"
[ $R1 -eq 0 ] && [ $R2 -eq 0 ]
