#!/bin/bash
# Smoke test of the edge run (RUNBOOK section 7), three streams side by side on ONE node:
#  A  same-node control: the stored script of results/2026-11_bands_two_repetition_widegrid (unchanged) and run.py of
#     this folder fit one stored unit, both preprocessing arms; the 42 shared grid points are compared point by point
#  B  three stored units through run.py of this folder, compared with the stored production rows (other nodes); a resume pass
#  C  one stored unit at q = 16 (transductive arm)
# The wall-clock limit of this job (LIMIT, default 1800 s) is also the profile from which the production limit is fixed.
# Output in separate smoke folders. Submit from the clone root:  sbatch results/2026-11_bands_two_repetition_edges/smoke.sbatch
#SBATCH --job-name=QFL_e1_smoke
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
D=results/2026-11_bands_two_repetition_edges
D2=results/2026-11_bands_two_repetition_widegrid
R=/orcd/pool/005/sebasmos/qfl_two_rep/e1_smoke
LIM=${LIMIT:-1800}
J=$SLURM_JOB_ID
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) limit=$LIM"
( QFL_D2_ROOT=$R/control_d2 $PY -u $D2/run.py cell --model rad-dino --q 4 --seeds 0 --n_jobs 8 && QFL_E1_ROOT=$R/same_node $PY -u $D/run.py cell --model rad-dino --q 4 --seeds 0 --limit $LIM --n_jobs 8 ) > $L/QFL_e1_smoke_${J}_a.log 2>&1 &
PA=$!
( export QFL_E1_ROOT=$R/cross; $PY -u $D/run.py cell --model vit-b32-timm --q 6 --seeds 1 --limit $LIM --n_jobs 8 && $PY -u $D/run.py cell --model medsiglip-v2 --q 11 --seeds 15 --limit $LIM --n_jobs 8 && $PY -u $D/run.py cell --model rad-dino --q 4 --seeds 10 --limit $LIM --n_jobs 8 && $PY -u $D/run.py cell --model rad-dino --q 4 --seeds 10 --limit $LIM --n_jobs 8 ) > $L/QFL_e1_smoke_${J}_b.log 2>&1 &
PB=$!
( QFL_E1_ROOT=$R/cross $PY -u $D/run.py cell --model medsiglip-v2 --q 16 --seeds 0 --preps transductive --limit $LIM --n_jobs 8 ) > $L/QFL_e1_smoke_${J}_c.log 2>&1 &
PC=$!
RC=0
wait $PA || RC=1; wait $PB || RC=1; wait $PC || RC=1
for s in a b c; do echo "== stream $s"; cat $L/QFL_e1_smoke_${J}_$s.log; done
echo "== same-node control"
QFL_E1_ROOT=$R/same_node QFL_E1_D2GRID=$R/control_d2/work/grid QFL_E1_SMOKE_OUT=control_same_node.csv $PY -u $D/run.py smoke_compare || RC=1
echo "== against the stored production rows"
QFL_E1_ROOT=$R/cross $PY -u $D/run.py smoke_compare || RC=1
echo "exit=$RC end=$(date)"
exit $RC
