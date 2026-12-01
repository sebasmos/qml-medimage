#!/bin/bash
# Profile of fits at C = 100,000 (the first further value of C): two hard units, train-only arm, with the limit LIMIT
# (default 1800 s). Timings and counts only are read from it. Output in a separate profile folder.
# Submit from the clone root:  sbatch results/2026-11_bands_two_repetition_edges/profile.sbatch
#SBATCH --job-name=QFL_e1_prof
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1386,node1605,node1928,node2613,node2621,node2627,node2633,node2635,node1320,node1404,node1312,node1702,node1632,node2805,node3207,node2003,node2010,node2501
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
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
export QFL_E1_ROOT=/orcd/pool/005/sebasmos/qfl_two_rep/e1_smoke/profile
LIM=${LIMIT:-1800}
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) limit=$LIM"
$PY -u $D/run.py cell --model rad-dino --q 4 --seeds 0 --preps train_only --round p5 --cs 100000.0 --limit $LIM --n_jobs 8 > $L/QFL_e1_prof_${SLURM_JOB_ID}_a.log 2>&1 &
PA=$!
$PY -u $D/run.py cell --model medsiglip-v2 --q 8 --seeds 3 --preps train_only --round p5 --cs 100000.0 --limit $LIM --n_jobs 8 > $L/QFL_e1_prof_${SLURM_JOB_ID}_b.log 2>&1 &
PB=$!
RC=0
wait $PA || RC=1; wait $PB || RC=1
cat $L/QFL_e1_prof_${SLURM_JOB_ID}_a.log $L/QFL_e1_prof_${SLURM_JOB_ID}_b.log
echo "exit=$RC end=$(date)"
exit $RC
