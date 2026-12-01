#!/bin/bash
# Same-node control of the smoke reproduction (RUNBOOK amendment 1): the stored unit MedSigLIP v2, q = 16, seed 0 is
# fitted on ONE node, side by side, by the stored script (unchanged), by run.py of this folder and by run.py of the
# wide-grid folder (transductive arm); control_compare.py then compares them with each other and with the stored and
# smoke units. A second, small unit (ViT-B/32, q = 6, seed 2) is added because its stored unit came from another CPU type.
# Output in separate control folders. Submit from the clone root:
#   sbatch results/2026-11_two_repetition_finding_labels/control.sbatch
#SBATCH --job-name=QFL_ctrl
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1386,node1605,node1928,node2613,node2621,node2627,node2633,node2635,node1320,node1404,node1312,node1702,node1632
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/orcd/pool/005/sebasmos/qfl_two_rep/logs/%x_%j.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/qfl_pyc_${SLURM_JOB_ID}
export SLURM_CPUS_PER_TASK=8          # three processes side by side, 8 threads each
R=/orcd/pool/005/sebasmos/qfl_two_rep/control
L=/orcd/pool/005/sebasmos/qfl_two_rep/logs
D1=results/2026-11_two_repetition_finding_labels
D2=results/2026-11_bands_two_repetition_widegrid
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
rm -f $D1/control_same_node.csv
RC=0
for U in "medsiglip-v2 16 0" "vit-b32-timm 6 2"; do
  set -- $U
  QR2_WORK=$R/stored QR2_STORE=$R/stored_private $PY -u results/2026-11_bands_two_repetition/run.py cell --model $1 --q $2 --seeds $3 --n_jobs 8 > $L/QFL_ctrl_${SLURM_JOB_ID}_stored_$1.log 2>&1 &
  P1=$!
  QFL_D1_ROOT=$R/d1 $PY -u $D1/run.py item --label insurance --model $1 --seeds $3 --qs $2 --no_full > $L/QFL_ctrl_${SLURM_JOB_ID}_d1_$1.log 2>&1 &
  P2=$!
  QFL_D2_ROOT=$R/d2 $PY -u $D2/run.py cell --model $1 --q $2 --seeds $3 --preps transductive --n_jobs 8 > $L/QFL_ctrl_${SLURM_JOB_ID}_d2_$1.log 2>&1 &
  P3=$!
  wait $P1 || RC=1; wait $P2 || RC=1; wait $P3 || RC=1
  echo "== $U fitted $(date) rc=$RC"
  $PY -u $D1/control_compare.py $R $1 $2 $3 || RC=1
done
QFL_D1_ROOT=/orcd/pool/005/sebasmos/qfl_two_rep/d1_smoke $PY -u $D1/run.py smoke_compare || RC=1
echo "exit=$RC end=$(date)"
exit $RC
