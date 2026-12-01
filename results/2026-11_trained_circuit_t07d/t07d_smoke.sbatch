#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --job-name=QE3_smoke
#SBATCH --output=/orcd/pool/005/sebasmos/qml_t07d_private/logs/%x_%j.log
# T07d smoke test: code path and timing only. Seeds 18 and 19 at q = 4 (outside the design), read from the smoke store of T07c, written to a scratch folder outside the repository.
D=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_trained_circuit_t07d
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd $D || exit 2
# compiled Python files go to a folder on the node, not to the __pycache__ folders of the shared tree (RUNBOOK amendment 3)
export PYTHONPYCACHEPREFIX=/tmp/qe3_pyc_${SLURM_JOB_ID:-x}
export T07D_SMOKE=1
S=/orcd/pool/005/sebasmos/qml_t07d_private/smoke
C=/orcd/pool/005/sebasmos/qml_t07c_private/smoke
rm -rf $S/root $S/priv $S/root2 $S/priv2
export T07D_ROOT=$S/root T07D_PRIV=$S/priv T07D_SRC=$C/priv T07D_T7C_PARTS=$C/root/parts_stage2
mkdir -p $T07D_ROOT $T07D_PRIV
touch $S/marker
set -e -o pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "=== selftest"; $PY -u run_t07d.py selftest
echo "=== timing q=64, serial and pool of 3"; $PY -u run_t07d.py timing --model rad-dino --q 64 --par 3 | grep -v "^done"
echo "=== timing q=12"; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -u run_t07d.py timing --model rad-dino --q 12 | grep -v "^done"
echo "=== stage A and stage B at q=4, seeds 18 and 19"
for M in rad-dino medsiglip-448-v2; do for SD in 18 19; do
  T0=$(date +%s); $PY -u run_t07d.py stageA --model $M --q 4 --seed $SD | tail -2 | cut -c1-70
  $PY -u run_t07d.py stageB --model $M --q 4 --seed $SD --kernel both | grep -E "trained:|done" | cut -c1-150; echo "$(( $(date +%s) - T0 )) s"
done; done
echo "=== resume check: second calls must say already done"
$PY -u run_t07d.py stageA --model rad-dino --q 4 --seed 18 | tail -2 | cut -c1-20
$PY -u run_t07d.py stageB --model rad-dino --q 4 --seed 18 | tail -3 | cut -c1-20
echo "=== the worker pool gives the same files as one process (rad-dino q=4 seed 18, split as in production)"
export T07D_ROOT=$S/root2 T07D_PRIV=$S/priv2; mkdir -p $T07D_ROOT $T07D_PRIV
$PY -u run_t07d.py stageA --model rad-dino --q 4 --seed 18 --par 3 | tail -1
$PY -u run_t07d.py stageB --model rad-dino --q 4 --seed 18 --kernel pqk | tail -1
$PY -u run_t07d.py stageB --model rad-dino --q 4 --seed 18 --kernel fid --par 3 | tail -1
for f in parts_stageA/res_rad-dino_q4_insurance_none_n0_d0_s18.csv parts_stageB/res_rad-dino_q4_insurance_none_n0_d0_s18_fid.csv parts_stageB/res_rad-dino_q4_insurance_none_n0_d0_s18_pqk.csv parts_stageB/curve_rad-dino_q4_s18_fid.csv parts_stageB/curve_rad-dino_q4_s18_pqk.csv; do
  cmp $S/root/$f $S/root2/$f && echo "identical: $f"
done
export T07D_ROOT=$S/root T07D_PRIV=$S/priv
echo "=== the T07c store was not written"; echo "files of the T07c smoke store newer than the start of this job: $(find $C/priv -newer $S/marker -type f | wc -l)"
echo "=== aggregation (2 seeds: classes print as missing; the trained replicas differ from the T07c smoke rows by design, those were forced to gain 0.2)"
T07D_SEEDS=18,19 $PY -u aggregate_t07d.py stageA stageB
echo "=== files"; ls $T07D_ROOT; wc -l $T07D_ROOT/*.csv $T07D_ROOT/*.md | tail -20
cut -d, -f1-6 $T07D_ROOT/t07d_A_validity.csv; cut -d, -f1-9 $T07D_ROOT/t07d_B_training.csv
echo "SMOKE PASSED $(date)"
