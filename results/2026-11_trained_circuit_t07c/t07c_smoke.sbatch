#!/bin/bash
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --job-name=QT7C_smoke
#SBATCH --output=/orcd/pool/005/sebasmos/qml_t07c_private/logs/%x_%j.log
# T07c smoke test: code path and timing only, on seeds 17 to 19 (outside the design), in a scratch folder outside the repository.
D=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_trained_circuit_t07c
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd $D || exit 2
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
S=/orcd/pool/005/sebasmos/qml_t07c_private/smoke
export T07C_ROOT=$S/root T07C_PRIV=$S/priv
mkdir -p $T07C_ROOT $T07C_PRIV
set -e -o pipefail
echo "=== selftest"; $PY -u run_t07c.py selftest
echo "=== timing q=64"; $PY -u run_t07c.py timing --model rad-dino --q 64
echo "=== stage 1 at q=4, seeds 18 and 19"
for M in rad-dino medsiglip-448-v2; do for SD in 18 19; do for G in 0.05 0.2 0.8; do
  T0=$(date +%s); $PY -u run_t07c.py stage1 --model $M --q 4 --seed $SD --gain $G | tail -3; echo "$(( $(date +%s) - T0 )) s"
done; done; done
T07C_S1_SEEDS=18,19 $PY -u aggregate_t07c.py stage1
# the smoke forces the q=4 cells to 'passed' at gain 0.2 so that the stage-2 code path runs whatever stage 1 said
$PY - <<'PYEOF'
import json, os
p = os.path.join(os.environ['T07C_ROOT'], 'selection.json')
z = json.load(open(p))
print('smoke stage-1 statuses:', {k: v['status'] for k, v in z['cells'].items()})
for k in ('fid_q4', 'pqk_q4'):
    z['cells'][k] = dict(status='passed', gain=0.2, forced_by_smoke=True)
json.dump(z, open(p, 'w'), indent=1)
PYEOF
echo "=== stage 2 at q=4, seeds 17 to 19"
for M in rad-dino medsiglip-448-v2; do for SD in 17 18 19; do
  T0=$(date +%s); $PY -u run_t07c.py stage2 --model $M --q 4 --seed $SD | tail -2 | cut -c1-60; echo "$(( $(date +%s) - T0 )) s"
done; done
echo "=== resume check: second call must say already done"; $PY -u run_t07c.py stage2 --model rad-dino --q 4 --seed 17 | tail -2 | cut -c1-20
T07C_S2_SEEDS=17,18,19 $PY -u aggregate_t07c.py stage2
echo "=== files"; ls $T07C_ROOT; wc -l $T07C_ROOT/*.csv $T07C_ROOT/*.md | tail -12
echo "SMOKE PASSED $(date)"
