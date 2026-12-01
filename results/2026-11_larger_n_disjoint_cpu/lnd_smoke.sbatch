#!/bin/bash
#SBATCH --job-name=QLND_smoke
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_larger_n_disjoint_cpu/logs/%x_%j.log
# Smoke run on mit_quicktest: disjointness check + 1 Arm A (N=2000) + 1 Arm B (N=16000) unit.
# Writes to smoke/ only (never read by lnd_aggregate.py).
# Submit from clone root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_larger_n_disjoint_cpu/lnd_smoke.sbatch
mkdir -p /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_larger_n_disjoint_cpu/logs
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
"$PY" -B -u results/2026-11_larger_n_disjoint_cpu/lnd_run.py --smoke --n_jobs "$SLURM_CPUS_PER_TASK"
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
