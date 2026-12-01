#!/bin/bash
#SBATCH --job-name=pp_smoke
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_pool_provenance/logs/smoke_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_pool_provenance/logs/smoke_%j.err
# Smoke run on mit_quicktest: writes to smoke/ only (never read by pp_aggregate.py).
# Submit from clone root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_pool_provenance/pp_smoke.sbatch

set -u
REPO="/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
DIR="$REPO/results/2026-11_pool_provenance"
ENV="/orcd/pool/005/sebasmos/envs/qml-embed"
mkdir -p "$DIR/logs"

NV=$(ls -d "$ENV"/lib/python3*/site-packages/nvidia | head -1)
export LD_LIBRARY_PATH=$(ls -d "$NV"/*/lib | tr "\n" ":")"$ENV/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="/orcd/pool/006/lceli_shared/models/hf"
export HF_HUB_CACHE="/orcd/pool/006/lceli_shared/models/hf/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1

cd "$DIR" || exit 2
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"
"$ENV/bin/python" -B -u pp_run.py --smoke 2>&1 | grep -v "UNEXPECTED\|Loading weights\|^Key \|^---\|^Notes:\|can be ignored\|LOAD REPORT"
RC=${PIPESTATUS[0]}
echo "exit=$RC done=$(date -Is)"
exit $RC
