#!/bin/bash
#SBATCH --job-name=O4_agg
#SBATCH --partition=mit_quicktest
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/o4_proposition_logs/O4_agg_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/o4_proposition_logs/O4_agg_%j.err

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
DIR="$REPO/results/2026-11_proposition_check_o4"

"$PY" -B -W error::SyntaxWarning "$DIR/verify_proof_symbolic.py" --write
"$PY" -B -W error::SyntaxWarning "$DIR/o4_aggregate.py" --parts "$DIR/parts" --out "$DIR" --proof-symbolic "$DIR/proof_symbolic_check.json"
"$PY" -B -W error::SyntaxWarning "$DIR/recompute_independent.py"
