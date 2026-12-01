#!/bin/bash
#SBATCH --job-name=QHP_refit
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/qhp_picks/refit/QHP_refit_%j.log
# One stored unit refitted with the stored script run_b.py, unchanged (RUNBOOK.md, amendment 2, point 2).
# CPU only: no GPU is requested. Thread settings and memory as in run_b.sbatch of the source run.
C=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
cd $C/results/2026-11_hybrid_selection_picks
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) python=$(which python)"
python -u qhp_refit.py run --model rad-dino --q 4 --seed 3 --out $C/work/qhp_picks/refit
echo "exit=$? end=$(date)"
