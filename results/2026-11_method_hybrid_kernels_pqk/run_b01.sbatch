#!/bin/bash
#SBATCH --job-name=b01
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/orcd/pool/005/sebasmos/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/%x_%A_%a.out
# B01: run_b_public.py on public non-medical data. usage:
#   MODEL=dyrk1a Q=8 PLANTED=none OUT=parts_b01 sbatch --array=0-99%40 --job-name=b01_dyrk1a_q8 run_b01.sbatch        (array index = seed; SEEDS_PER_TASK seeds per task, default 1)
module load miniforge/24.3.0-0
source $(conda info --base)/etc/profile.d/conda.sh
conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cd /orcd/pool/005/sebasmos/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
K=${SEEDS_PER_TASK:-1}
S0=$((SLURM_ARRAY_TASK_ID * K)); S1=$((S0 + K - 1))
python -u run_b_public.py compute --model ${MODEL:?set MODEL} --q ${Q:?set Q} --seeds ${S0}-${S1} --planted ${PLANTED:-none} --out ${OUT:-parts_b01}
