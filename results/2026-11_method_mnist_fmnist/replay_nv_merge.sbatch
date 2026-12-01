#!/bin/bash
#SBATCH --job-name=r5b_replay
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/orcd/pool/005/sebasmos/code/quantum/_wt_r5/results/2026-11_method_mnist_fmnist/logs/%x_%j.out
# Replay of R5b part A, last step: re-assembles the authors' kernel from the stored rank parts (out_nv/chunks) and rewrites out_nv/nv_info_q*.json and out_nv/nv_results_q*.csv in place.
# The checksums of the rewritten files must equal those in checksums.md5 (md5sum -c checksums.md5); no GPU needed.
module load miniforge/24.3.0-0
source $(conda info --base)/etc/profile.d/conda.sh
conda activate qml-medimage
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd /orcd/pool/005/sebasmos/code/quantum/_wt_r5/results/2026-11_method_mnist_fmnist
md5sum out_nv/nv_info_q128.json out_nv/nv_results_q128.csv out_nv/nv_info_q784.json out_nv/nv_results_q784.csv > /tmp/r5b_nv_before_$SLURM_JOB_ID.md5
cat /tmp/r5b_nv_before_$SLURM_JOB_ID.md5
python -u nv_merge.py --feat nv_feat_q784.npz --q 784 --size 6 --tag nv --out out_nv | tail -3
python -u nv_merge.py --feat nv_feat_q128.npz --q 128 --size 6 --tag nv --out out_nv | tail -3
md5sum out_nv/nv_info_q128.json out_nv/nv_results_q128.csv out_nv/nv_info_q784.json out_nv/nv_results_q784.csv > /tmp/r5b_nv_after_$SLURM_JOB_ID.md5
cat /tmp/r5b_nv_after_$SLURM_JOB_ID.md5
if diff /tmp/r5b_nv_before_$SLURM_JOB_ID.md5 /tmp/r5b_nv_after_$SLURM_JOB_ID.md5; then echo "REPLAY IDENTICAL"; else echo "REPLAY DIFFERS"; fi
