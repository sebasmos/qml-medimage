#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=n3_counts
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_n3/results/2026-11_method_comorbidity_labels/logs/n3_counts_%j.log
cd /home/sebasmos/orcd/pool/code/quantum/_wt_n3
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python -u results/2026-11_method_comorbidity_labels/run.py counts
