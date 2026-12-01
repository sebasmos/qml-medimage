#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=g2_s1
#SBATCH --array=0-8
#SBATCH --requeue
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_g2/results/2026-11_method_chexpert_labels/logs/g2s1_%A_%a.log
# S1 trained-kernel pipeline (imported unchanged from _wt_s1) on the top-3 labels by r at q=8 (top3.json):
# No Finding, Pleural Effusion, Atelectasis; 3 encoders; q=8; seeds 0-4.  Task T: label T/3, encoder T%3.
cd /home/sebasmos/orcd/pool/code/quantum/_wt_g2
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
MODELS=(medsiglip-448-v2 rad-dino xraysiglip); LABELS=("No Finding" "Pleural Effusion" "Atelectasis")
T=$SLURM_ARRAY_TASK_ID
echo "task=$T host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) label=${LABELS[$((T/3))]} model=${MODELS[$((T%3))]}"
python -u results/2026-11_method_chexpert_labels/run.py s1 --model ${MODELS[$((T%3))]} --label "${LABELS[$((T/3))]}" --q 8 --seeds 0-4
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
