#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --job-name=hk_c7m
#SBATCH --array=0-159%80
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/hkc7m_%A_%a.log
# Control H2 (RUNBOOK.md): structure-matched classical set C7m against the hybrid set; one line of tasks_c7m.tsv per task: model q seeds label ntrain draw. Classical kernels only; resumable (finished outputs are skipped).
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
read MODEL Q SEEDS LABEL NTRAIN DRAW < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" tasks_c7m.tsv)
LABEL=${LABEL//_/ }
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) model=$MODEL q=$Q seeds=$SEEDS label=$LABEL ntrain=$NTRAIN draw=$DRAW"
python -u run_c7m.py compute --model "$MODEL" --q "$Q" --seeds $SEEDS --label "$LABEL" --ntrain $NTRAIN --draw $DRAW --out parts_c7m
echo "exit=$? end=$(date)"
