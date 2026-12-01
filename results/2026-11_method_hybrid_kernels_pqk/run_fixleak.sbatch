#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --job-name=hk_fixleak
#SBATCH --array=0-7%8
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/hkfixleak_%A_%a.log
# Control L1 (RUNBOOK.md): run_b.py with the MinMax step fitted on the training rows only; one line of tasks_fixleak.tsv per task. Results in parts_fixleak.
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
read MODEL Q SEEDS LABEL PLANTED NTRAIN DRAW FLIP < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" tasks_fixleak.tsv)
LABEL=${LABEL//_/ }
FLIP=${FLIP:-0.10}
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) model=$MODEL q=$Q seeds=$SEEDS label=$LABEL planted=$PLANTED ntrain=$NTRAIN flip=$FLIP"
python -u run_fixleak.py compute --model "$MODEL" --q "$Q" --seeds $SEEDS --label "$LABEL" --planted $PLANTED --ntrain $NTRAIN --draw $DRAW --flip $FLIP --out parts_fixleak
echo "exit=$? end=$(date)"
