#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --job-name=hk_neg
#SBATCH --array=0-47%48
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/hkneg_%A_%a.log
# Controls N1 (negative control, permuted labels) and P1 (planted-signal control at 64 to 256 qubits), RUNBOOK.md: one line of tasks_neg.tsv per task: model q seeds label planted ntrain draw flip. Same code as run_b.py; results in parts_neg, apart from parts_b.
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
read MODEL Q SEEDS LABEL PLANTED NTRAIN DRAW FLIP < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" tasks_neg.tsv)
LABEL=${LABEL//_/ }
FLIP=${FLIP:-0.10}
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) model=$MODEL q=$Q seeds=$SEEDS label=$LABEL planted=$PLANTED ntrain=$NTRAIN flip=$FLIP"
python -u run_b.py compute --model "$MODEL" --q "$Q" --seeds $SEEDS --label "$LABEL" --planted $PLANTED --ntrain $NTRAIN --draw $DRAW --flip $FLIP --out parts_neg
echo "exit=$? end=$(date)"
