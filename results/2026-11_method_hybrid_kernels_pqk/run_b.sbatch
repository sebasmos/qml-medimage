#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --job-name=hk_b
#SBATCH --array=0-133%100
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/hkb_%A_%a.log
# Follow-ups B, C1, C2, C3 and C5 (version 3 of run_b.py): one line of tasks_b.tsv per task: model q seeds label planted ntrain draw [flip]
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
read MODEL Q SEEDS LABEL PLANTED NTRAIN DRAW FLIP < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" tasks_b.tsv)
LABEL=${LABEL//_/ }
FLIP=${FLIP:-0.10}
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) model=$MODEL q=$Q seeds=$SEEDS label=$LABEL planted=$PLANTED ntrain=$NTRAIN flip=$FLIP"
python -u run_b.py compute --model "$MODEL" --q "$Q" --seeds $SEEDS --label "$LABEL" --planted $PLANTED --ntrain $NTRAIN --draw $DRAW --flip $FLIP --out parts_b
echo "exit=$? end=$(date)"
