#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --job-name=hk_ext
#SBATCH --array=0-47%48
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/hkext_%A_%a.log
# Control E1 (RUNBOOK.md): extended angle-scale grid of the tuned projected kernel; one line of tasks_ext.tsv per task: model q seeds label. CPU only; resumable (finished outputs are skipped).
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
read MODEL Q SEEDS LABEL < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" tasks_ext.tsv)
LABEL=${LABEL//_/ }
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) model=$MODEL q=$Q seeds=$SEEDS label=$LABEL"
python -u run_pqk_ext.py compute --model "$MODEL" --q "$Q" --seeds $SEEDS --label "$LABEL" --out parts_ext
echo "exit=$? end=$(date)"
