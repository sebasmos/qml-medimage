#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --job-name=hk_e2
#SBATCH --array=0-23%24
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/hke2_%A_%a.log
# Control E2 (RUNBOOK.md): wider angle-scale grid for the projected kernels of the entangling circuits; one line of tasks_e2.tsv per task: model q seeds. CPU only (the added scales need Bloch vectors, not the fidelity Gram); resumable.
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
read MODEL Q SEEDS < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" tasks_e2.tsv)
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) model=$MODEL q=$Q seeds=$SEEDS"
python -u run_entangling_ext.py compute --model "$MODEL" --q "$Q" --seeds $SEEDS --out parts_ent_ext
echo "exit=$? end=$(date)"
