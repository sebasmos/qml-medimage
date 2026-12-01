#!/bin/bash
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --constraint=rocky8
#SBATCH --requeue
#SBATCH --job-name=hk_ent
#SBATCH --array=0-59%6
#SBATCH --exclude=node1700,node1801,node4004,node4007,node4008,node5003,node5004,node5005,node5101,node5103,node5104,node5106,node5202,node5203,node5204,node5603,node5500-c1,node5501-c1,node5502-c1,node5600-c1,node5601-c1,node5602-c1,node5700-c1,node5701-c1,node5702-c1,node5800-c1,node5801-c1,node5802-c1,node5900-c1
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/ent_%A_%a.log
# Follow-up C4: entangling feature maps at q = 64, 128, 256 on GPUs. task = 6 * seed + cell (cell = model x q); seeds 0-9. FIRST_SEED env shifts the seeds (10 for the second batch).
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
module load miniforge/24.3.0-0
conda activate qml-medimage
NV=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
MODELS=(medsiglip-448-v2 rad-dino); QS=(64 128 256)
CELL=$((SLURM_ARRAY_TASK_ID % 6)); SEED=$(( ${FIRST_SEED:-0} + SLURM_ARRAY_TASK_ID / 6 ))
MODEL=${MODELS[$((CELL / 3))]}; Q=${QS[$((CELL % 3))]}
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) start=$(date) commit=$(git rev-parse --short HEAD) model=$MODEL q=$Q seed=$SEED"
[ -f parts_ent/res_${MODEL}_q${Q}_s${SEED}.csv ] && { echo "already done"; exit 0; }
python -u run_entangling.py compute --model "$MODEL" --q "$Q" --seeds $SEED --gpu --out parts_ent
echo "exit=$? end=$(date)"
