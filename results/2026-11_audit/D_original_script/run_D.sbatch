#!/bin/bash
#SBATCH --job-name=audD
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/quantum/experiments/D_original_script/logs/D_%A_%a.log
# Check D: original script, unmodified, from the 27 Apr worktree (795e6653, identical to HEAD).
# Array index -> (q, seed, norm). Usage: sbatch --array=0-7 run_D.sbatch
set -u
EXP=/orcd/pool/005/sebasmos/code/quantum/experiments/D_original_script
WT=/orcd/pool/005/sebasmos/code/quantum/QML-MedImage-history/2026-04-27_795e6653_orcd-april
QS=(4 4 4 4 8 8 8 8); SEEDS=(0 1 0 1 0 1 0 1); NORMS=(trace trace none none trace trace none none)
i=${SLURM_ARRAY_TASK_ID}; Q=${QS[$i]}; SEED=${SEEDS[$i]}; NORM=${NORMS[$i]}
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate qml-medimage
NV=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")$CONDA_PREFIX/lib/python3.11/site-packages/cuquantum/lib:${LD_LIBRARY_PATH:-}
# CuPy JIT-compiles new kernels (q8 needs ones not in ~/.cupy/kernel_cache) and needs the CUDA headers
export CUDA_PATH=$NV/cuda_runtime
python -c "from cuquantum import cutensornet as cutn; h=cutn.create(); print('cutn ok'); cutn.destroy(h)" || { echo "cutensornet load failed"; exit 3; }
echo "job ${SLURM_JOB_ID} task $i q=$Q seed=$SEED norm=$NORM on $(hostname) $(date)"
nvidia-smi --query-gpu=name --format=csv,noheader
OUT=$EXP/out/${NORM}/q${Q}/seed_${SEED}
LOG=$EXP/instr/${NORM}_q${Q}_seed${SEED}.jsonl
mkdir -p $OUT $EXP/instr; rm -f $LOG
cd $WT
python -u $EXP/instrument_run.py $WT/scripts/qsvm_cuda_embeddings_insurance.py $LOG -- \
    --data_path        /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds/seed_${SEED} \
    --data_type_filter data_type9 \
    --output_dir       $OUT \
    --qubits           $Q \
    --normalize_method $NORM \
    --c_values         "1.0" \
    --num_seeds        1 \
    --single_mode
echo "python exit $? at $(date)"
