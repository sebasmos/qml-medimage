#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=n3_comorb
#SBATCH --array=0-107%9
#SBATCH --requeue
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_n3/results/2026-11_method_comorbidity_labels/logs/n3_%A_%a.log
# tasks 0-53   : main grid, (encoder, q, composite) = (T/18, (T/6)%3, C(T%6+1))
# tasks 54-107 : permuted-label null, same mapping on T-54. Untestable composites exit 0 immediately.
cd /home/sebasmos/orcd/pool/code/quantum/_wt_n3
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
MODELS=(medsiglip-448-v2 rad-dino xraysiglip); QS=(4 8 16)
T=$SLURM_ARRAY_TASK_ID
R=results/2026-11_method_comorbidity_labels/run.py
NULL=""
if [ $T -ge 54 ]; then NULL="--null"; T=$((T-54)); fi
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) branch=$(git branch --show-current) commit=$(git rev-parse --short HEAD) null=$NULL"
python -u $R compute $NULL --model ${MODELS[$((T/18))]} --q ${QS[$(((T/6)%3))]} --label C$((T%6+1)) --n_jobs 8
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
