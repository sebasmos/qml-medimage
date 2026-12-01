#!/bin/bash
#SBATCH --job-name=QTN_multi
#SBATCH --partition=mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1600,node1605,node3108,node2103,node2104,node2300,node1459,node1618,node4407,node2301
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=192G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/qtn_large_q/logs/%x_%A_%a.out
# Four production workers of results/2026-11_favourable_regime_large_q in one job (16 CPUs and 48 GB each, the same worker
# as flq_cpu.sbatch runs one of): the scheduler started the jobs of this run one at a time on the evening of 20 Nov 2026,
# so one job carries four workers.  Each worker has its own log and its own claims (--wid).
#   sbatch --array=0-7 flq_multi.sbatch
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_large_q || exit 1
ENVP=/home/sebasmos/.conda/envs/qml-medimage
L=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/qtn_large_q/logs
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX=/tmp/qtn_pyc_${SLURM_JOB_ID}     # nothing is written into the code folders
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
echo "job=$SLURM_JOB_ID task=${SLURM_ARRAY_TASK_ID:-0} host=$(hostname) cpu=$(lscpu | grep 'Model name' | sed 's/.*: *//') cpus=${SLURM_CPUS_PER_TASK} restart=${SLURM_RESTART_COUNT:-0} start=$(date)"
PIDS=""
trap 'kill -TERM $PIDS 2>/dev/null' TERM
for i in 0 1 2 3; do
  $ENVP/bin/python -u flq_run.py --step work --units units_prod.txt --need_go --go_wait 45 --idle_exit 30 --build_q 20,24,28,32 --sv_mem_gb 36 \
    --n_jobs 16 --wid $i > $L/QTN_multi_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}_w$i.out 2>&1 &
  PIDS="$PIDS $!"
done
while [ -n "$(jobs -rp)" ]; do wait; done
echo "end=$(date)"
