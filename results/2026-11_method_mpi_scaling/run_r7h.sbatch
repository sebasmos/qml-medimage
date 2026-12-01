#!/bin/bash
#SBATCH --job-name=r7h
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=02:30:00
#SBATCH --requeue
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_r7/results/2026-11_method_mpi_scaling/logs/r7h_%x_%j.log
# R7h worker (copy of run_r7g.sbatch) loop: ONE allocation of the GPUs on ONE node runs every listed run back to back (same node for 1, 2 and 4 GPUs).
# usage: sbatch -w node4801 -p mit_preemptable,mit_normal_gpu --gres=gpu:h200:4 --ntasks=4 --job-name=r7h_h200 --export=ALL,TAGP=h200,OUTD=out_r7g_h200,RUNS="1:64:400:1 1:128:200:1 4:64:400:1 ..." run_r7g.sbatch
# RUNS items are g:q:n:rep (g GPUs, q qubits, n points, repetition number). Resumable: an item whose tag is already in OUTD/results.jsonl is skipped.
set -u
D=/orcd/pool/005/sebasmos/code/quantum/_wt_r7/results/2026-11_method_mpi_scaling
cd $D; mkdir -p $OUTD logs
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate qml-medimage
NV=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")$CONDA_PREFIX/lib/python3.11/site-packages/cuquantum/lib:${LD_LIBRARY_PATH:-}
echo job $SLURM_JOB_ID host $(hostname); nvidia-smi --query-gpu=index,name --format=csv,noheader
for it in $RUNS; do
  IFS=: read g q n rep <<< "$it"
  tag=${TAGP}_q${q}_n${n}_g${g}_rep${rep}
  if [ -f $OUTD/results.jsonl ] && grep -q "\"tag\": \"$tag\"" $OUTD/results.jsonl; then echo skip $tag; continue; fi
  CV=$(seq -s, 0 $((g-1)))
  echo "== $tag on $(hostname) GPUs $CV $(date +%T)"
  CUDA_VISIBLE_DEVICES=$CV mpirun -np $g python -u bench_mpi.py --n $n --q $q --tag $tag --out $OUTD
done
echo finished $(date +%T)
