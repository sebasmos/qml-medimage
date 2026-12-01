#!/bin/bash
#SBATCH --job-name=K_dc_extract
#SBATCH --array=0-9%3
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/experiments/K_extract_extra_encoders/logs/extract_%x_t%a_%A_%a.out
# DEVICE CHECK (5 Nov 2026): same as extract_multi_cpu.sbatch but writes to OUTROOT. usage: OUTROOT=<dir> ENCODERS="vit16-in21k" OFFSETS="0" sbatch --array=1-3 extract_device_check.sbatch
# usage (original): sbatch --export=ALL,ENCODERS="dinov2-base biomedclip xraysiglip",OFFSETS="0 10" --job-name=K_multi extract_multi.sbatch
# task i handles seeds i + o for o in OFFSETS (default "0 10")
# CPU variant of extract_multi.sbatch (same env and script; torch on 16 cores). Used for seeds 10-19 while the GPU QoS cap (2 GPUs) is held.
# 20 per encoder: the mit_normal_gpu QoS allows 64 submitted jobs per user and another array holds ~50).
# Resumable: a (encoder, seed) whose done.json + parquet files exist is skipped by the script.
set -u
: "${ENCODERS:?set ENCODERS}"
W=/home/sebasmos/orcd/pool/code/quantum/experiments/K_extract_extra_encoders
ENV=/home/sebasmos/orcd/pool/envs/qml-embed
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
conda activate $ENV
NV=$(ls -d $ENV/lib/python3*/site-packages/nvidia | head -1)
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")$ENV/lib:${LD_LIBRARY_PATH:-}
export HF_HOME=/orcd/pool/006/lceli_shared/models/hf
export HF_HUB_CACHE=$HF_HOME/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host=$(hostname) job=$SLURM_JOB_ID task=$SLURM_ARRAY_TASK_ID encoders=$ENCODERS start=$(date)"
echo cpu-only
cd $W
RC=0
for ENC in $ENCODERS; do
  for OFF in ${OFFSETS:-0 10}; do SEED=$((SLURM_ARRAY_TASK_ID + OFF))
    echo "=== $ENC seed $SEED $(date)"
    python -u scripts/extract_embeddings.py --encoder $ENC --seed $SEED --batch ${BATCH:-32} --out-root ${OUTROOT:?set OUTROOT} 2>&1 | grep -v "UNEXPECTED\|Loading weights\|^Key \|^---\|^$\|Notes:\|can be ignored\|LOAD REPORT"
    r=${PIPESTATUS[0]}; [ $r -ne 0 ] && RC=$r && echo "FAILED $ENC seed $SEED rc=$r"
  done
done
echo "rc=$RC end=$(date)"
