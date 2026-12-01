#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --job-name=q2sar_replay_agg
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_q2sar_replication/logs/replay_aggregate_%j.log
# Replay of the two aggregators on the stored parts (no splits are recomputed), then the checksum check.
# Every line of the check must say OK: the aggregators are deterministic and the stored summaries are what they produce.
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_q2sar_replication
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "start $(date) host $(hostname)"
python -u run_q2sar.py aggregate
python -u run_followup_design.py aggregate
echo "--- md5sum -c checksums.md5"
md5sum -c checksums.md5
echo "not OK: $(md5sum -c checksums.md5 2>&1 | grep -vc ': OK$')"
echo "end $(date)"
