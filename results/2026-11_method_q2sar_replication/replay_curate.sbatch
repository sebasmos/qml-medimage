#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --job-name=q2sar_replay_cur
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_q2sar_replication/logs/replay_curate_%j.log
# Replay of the curation on the stored raw ChEMBL activities (no new download): curate.py writes into a scratch folder,
# compare_curation.py compares the result with the stored tables in data/. RDKit is installed apart from the shared
# environment (pip install --target ~/orcd/pool/envs/rdkit_pkg --no-deps rdkit).
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_q2sar_replication
module load miniforge/24.3.0-0
conda activate qml-medimage
export PYTHONPATH=$HOME/orcd/pool/envs/rdkit_pkg:$PYTHONPATH
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
OUT=replay_curation_scratch
rm -rf $OUT; mkdir -p $OUT
echo "start $(date) host $(hostname)"
python -c "import rdkit; print('rdkit', rdkit.__version__)"
python -u curate.py data/raw $OUT
python -u compare_curation.py data $OUT
echo "end $(date)"
