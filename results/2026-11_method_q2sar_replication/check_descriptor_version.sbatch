#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=01:00:00
#SBATCH --job-name=q2sar_desc_check
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_q2sar_replication/logs/descriptor_check_%j.log
# Does the RDKit version of the 3D shape descriptors matter? Needs the scratch folder of replay_curate.sbatch (fresh curation).
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_q2sar_replication
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "start $(date) host $(hostname)"
python -u check_descriptor_version.py replay_curation_scratch replay_curation_scratch/parts
echo "end $(date)"
