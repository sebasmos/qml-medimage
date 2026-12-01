#!/bin/bash
#SBATCH --job-name=QRP_draws
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/qrp_candidates/logs/%x_%j.out
# Step 0, before the preregistration is fixed: patients of the pool outside all stored subsets, the patient-disjoint draws that fit
# (rule of results/2026-11_favourable_regime_fresh_patients/fp_draws.py), checks, and counts per draw and label. No fit.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_candidate_leads_new_data || exit 1
export PYTHONPYCACHEPREFIX=/tmp/qrp_pyc_${SLURM_JOB_ID} OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u qrp_draws.py --out_counts qrp_pool_counts.json
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
