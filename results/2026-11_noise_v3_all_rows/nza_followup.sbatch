#!/bin/bash
#SBATCH --job-name=QSEC_nza_followup
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1702,node1705
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/orcd/pool/005/sebasmos/qsec_runs/noise_v3_all_rows/logs/%x_%j.log
# Follow-up tables added after the results were seen (20 Nov 2026): the verdicts of N1 and N2 with one replicate per
# seed against the mean of 20 replicates, F1 and AUC.  Reads the tracked all_replicates.csv and contrasts.csv only;
# no simulation.  No git in this job.
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
export PYTHONDONTWRITEBYTECODE=1
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
"$PY" -u results/2026-11_noise_v3_all_rows/nza_followup_single_replicate.py; RC=$?
echo "exit=$RC end=$(date)"
exit $RC
