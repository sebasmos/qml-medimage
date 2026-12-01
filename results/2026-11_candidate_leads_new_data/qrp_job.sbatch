#!/bin/bash
#SBATCH --job-name=QRP_unit
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/qrp_candidates/logs/%x_%A_%a.out
# One job of the unit lists (qrp_jobs.py): array index i runs line i + 1 of $JOBS on the units of $UNITS; one output file
# per job under work/qrp_candidates/parts, rewritten after every unit, so a requeued job resumes. CPU count and thread
# settings are those of the source workers (b02_worker.sbatch, fsl_job.sbatch): 4 CPUs, 4 threads.
#   WHAT=check sbatch --array=0,1,5,6,7 --partition=mit_quicktest --time=00:15:00 qrp_job.sbatch; WHAT=check sbatch --array=2-4,8-10 --time=00:45:00 qrp_job.sbatch
#   WHAT=prod  sbatch --array=0-199%45 qrp_job.sbatch
W=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/qrp_candidates
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_candidate_leads_new_data || exit 2
WHAT=${WHAT:?set WHAT to check or prod}
JOB=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $W/jobs_${WHAT}.txt)
[ -n "$JOB" ] || { echo "no job at index $SLURM_ARRAY_TASK_ID"; exit 2; }
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "array_task=$SLURM_ARRAY_TASK_ID job=$SLURM_JOB_ID name=$JOB host=$(hostname) cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) start=$(date) commit=$(git rev-parse --short HEAD)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u qrp_run.py --job "$JOB" --units $W/units_${WHAT}.tsv --out $W/parts${OUTSUFFIX:-}
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
