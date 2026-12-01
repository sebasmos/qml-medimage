#!/bin/bash
#SBATCH --job-name=QSEC_nza_smoke
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --array=20,50
#SBATCH --output=/orcd/pool/005/sebasmos/qsec_runs/noise_v3_all_rows/logs/%x_%A_%a.log
# Smoke before production (RUNBOOK.md, "Seen before production").
# 1) reproduction: a stored 400-row cell at 8 qubits is run again through nza_run.py (--rows 400, base level
#    only, CPU count and thread settings of the stored q 8 jobs: 16 CPUs, 8 BLAS threads) into its own folder
#    and compared with the stored part files;
# 2) the aggregate check that the stored 400 rows sit unchanged inside the all-row preparation;
# 3) same-node check of the code path (AB=1): the stored nz_run.py, untouched (all three levels, its own
#    QNZ_WORK override), writes the same cell into <folder>/ab_stored in this job on this node, and the part
#    files of step 1 are compared with it.
# With MODE=timing (and --array=0 --cpus-per-task=8): seconds per 1,000 pairs for 8, 4, 2 and 1 threads.
# The first smoke jobs (29764983, 29764984) ran steps 1 and 2 and the timing.
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/orcd/pool/envs/qml-medimage-aer/bin/python
P=results/2026-11_noise_v3_all_rows
BASE=/orcd/pool/005/sebasmos/qsec_runs/noise_v3_all_rows
export QSEC_NZA_WORK=$BASE/${REPRO_DIR:-smoke_repro400}
cd "$CLONE" || exit 2
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
T=$SLURM_ARRAY_TASK_ID
echo "array_task=$T job=$SLURM_JOB_ID host=$(hostname) cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) cpus=$SLURM_CPUS_PER_TASK start=$(date) commit=$(git rev-parse --short HEAD)"
if [ "${MODE:-repro}" = timing ]; then
  "$PY" -u $P/nza_run.py --timing; RC=$?
  echo "exit=$RC end=$(date)"; exit $RC
fi
ENC=(rad-dino medsiglip-448)
TAG=${ENC[$((T / 30))]}_q8_s$((T % 10))
STORED=/orcd/pool/005/sebasmos/qnz_noise_v3_work/parts
echo "stored part files against the tracked parts_checksums.md5:"
(cd $STORED && grep -E " (M|K)_${TAG}.csv\$" $CLONE/results/2026-11_noise_v3/parts_checksums.md5 | md5sum -c -) || { echo "stored part files do not match their checksums"; exit 5; }
FAIL=0
"$PY" -u $P/nza_run.py --task "$T" --rows 400 --levels base --stage all --threads "$SLURM_CPUS_PER_TASK" || FAIL=1
echo "--- against the stored part files"
"$PY" -u $P/nza_smoke_check.py --new "$QSEC_NZA_WORK/parts" --tags "$TAG" --out "$QSEC_NZA_WORK/check_${TAG}.csv" || FAIL=1
"$PY" -u $P/nza_run.py --task "$T" --subset-check || FAIL=1
if [ "${AB:-1}" = 1 ]; then
  echo "--- same node: stored nz_run.py untouched against nza_run.py"
  QNZ_WORK=$QSEC_NZA_WORK/ab_stored "$PY" -u results/2026-11_noise_v3/nz_run.py --task "$T" --threads "$SLURM_CPUS_PER_TASK" || FAIL=1
  "$PY" -u $P/nza_smoke_check.py --strict --stored "$QSEC_NZA_WORK/ab_stored/parts" --new "$QSEC_NZA_WORK/parts" --tags "$TAG" --out "$QSEC_NZA_WORK/ab_check_${TAG}.csv" && echo "SAME-NODE CODE PATH CHECK: PASS" || { echo "SAME-NODE CODE PATH CHECK: FAIL"; FAIL=1; }
fi
echo "exit=$FAIL end=$(date)"
exit $FAIL
