#!/bin/bash
# Analysis of the clean-export refit (RUNBOOK.md of this folder): checksums of the export, step 0, analyze.py in its
# four modes, repro_detail.py, bands_auc.py, environment check. Everything runs from the export; tables go to
# /orcd/pool/005/sebasmos/qe9_clean_refit/tables.
#   sbatch --export=ALL,EXPORT=<export> e9_analysis.sbatch
#SBATCH --job-name=QE9_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/qe9_clean_refit/logs/%x_%j.log
: "${EXPORT:?EXPORT (root of the git archive export) is required}"
cd "$EXPORT" || exit 2
F=results/2026-11_bands_holm/clean_export_2026-11-14
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export QE9_EXPORT="$EXPORT" QE9_WORK=/orcd/pool/005/sebasmos/qe9_clean_refit
export PYTHONPATH="$EXPORT/$F/pyhook:$EXPORT" PYTHONPYCACHEPREFIX=/tmp/qe9_pyc_${SLURM_JOB_ID}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
TAB=$QE9_WORK/tables
echo "host=$(hostname) start=$(date) export=$EXPORT commit=$(cat $QE9_WORK/export_commit.txt)"
RC=0
echo "== checksums of the export (the committed files, before anything is recomputed)"
for d in 2026-11_bands_holm 2026-11_bands_holdout 2026-11_bands_auc 2026-11_rerun_v2 2026-11_method_best_classical; do
  (cd results/$d && md5sum -c checksums.md5 2>/dev/null | awk -v d=$d '{n++; if ($NF != "OK") bad++} END {printf "%s: %d files checked, %d not OK\n", d, n, bad+0}')
done
echo "== step 0: seed-file counts, written into the export and compared with the committed checksums"
$PY results/2026-11_bands_holm/seed_structure.py > /dev/null || RC=1
(cd results/2026-11_bands_holm && grep -E " \./seed_structure(_cross)?\.csv$" checksums.md5 | md5sum -c -) || RC=1
echo "== step 2: analyze.py, four modes"
$PY -u $F/e9_driver.py analyze disc holdout pooled20 compare || RC=1
echo "== step 3: repro_detail.py of the export, unmodified, through links (clean refit against the reported tables)"
ln -sfn "$EXPORT/results/2026-11_bands_holm/repro_detail.py" $TAB/2026-11_bands_holm/repro_detail.py
ln -sfn "$EXPORT/results/2026-11_rerun_v2" $TAB/2026-11_rerun_v2
ln -sfn "$EXPORT/results/2026-11_method_best_classical" $TAB/2026-11_method_best_classical
$PY $TAB/2026-11_bands_holm/repro_detail.py || RC=1
rm -f $TAB/2026-11_bands_holm/repro_detail.py $TAB/2026-11_rerun_v2 $TAB/2026-11_method_best_classical
echo "== secondary: bands_auc.py on the clean refit"
$PY -u $F/e9_driver.py auc || { echo "auc step FAILED"; RC=1; }
echo "== environment against results/ENVIRONMENT_qml-medimage.txt"
$PY $F/e9_driver.py env || RC=1
rm -rf /tmp/qe9_pyc_${SLURM_JOB_ID}
echo "exit=$RC end=$(date)"
exit $RC
