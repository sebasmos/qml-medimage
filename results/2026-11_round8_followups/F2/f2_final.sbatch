#!/bin/bash
#SBATCH --job-name=F2_final
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F2/logs/%x_%j.out
# Finalisation: aggregate F2a, complex128 disagreement tables, F2b report, README_F2.md, REPRODUCE.md, checksums.md5, commit and push (this folder only).
# Safe to rerun: every step is idempotent.  If fewer than 60 parts exist it writes the partial F2a table, says so in README_F2.md and skips F2b.
set -u
export PATH=/home/sebasmos/orcd/pool/envs/qml-embed/bin:$PATH
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
R=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
F=$R/results/2026-11_round8_followups/F2
cd $F
n=$(ls parts/Q_*.json 2>/dev/null | wc -l); echo "parts=$n"
python -u f2_aggregate.py f2a > logs/f2a_final.txt 2>&1
if [ "$n" -ge 60 ]; then
  [ -s disagree_c128/disagree_cells.csv ] || python -u f2_aggregate.py disagree --prec c128
  python -u f2_aggregate.py report > logs/f2b_final.txt 2>&1
fi
python -u f2_readme.py "$n"
(cd $F && rm -f checksums.md5 && find . -type f \( -name '*.csv' -o -name '*.md' -o -name '*.py' -o -name '*.sbatch' -o -name '*.json' \) ! -name checksums.md5 | sort | xargs md5sum > checksums.md5)
cd $R
for i in 1 2 3 4 5; do
  git add -f results/2026-11_round8_followups/F2 2>/dev/null
  git reset -q -- results/2026-11_round8_followups/F2/logs results/2026-11_round8_followups/F2/__pycache__ 2>/dev/null
  if git commit -q -m "F2: complex128 refit of the S8 grid, readings F2a and F2b, README, checksums, reproduce" -- results/2026-11_round8_followups/F2; then break; fi
  sleep 20
done
git fetch -q && git merge --no-edit origin/main 2>&1 | tail -1 && GIT_TERMINAL_PROMPT=0 git push -q origin HEAD:main 2>&1 | tail -2
git log --oneline | head -1
