#!/bin/bash
# Finishing step, run on a login node once the 4-GPU job has ended:  flock /orcd/pool/005/sebasmos/code/.qml_git.lock bash finish_l40s.sh
# Stops without writing anything if no node has all 18 records.
set -u
REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
F=results/2026-11_multigpu_l40s_same_node
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd $REPO/$F || exit 2
ok=0
for d in out/*/; do
  [ -f "$d/results.jsonl" ] || continue
  n=$(wc -l < "$d/results.jsonl"); echo "$d records $n $(cat "$d/COMPLETE" 2>/dev/null)"
  if [ "$n" -ge 18 ] && [ -f "$d/COMPLETE" ]; then ok=1; fi
done
if [ $ok -ne 1 ]; then echo "no complete series (18 records and COMPLETE on one node): nothing written"; exit 1; fi
$PY aggregate_l40s.py --root out --label l40s > /dev/null || exit 1
$PY timing_breakdown.py --root out --label l40s --logs 'logs/QE8_l40sx4_*.log' > /dev/null || exit 1
$PY finish_l40s.py || exit 1
find . -type f ! -name checksums.md5 ! -name "*.npy" ! -path "./__pycache__/*" | sed 's#^\./##' | LC_ALL=C sort | xargs md5sum > checksums.md5
md5sum -c checksums.md5 | grep -v ": OK$"; echo "checksum lines $(wc -l < checksums.md5)"
cd $REPO
$PY results/tools/make_index.py || exit 1
( cd results/tools && M=$(md5sum make_index.py | cut -d" " -f1) && sed -i "s/^[0-9a-f]\{32\}  make_index.py$/$M  make_index.py/" checksums.md5 && md5sum -c --quiet checksums.md5 ) || exit 1
$PY results/tools/make_index.py --check || exit 1
if grep -rl $'\xe2\x80\x94' $F --include="*.md" --include="*.csv" --include="*.py" --include="*.sh" --include="*.sbatch"; then echo "em dash found"; exit 1; fi
git fetch -q origin
L="results/tools/make_index.py results/tools/checksums.md5 results/INDEX.md $(cd $REPO && find $F -type f ! -name "*.npy" ! -path "*/__pycache__/*")"
git add -f $L
git commit -q -m "Same-node multi-GPU scaling on L40S: 18 runs on one node, aggregates, stage breakdown, README with the reading against the fixed rule, checksums, index entry" -- $L || exit 1
git push -q origin main || { git pull --no-rebase --no-edit -q origin main && git push -q origin main; }
echo "push rc $?"; git status -sb | head -1; git log origin/main --oneline -1 | cut -c1-100
