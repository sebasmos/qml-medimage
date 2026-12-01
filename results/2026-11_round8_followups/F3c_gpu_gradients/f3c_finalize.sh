#!/bin/bash
# aggregate, write README and checksums, commit only this folder inside the shared repository lock, merge origin, push (retry). The index is not touched here.
cd "$(dirname "$0")"; PY=/home/sebasmos/orcd/pool/envs/qml-embed/bin/python
$PY -u f3c_aggregate.py > /dev/null && $PY -u f3c_finalize.py > /dev/null || exit 1
cd ../../..; F=results/2026-11_round8_followups/F3c_gpu_gradients
P="$F/README_F3c.md $F/checksums.md5 $F/results_f3c.json $F/results_f3c.csv"
(
  flock -w 3000 9 || { echo "repository lock not obtained"; exit 1; }
  git add -f $P $F/logs/*.out
  git commit -q -m "F3c: GradMatch at N = 16,000 with GPU gradients and CPU solvers, outcome and checksums" -- $P $F/logs 2>&1 | tail -1
  for t in 1 2 3 4 5 6; do
    git fetch -q origin; git push -q origin HEAD:main 2>&1 | tail -1
    [ "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" ] && { echo pushed; break; }
    git pull -q --no-rebase --no-edit origin main 2>&1 | tail -1; sleep $((10 + RANDOM % 20))
  done
) 9>>/orcd/pool/005/sebasmos/code/.qml_git.lock
git log --oneline | head -2 | cut -c1-120
