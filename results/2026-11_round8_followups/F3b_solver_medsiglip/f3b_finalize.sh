#!/bin/bash
# write README and checksums from the result files, commit only this folder inside the shared repository lock, merge origin, push (retry). The index is not touched here.
cd "$(dirname "$0")"; /home/sebasmos/orcd/pool/envs/qml-embed/bin/python -u f3b_finalize.py || exit 1
cd ../../..; F=results/2026-11_round8_followups/F3b_solver_medsiglip
(
  flock -w 3000 9 || { echo "repository lock not obtained"; exit 1; }
  git add -f $F/README_F3b.md $F/checksums.md5 $F/solver_check_medsiglip*.json $F/solver_check_medsiglip*.csv $F/logs/*.out
  git commit -q -m "F3b: solver check on MedSigLIP selection embeddings, outcome and checksums" -- $F/README_F3b.md $F/checksums.md5 $F/solver_check_medsiglip*.json $F/solver_check_medsiglip*.csv $F/logs 2>&1 | tail -1
  for t in 1 2 3 4 5 6; do
    git fetch -q origin; git push -q origin HEAD:main 2>&1 | tail -1
    [ "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" ] && { echo pushed; break; }
    git pull -q --no-rebase --no-edit origin main 2>&1 | tail -1; sleep $((10 + RANDOM % 20))
  done
) 9>>/orcd/pool/005/sebasmos/code/.qml_git.lock
git log --oneline | head -1 | cut -c1-120
