#!/bin/bash
# lca_check_stored.sh: every result folder that has a checksums.md5 must still match it (this census reads tables of
# most of them). The folder of the census itself is left out (amendment 11: no run is open).
# Run from the clone root before the start and before every commit. Reads only, writes nothing.
cd "$(dirname "$0")/.." || exit 2
total=0; folders=0
for d in */; do
  d=${d%/}
  [ -f "$d/checksums.md5" ] || continue
  case "$d" in 2026-11_lead_census_all_runs) continue;; esac
  out=$(cd "$d" && md5sum -c checksums.md5 2>&1)
  bad=$(echo "$out" | grep -v ': OK$' | grep -c .)
  folders=$((folders + 1))
  if [ "$bad" -gt 0 ]; then echo "$d: not OK $bad"; echo "$out" | grep -v ': OK$' | head -5; fi
  total=$((total + bad))
done
echo "folders checked: $folders"
echo "TOTAL not OK: $total"
[ "$total" -eq 0 ]
