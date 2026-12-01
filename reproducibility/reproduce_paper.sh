#!/usr/bin/env bash
# Regenerate every table and figure of the paper from the stored results and compare with the paper.
#
#   bash reproducibility/reproduce_paper.sh              # from results/ as stored (seconds)
#   bash reproducibility/reproduce_paper.sh --from-raw   # also re-derive the schema-adapted aggregates first
#   bash reproducibility/reproduce_paper.sh --only bands,overview   # a subset of the figures
#
# Output: reproducibility/build/{data,tables,figures,png}. Needs numpy, pandas and matplotlib.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${QML_PAPER_BUILD:-$HERE/build}"
PY="${PYTHON:-python}"
RAW=""; ONLY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --from-raw) RAW="--from-raw" ;;
    --only) ONLY="$2"; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
rm -rf "$OUT"; mkdir -p "$OUT"
"$PY" "$HERE/collect_paper_data.py" --out "$OUT/data" $RAW
QML_PAPER_DATA="$OUT/data" QML_PAPER_TABLES="$OUT/tables" "$PY" "$HERE/generators/build_tables.py" > "$OUT/build_tables.log"
tail -n 4 "$OUT/build_tables.log"
QML_PAPER_DATA="$OUT/data" QML_PAPER_FIGURES="$OUT/figures" "$PY" "$HERE/generators/make_figures.py" \
  --png "$OUT/png" ${ONLY:+--only "$ONLY"} > "$OUT/make_figures.log"
tail -n 1 "$OUT/make_figures.log"
if [ -z "$ONLY" ]; then "$PY" "$HERE/compare_with_paper.py" --build "$OUT"; fi
