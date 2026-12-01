#!/bin/bash
set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
DIR="$REPO/results/2026-11_proposition_check_o4"
mkdir -p "$REPO/work/o4_proposition_logs" "$REPO/work/o4_clean_export/logs" "$DIR/parts"

EXCL=$(tr '\n' ',' < "$REPO/work/qrp_candidates/exclude_nodes.txt" | tr ',' '\n' | sed '/^$/d' | sort -u | paste -sd,)
PROD_JID=$(sbatch --parsable --exclude="$EXCL" "$DIR/o4_prod.sbatch")
AGG_JID=$(sbatch --parsable --dependency="afterok:${PROD_JID}" --exclude="$EXCL" "$DIR/o4_agg.sbatch")
echo "Submitted O4_prod=${PROD_JID} O4_agg=${AGG_JID}"
printf "O4_prod=%s\nO4_agg=%s\n" "$PROD_JID" "$AGG_JID" > "$REPO/work/o4_proposition_logs/jobs_submitted.txt"
