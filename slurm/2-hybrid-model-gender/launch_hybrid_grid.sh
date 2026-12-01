#!/bin/bash
# launch_hybrid_grid.sh - Submit QSVM hybrid GENDER experiments over a metric x qubit grid
#
# Usage:
#   bash slurm/hybrid-model-gender/launch_hybrid_grid.sh \
#     --data-dir /path/to/embeddings \
#     --label medsiglip-448 \
#     --files "data_type5_n1999_seed0_medsiglip_448.parquet,data_type9_n2371_seed0_medsiglip_448.parquet" \
#     [--qubits "2,4,8,16"] \
#     [--metrics "cosine,trace,frobenius"] \
#     [--mem 250G] \
#     [--skip "cosine/q2,cosine/q4"] \
#     [--dry-run]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
WORKER_SCRIPT="${SCRIPT_DIR}/qsvm_hybrid_worker.sh"

### Defaults
DATA_DIR=""
LABEL=""
FILES=""
QUBITS_CSV="2,4,8,16"
METRICS_CSV="cosine,trace,frobenius"
MEM="250G"
SKIP_LIST=""
DRY_RUN=false
PARTITION=""
GRES=""

### Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --data-dir)  DATA_DIR="$2"; shift 2 ;;
        --label)     LABEL="$2"; shift 2 ;;
        --files)     FILES="$2"; shift 2 ;;
        --qubits)    QUBITS_CSV="$2"; shift 2 ;;
        --metrics)   METRICS_CSV="$2"; shift 2 ;;
        --mem)       MEM="$2"; shift 2 ;;
        --skip)      SKIP_LIST="$2"; shift 2 ;;
        --partition)  PARTITION="$2"; shift 2 ;;
        --gres)      GRES="$2"; shift 2 ;;
        --dry-run)   DRY_RUN=true; shift ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: bash $0 --data-dir PATH --label NAME --files \"f1.parquet,f2.parquet,...\" [options]"
            exit 1 ;;
    esac
done

### Validate required args
if [[ -z "$DATA_DIR" || -z "$LABEL" || -z "$FILES" ]]; then
    echo "ERROR: --data-dir, --label, and --files are required"
    echo "Usage: bash $0 --data-dir PATH --label NAME --files \"f1.parquet,f2.parquet,...\""
    exit 1
fi

if [[ ! -d "$DATA_DIR" ]]; then
    echo "ERROR: Data directory does not exist: $DATA_DIR"
    exit 1
fi

### Parse comma-separated lists into arrays
IFS=',' read -ra FILE_LIST <<< "$FILES"
IFS=',' read -ra QUBITS_LIST <<< "$QUBITS_CSV"
IFS=',' read -ra METRICS_LIST <<< "$METRICS_CSV"

NUM_FILES=${#FILE_LIST[@]}

### Validate all data files exist
for f in "${FILE_LIST[@]}"; do
    if [[ ! -f "${DATA_DIR}/${f}" ]]; then
        echo "ERROR: File not found: ${DATA_DIR}/${f}"
        exit 1
    fi
done

### Write manifest (one filename per line, 1-indexed for SLURM)
MANIFEST_DIR="${SCRIPT_DIR}/manifests"
mkdir -p "$MANIFEST_DIR"
MANIFEST="${MANIFEST_DIR}/${LABEL}.txt"
printf '%s\n' "${FILE_LIST[@]}" > "$MANIFEST"

### Header
echo "============================================"
echo "QSVM Hybrid Grid Launcher (GENDER)"
echo "============================================"
echo "Label:      $LABEL"
echo "Data dir:   $DATA_DIR"
echo "Files:      ${FILE_LIST[*]} (${NUM_FILES} data types)"
echo "Qubits:     ${QUBITS_LIST[*]}"
echo "Metrics:    ${METRICS_LIST[*]}"
echo "Memory:     $MEM"
echo "Manifest:   $MANIFEST"
if [[ -n "$SKIP_LIST" ]]; then
    echo "Skip:       $SKIP_LIST"
fi
if [[ -n "$PARTITION" ]]; then
    echo "Partition:  $PARTITION"
fi
if [[ -n "$GRES" ]]; then
    echo "GPU:        $GRES"
fi
if [[ "$DRY_RUN" == true ]]; then
    echo "Mode:       DRY RUN (no jobs submitted)"
fi
echo "============================================"
echo ""

### Submit grid
TOTAL=0
SKIPPED=0
SUBMITTED=0

for METRIC in "${METRICS_LIST[@]}"; do
    for QUBITS in "${QUBITS_LIST[@]}"; do
        TOTAL=$((TOTAL + 1))
        COMBO="${METRIC}/q${QUBITS}"

        # Check skip list
        if [[ -n "$SKIP_LIST" && "$SKIP_LIST" == *"$COMBO"* ]]; then
            echo "[SKIP] ${COMBO} (in skip list)"
            SKIPPED=$((SKIPPED + 1))
            continue
        fi

        JOB_NAME="qhg_${LABEL}_${METRIC}_q${QUBITS}"
        # Truncate job name to 24 chars (SLURM limit varies by cluster)
        JOB_NAME="${JOB_NAME:0:24}"

        if [[ "$DRY_RUN" == true ]]; then
            echo "[DRY ] ${COMBO} -> ${JOB_NAME} (array=1-${NUM_FILES})"
        else
            SBATCH_EXTRA=()
            if [[ -n "$PARTITION" ]]; then
                SBATCH_EXTRA+=(--partition="${PARTITION}")
            fi
            if [[ -n "$GRES" ]]; then
                SBATCH_EXTRA+=(--gres="${GRES}")
            fi
            JOB_ID=$(sbatch \
                --job-name="${JOB_NAME}" \
                --mem="${MEM}" \
                --array="1-${NUM_FILES}" \
                "${SBATCH_EXTRA[@]}" \
                --export=ALL,DATA_DIR="${DATA_DIR}",QUBITS="${QUBITS}",NORMALIZE_METHOD="${METRIC}",LABEL="${LABEL}",MANIFEST="${MANIFEST}" \
                "${WORKER_SCRIPT}" | awk '{print $NF}')
            echo "[SUB ] ${COMBO} -> JobID ${JOB_ID} (${JOB_NAME}, array=1-${NUM_FILES})"
            SUBMITTED=$((SUBMITTED + 1))
        fi
    done
done

echo ""
echo "============================================"
echo "Summary for ${LABEL} (GENDER)"
echo "============================================"
echo "Total combos:   ${TOTAL}"
echo "Skipped:        ${SKIPPED}"
if [[ "$DRY_RUN" == true ]]; then
    echo "Would submit:   $((TOTAL - SKIPPED))"
    echo "Would run:      $(( (TOTAL - SKIPPED) * NUM_FILES )) model trainings"
else
    echo "Submitted:      ${SUBMITTED}"
    echo "Total runs:     $((SUBMITTED * NUM_FILES)) model trainings"
fi
echo "Output dir:     hybrid-results-gender/${LABEL}/{metric}/q{N}/{data_type}/"
echo "Logs dir:       slurm/hybrid-model-gender/logs/${LABEL}/"
echo "============================================"
