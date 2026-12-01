#!/bin/bash
# launch_vqc_grid.sh - Submit VQC GENDER experiments over a pca_features x reps grid
#
# Usage:
#   bash slurm/vqc-model-gender/launch_vqc_grid.sh \
#     --data-dir /path/to/embeddings \
#     --label medsiglip-448 \
#     --files "data_type5_n1999_seed0_medsiglip_448.parquet,data_type9_n2371_seed0_medsiglip_448.parquet" \
#     [--pca-features "8,16,32,64"] \
#     [--reps "1,2,3"] \
#     [--maxiter 250] \
#     [--mem 250G] \
#     [--skip "pca8/reps1,pca16/reps2"] \
#     [--dry-run]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
WORKER_SCRIPT="${SCRIPT_DIR}/vqc_worker.sh"

### Defaults
DATA_DIR=""
LABEL=""
FILES=""
PCA_CSV="8,16,32,64"
REPS_CSV="1,2,3"
MAXITER="300"
NUM_EPOCHS="1"
NUM_BATCH="1"
MEM="64G"
SKIP_LIST=""
DRY_RUN=false
PARTITION=""

### Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --data-dir)       DATA_DIR="$2"; shift 2 ;;
        --label)          LABEL="$2"; shift 2 ;;
        --files)          FILES="$2"; shift 2 ;;
        --pca-features)   PCA_CSV="$2"; shift 2 ;;
        --reps)           REPS_CSV="$2"; shift 2 ;;
        --maxiter)        MAXITER="$2"; shift 2 ;;
        --num-epochs)     NUM_EPOCHS="$2"; shift 2 ;;
        --num-batch)      NUM_BATCH="$2"; shift 2 ;;
        --mem)            MEM="$2"; shift 2 ;;
        --skip)           SKIP_LIST="$2"; shift 2 ;;
        --partition)      PARTITION="$2"; shift 2 ;;
        --dry-run)        DRY_RUN=true; shift ;;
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
IFS=',' read -ra PCA_LIST <<< "$PCA_CSV"
IFS=',' read -ra REPS_LIST <<< "$REPS_CSV"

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
echo "VQC Grid Launcher (GENDER)"
echo "============================================"
echo "Label:        $LABEL"
echo "Data dir:     $DATA_DIR"
echo "Files:        ${FILE_LIST[*]} (${NUM_FILES} data types)"
echo "PCA features: ${PCA_LIST[*]}"
echo "Reps:         ${REPS_LIST[*]}"
echo "Maxiter:      $MAXITER"
echo "Epochs:       $NUM_EPOCHS"
echo "Batches:      $NUM_BATCH"
echo "Memory:       $MEM"
echo "Manifest:     $MANIFEST"
if [[ -n "$SKIP_LIST" ]]; then
    echo "Skip:         $SKIP_LIST"
fi
if [[ "$DRY_RUN" == true ]]; then
    echo "Mode:         DRY RUN (no jobs submitted)"
fi
echo "============================================"
echo ""

### Submit grid
TOTAL=0
SKIPPED=0
SUBMITTED=0

for PCA in "${PCA_LIST[@]}"; do
    for REPS in "${REPS_LIST[@]}"; do
        TOTAL=$((TOTAL + 1))
        COMBO="pca${PCA}/reps${REPS}"

        # Check skip list
        if [[ -n "$SKIP_LIST" && "$SKIP_LIST" == *"$COMBO"* ]]; then
            echo "[SKIP] ${COMBO} (in skip list)"
            SKIPPED=$((SKIPPED + 1))
            continue
        fi

        JOB_NAME="vqcg_${LABEL}_p${PCA}_r${REPS}"
        # Truncate job name to 24 chars
        JOB_NAME="${JOB_NAME:0:24}"

        if [[ "$DRY_RUN" == true ]]; then
            echo "[DRY ] ${COMBO} -> ${JOB_NAME} (array=1-${NUM_FILES})"
        else
            SBATCH_EXTRA=()
            if [[ -n "$PARTITION" ]]; then
                SBATCH_EXTRA+=(--partition="${PARTITION}")
            fi
            JOB_ID=$(sbatch \
                --job-name="${JOB_NAME}" \
                --mem="${MEM}" \
                --array="1-${NUM_FILES}" \
                "${SBATCH_EXTRA[@]}" \
                --export=ALL,DATA_DIR="${DATA_DIR}",PCA_FEATURES="${PCA}",REPS="${REPS}",MAXITER="${MAXITER}",NUM_EPOCHS="${NUM_EPOCHS}",NUM_BATCH="${NUM_BATCH}",LABEL="${LABEL}",MANIFEST="${MANIFEST}" \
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
echo "Output dir:     results-gender/${LABEL}/pca{N}/reps{R}/{data_type}/"
echo "Logs dir:       slurm/vqc-model-gender/logs/${LABEL}/"
echo "============================================"
