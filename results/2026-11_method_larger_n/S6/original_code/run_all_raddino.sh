#!/usr/bin/env bash
set -euo pipefail

SCRIPT="classify_raddino.py"
BASE_H5_DIR="medsiglip_h5/raddino"
BASE_OUT_DIR="RADDINO/results_raddino"

CLASSIFIERS="svm,rf,mlp,xgb,knn"
SVM_KERNELS="linear,rbf"
SEED_SPLIT=42

SELECTIONS=("uncertainty" "gradmatch")
#TARGET_COLS=("gender" "new_insurance_type")
TARGET_COLS=("has_pathology")

for selection in "${SELECTIONS[@]}"; do
  for target_col in "${TARGET_COLS[@]}"; do
    for seed in $(seq 0 19); do
      dataset_h5="${BASE_H5_DIR}/${selection}/seed_${seed}.h5"
      output_dir="${BASE_OUT_DIR}/${selection}/raddino_seed${seed}/${target_col}"

      if [[ ! -f "${dataset_h5}" ]]; then
        echo "Skipping missing file: ${dataset_h5}"
        continue
      fi

      echo "Running: selection=${selection}, target=${target_col}, seed=${seed}"

      python "${SCRIPT}" \
        --dataset_h5 "${dataset_h5}" \
        --target_col "${target_col}" \
        --output_dir "${output_dir}" \
        --classifiers "${CLASSIFIERS}" \
        --svm_kernels "${SVM_KERNELS}" \
        --seed "${SEED_SPLIT}" \
        --labels_csv <data_dir>/sibjid_gender_insurance_has_pathology.csv
    done
  done
done