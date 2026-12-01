#!/usr/bin/env bash

# run_all_targets.sh
#
# Runs experiments for target_col in: gender, insurance, has_pathology
# using classifiers: svm, rf, mlp, xgb
#
# Assumes your python script is at: scripts/subset_classical_single.py
# and supports:
#   --data_folder
#   --embedding_h5_folder
#   --labels_csv
#   --target_col
#   --output_dir
#   --classifiers (comma-separated)
# plus optional:
#   --svm_kernels
#   --pca_components
#   --seed
#
# Usage:
# run_all_targets.sh ../DeepCore/20seeds/contextualdiversity/ ../../data/embeddings_h5/ ../../data/sibjid_gender_insurance_has_pathology.csv contextualdiversity_results 42 0
# run_all_targets.sh ../DeepCore/20seeds/forgetting/ ../../data/embeddings_h5/ ../../data/sibjid_gender_insurance_has_pathology.csv forgetting_results 42 0
# run_all_targets.sh ../DeepCore/20seeds/glister/ ../../data/embeddings_h5/ ../../data/sibjid_gender_insurance_has_pathology.csv glister_results 42 0
# run_all_targets.sh ../DeepCore/20seeds/gradmatch/ ../../data/embeddings_h5/ ../../data/sibjid_gender_insurance_has_pathology.csv gradmatch_results 42 0
# run_all_targets.sh ../DeepCore/20seeds/submodular/ ../../data/embeddings_h5/ ../../data/sibjid_gender_insurance_has_pathology.csv submodular_results 42 0
# run_all_targets.sh ../DeepCore/20seeds/uncertainty/ ../../data/embeddings_h5/ ../../data/sibjid_gender_insurance_has_pathology.csv uncertainty_results 42 0
# run_all_targets.sh ../DeepCore/20seeds/random/ ../../data/embeddings_h5/ ../../data/sibjid_gender_insurance_has_pathology.csv random_results 42 0

DATA_FOLDER="${1:?data_folder required}"
EMB_H5_FOLDER="${2:?embedding_h5_folder required}"
LABELS_CSV="${3:?labels_csv required}"
OUT_ROOT="${4:?output_dir required}"

SEED="${5:-42}"
PCA_COMPONENTS="${6:-16}"

SCRIPT_PATH="scripts/subset_classical_single.py"

CLASSIFIERS="svm,rf,mlp,xgb,knn"
SVM_KERNELS="linear,rbf"   # keep common kernels; edit as desired

TARGETS=("gender" "insurance" "has_pathology")

mkdir -p "${OUT_ROOT}"

for TARGET in "${TARGETS[@]}"; do
  OUT_DIR="${OUT_ROOT}/target_${TARGET}"
  mkdir -p "${OUT_DIR}"

  echo "============================================================"
  echo "Running target_col=${TARGET}"
  echo "Output: ${OUT_DIR}"
  echo "Seed=${SEED}  PCA=${PCA_COMPONENTS}"
  echo "Classifiers=${CLASSIFIERS}"
  echo "============================================================"

  python3 "${SCRIPT_PATH}" \
    --data_folder "${DATA_FOLDER}" \
    --embedding_h5_folder "${EMB_H5_FOLDER}" \
    --labels_csv "${LABELS_CSV}" \
    --target_col "${TARGET}" \
    --output_dir "${OUT_DIR}" \
    --classifiers "${CLASSIFIERS}" \
    --svm_kernels "${SVM_KERNELS}" \
    --seed "${SEED}" \
    --pca_components "${PCA_COMPONENTS}"
done

echo "All runs completed. Root outputs: ${OUT_ROOT}"