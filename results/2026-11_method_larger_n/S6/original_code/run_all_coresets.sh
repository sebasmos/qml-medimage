#!/usr/bin/env bash

LOG_FILE="run_errors.log"
: > "$LOG_FILE"  # clear log at start

run_cmd() {
    echo "Running: $*" 
    "$@" >> run_output.log 2>&1
    status=$?
    if [ $status -ne 0 ]; then
        echo "[FAIL] Command: $*" | tee -a "$LOG_FILE"
        echo "Exit code: $status" | tee -a "$LOG_FILE"
    fi
}

run_cmd ./run_all_targets.sh ../DeepCore/20seeds/glister/ ../../data/embeddings_h5/ ../../data/sibjid_gender_insurance_has_pathology.csv glister_results 42 0
run_cmd ./run_all_targets.sh ../DeepCore/20seeds/gradmatch/ ../../data/embeddings_h5/ ../../data/sibjid_gender_insurance_has_pathology.csv gradmatch_results 42 0
run_cmd ./run_all_targets.sh ../DeepCore/20seeds/submodular/ ../../data/embeddings_h5/ ../../data/sibjid_gender_insurance_has_pathology.csv submodular_results 42 0
run_cmd ./run_all_targets.sh ../DeepCore/20seeds/uncertainty/ ../../data/embeddings_h5/ ../../data/sibjid_gender_insurance_has_pathology.csv uncertainty_results 42 0
run_cmd ./run_all_targets.sh ../DeepCore/20seeds/forgetting/ ../../data/embeddings_h5/ ../../data/sibjid_gender_insurance_has_pathology.csv forgetting_results 42 0
run_cmd ./run_all_targets.sh ../DeepCore/20seeds/contextualdiversity/ ../../data/embeddings_h5/ ../../data/sibjid_gender_insurance_has_pathology.csv contextualdiversity_results 42 0
run_cmd ./run_all_targets.sh ../DeepCore/20seeds/random/ ../../data/embeddings_h5/ ../../data/sibjid_gender_insurance_has_pathology.csv random_results 42 0
run_cmd ./run_all_targets.sh ../DeepCore/20seeds/all/ ../../data/embeddings_h5/ ../../data/sibjid_gender_insurance_has_pathology.csv all_results 42 0