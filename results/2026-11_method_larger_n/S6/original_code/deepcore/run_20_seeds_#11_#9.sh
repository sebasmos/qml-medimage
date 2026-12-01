#!/bin/bash

LABEL="has_pathology"

echo "=============================="
echo " Running experiments for label: $LABEL"
echo "=============================="

for SEED in {0..19}; do
    echo "---------- SEED = $SEED ----------"

    ###########################################
    # 2) Uncertainty-based: Entropy
    ###########################################
    CUDA_VISIBLE_DEVICES=0 python -u main.py \
        --fraction 0.08 --dataset ELIXIR --data_path ../../data/embeddings_h5/ \
        --num_exp 2 --workers 4 --optimizer SGD -se 10 \
        --selection Uncertainty --uncertainty Entropy --lr 0.01 \
        -sp ./result --batch 128 \
        --label "$LABEL" \
        --seed $SEED

    ###########################################
    # 5) Gradient Matching-based: GradMatch
    ###########################################
    CUDA_VISIBLE_DEVICES=0 python -u main.py \
        --fraction 0.08 --dataset ELIXIR --data_path ../../data/embeddings_h5/ \
        --num_exp 2 --workers 4 --optimizer SGD -se 10 \
        --selection GradMatch --lr 0.01 \
        -sp ./result --batch 128 \
        --label "$LABEL" \
        --seed $SEED

done
