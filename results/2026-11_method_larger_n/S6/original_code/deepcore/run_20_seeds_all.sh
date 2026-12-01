#!/bin/bash

LABEL="has_pathology"

echo "=============================="
echo " Running experiments for label: $LABEL"
echo "=============================="

for SEED in {0..19}; do
    echo "---------- SEED = $SEED ----------"

    ###########################################
    # 1) Geometry-based: ContextualDiversity
    ###########################################
    CUDA_VISIBLE_DEVICES=0 python -u main.py \
        --fraction 0.04 --dataset ELIXIR --data_path ../../data/embeddings_h5/ \
        --num_exp 2 --workers 4 --optimizer SGD -se 10 \
        --selection ContextualDiversity --lr 0.01 \
        -sp ./result --batch 128 \
        --label "$LABEL" \
        --seed $SEED

    ###########################################
    # 2) Uncertainty-based: Entropy
    ###########################################
    CUDA_VISIBLE_DEVICES=0 python -u main.py \
        --fraction 0.04 --dataset ELIXIR --data_path ../../data/embeddings_h5/ \
        --num_exp 2 --workers 4 --optimizer SGD -se 10 \
        --selection Uncertainty --uncertainty Entropy --lr 0.01 \
        -sp ./result --batch 128 \
        --label "$LABEL" \
        --seed $SEED

    ###########################################
    # 3) Error-based: Forgetting
    ###########################################
    CUDA_VISIBLE_DEVICES=0 python -u main.py \
        --fraction 0.04 --dataset ELIXIR --data_path ../../data/embeddings_h5/ \
        --num_exp 2 --workers 4 --optimizer SGD -se 10 \
        --selection Forgetting --lr 0.01 \
        -sp ./result --batch 128 \
        --label "$LABEL" \
        --seed $SEED

    ###########################################
    # 4) Decision Boundary-based: DeepFool
    ###########################################
    CUDA_VISIBLE_DEVICES=0 python -u main.py \
        --fraction 0.04 --dataset ELIXIR --data_path ../../data/embeddings_h5/ \
        --num_exp 2 --workers 4 --optimizer SGD -se 10 \
        --selection DeepFool --lr 0.01 \
        -sp ./result --batch 128 \
        --label "$LABEL" \
        --seed $SEED

    ###########################################
    # 5) Gradient Matching-based: GradMatch
    ###########################################
    CUDA_VISIBLE_DEVICES=0 python -u main.py \
        --fraction 0.04 --dataset ELIXIR --data_path ../../data/embeddings_h5/ \
        --num_exp 2 --workers 4 --optimizer SGD -se 10 \
        --selection GradMatch --lr 0.01 \
        -sp ./result --batch 128 \
        --label "$LABEL" \
        --seed $SEED

    ###########################################
    # 6) Bilevel Optimization: Glister
    ###########################################
    CUDA_VISIBLE_DEVICES=0 python -u main.py \
        --fraction 0.04 --dataset ELIXIR --data_path ../../data/embeddings_h5/ \
        --num_exp 2 --workers 4 --optimizer SGD -se 10 \
        --selection Glister --lr 0.01 \
        -sp ./result --batch 128 \
        --label "$LABEL" \
        --seed $SEED

    # ###########################################
    # # 7) Submodular-based: GraphCut + NaiveGreedy
    # ###########################################
    # CUDA_VISIBLE_DEVICES=0 python -u main.py \
    #     --fraction 0.04 --dataset ELIXIR --data_path ../../data/embeddings_h5/ \
    #     --num_exp 2 --workers 4 --optimizer SGD -se 10 \
    #     --selection Submodular --submodular GraphCut --submodular_greedy NaiveGreedy \
    #     --lr 0.01 -sp ./result --batch 128 \
    #     --label "$LABEL" \
    #     --seed $SEED

done
