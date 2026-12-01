#!/bin/bash

LABELS=("has_pathology")

for LABEL in "${LABELS[@]}"; do
    echo "=============================="
    echo " Running experiments for label: $LABEL"
    echo "=============================="

    ###########################################
    # 7) Submodular-based: GraphCut + NaiveGreedy
    ###########################################
    CUDA_VISIBLE_DEVICES=0 python -u main.py \
        --fraction 0.04 --dataset ELIXIR --data_path ../../data/embeddings_h5/ \
        --num_exp 1 --workers 4 --optimizer SGD -se 10 \
        --selection Submodular --submodular GraphCut --submodular_greedy NaiveGreedy \
        --lr 0.001 -sp ./result --batch 128 \
        --label "$LABEL" --seed 5

    CUDA_VISIBLE_DEVICES=0 python -u main.py \
        --fraction 0.04 --dataset ELIXIR --data_path ../../data/embeddings_h5/ \
        --num_exp 1 --workers 4 --optimizer SGD -se 10 \
        --selection Submodular --submodular GraphCut --submodular_greedy NaiveGreedy \
        --lr 0.001 -sp ./result --batch 128 \
        --label "$LABEL" --seed 6

    CUDA_VISIBLE_DEVICES=0 python -u main.py \
        --fraction 0.04 --dataset ELIXIR --data_path ../../data/embeddings_h5/ \
        --num_exp 1 --workers 4 --optimizer SGD -se 10 \
        --selection Submodular --submodular GraphCut --submodular_greedy NaiveGreedy \
        --lr 0.001 -sp ./result --batch 128 \
        --label "$LABEL" --seed 7

    CUDA_VISIBLE_DEVICES=0 python -u main.py \
        --fraction 0.04 --dataset ELIXIR --data_path ../../data/embeddings_h5/ \
        --num_exp 1 --workers 4 --optimizer SGD -se 10 \
        --selection Submodular --submodular GraphCut --submodular_greedy NaiveGreedy \
        --lr 0.001 -sp ./result --batch 128 \
        --label "$LABEL" --seed 8

    CUDA_VISIBLE_DEVICES=0 python -u main.py \
        --fraction 0.04 --dataset ELIXIR --data_path ../../data/embeddings_h5/ \
        --num_exp 1 --workers 4 --optimizer SGD -se 10 \
        --selection Submodular --submodular GraphCut --submodular_greedy NaiveGreedy \
        --lr 0.001 -sp ./result --batch 128 \
        --label "$LABEL" --seed 9

done