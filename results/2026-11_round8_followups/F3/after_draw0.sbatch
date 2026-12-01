#!/bin/bash
#SBATCH --job-name=F3_after_d0
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:30:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F3/logs/%x_%j.out
hostname; date
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F3
bash f3_after_draw0.sh; echo rc=$?
