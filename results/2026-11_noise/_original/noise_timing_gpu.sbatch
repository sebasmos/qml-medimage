#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=noise_gpu
#SBATCH --output=/home/sebasmos/orcd/pool/code/QML-MedImage/results/2026-11_noise/logs/noise_gpu_%j.log
# no `module` calls: node1700 (job 27404572) had no lmod; use the env directly and its pip CUDA 12 libraries
cd /home/sebasmos/orcd/pool/code/QML-MedImage
ENV=/home/sebasmos/orcd/pool/envs/qml-medimage-aer
PY=$ENV/bin/python
SP=$ENV/lib/python3.11/site-packages
export LD_LIBRARY_PATH=$(ls -d $SP/nvidia/*/lib 2>/dev/null | paste -sd:):$SP/cuquantum/lib:$SP/cutensor/lib:$ENV/lib:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "host=$(hostname) start=$(date)"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
$PY -c "from qiskit_aer import AerSimulator; print(AerSimulator().available_devices())"
for Q in 4 6; do for DEV in GPU CPU; do
  $PY -u results/2026-11_noise/noise_qsvm.py --mode time --q $Q --seed 0 --n-pairs 1000 --threads 8 --batch 1000 --device $DEV
done; done
echo "exit=$? end=$(date)"
