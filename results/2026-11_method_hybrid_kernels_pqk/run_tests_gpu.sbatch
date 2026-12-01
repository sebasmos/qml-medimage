#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --constraint=rocky8
#SBATCH --job-name=hk_tests_gpu
#SBATCH --exclude=node1700,node1801,node4004,node4007,node4008,node5003,node5004,node5005,node5101,node5103,node5104,node5106,node5202,node5203,node5204,node5603,node5500-c1,node5501-c1,node5502-c1,node5600-c1,node5601-c1,node5602-c1,node5700-c1,node5701-c1,node5702-c1,node5800-c1,node5801-c1,node5802-c1,node5900-c1
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/tests_gpu_%j.log
# All tests that need a GPU (3 Nov 2026, after the final audit): the repository's pytest suite on a GPU node (23 tests are skipped on the login node), the GPU path of the matrix-product-state
# simulator against the exact simulator, and GPU against CPU kernels on synthetic angles. Blackwell GPUs (B200, B300, RTX PRO 6000) are excluded by node name as in gpu_test.sbatch.
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk
module load miniforge/24.3.0-0
conda activate qml-medimage
NV=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")${LD_LIBRARY_PATH:-}
echo "host=$(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) start=$(date)"
echo "=== pytest tests (GPU node)"
python -u -m pytest tests -q -p no:cacheprovider -rs 2>&1 | tail -30
cd results/2026-11_method_hybrid_kernels_pqk
echo "=== test_mps_general.py gpu"
python -u test_mps_general.py gpu 2>&1 | tail -16
echo "=== test_gpu_vs_cpu.py"
python -u test_gpu_vs_cpu.py 2>&1 | tail -40
echo "end=$(date)"
