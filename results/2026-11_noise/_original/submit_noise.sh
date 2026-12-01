#!/bin/bash
# Writes the three sbatch files for the noise experiment into results/2026-11_noise and submits them
# (timing; kernel array; assemble+aggregate after the array).
set -e
D=/home/sebasmos/orcd/pool/code/QML-MedImage/results/2026-11_noise
mkdir -p "$D/logs" "$D/parts"

cat > "$D/noise_timing.sbatch" <<'EOF'
#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --job-name=noise_time
#SBATCH --output=/home/sebasmos/orcd/pool/code/QML-MedImage/results/2026-11_noise/logs/noise_time_%j.log
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
conda activate /home/sebasmos/orcd/pool/envs/qml-medimage-aer
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "host=$(hostname) start=$(date) cpus=$SLURM_CPUS_PER_TASK"
for Q in 4 6; do
  python -u results/2026-11_noise/noise_qsvm.py --mode time --q $Q --seed 0 --n-pairs 1000 --threads 8 --batch 1000
done
echo "exit=$? end=$(date)"
EOF

cat > "$D/noise_kernels.sbatch" <<'EOF'
#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --job-name=noise_kern
#SBATCH --array=0-47
#SBATCH --requeue
#SBATCH --output=/home/sebasmos/orcd/pool/code/QML-MedImage/results/2026-11_noise/logs/noise_kern_%A_%a.log
# task -> (q, seed, variant, chunk): 2 q x 3 seeds x 2 variants x 4 chunks = 48 tasks
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
conda activate /home/sebasmos/orcd/pool/envs/qml-medimage-aer
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
QS=(4 6); SEEDS=(0 1 2); VARS=(shots noisy); NCH=4
T=$SLURM_ARRAY_TASK_ID
CH=$((T % NCH)); T=$((T / NCH))
V=${VARS[$((T % 2))]}; T=$((T / 2))
S=${SEEDS[$((T % 3))]}; T=$((T / 3))
Q=${QS[$T]}
echo "task=$SLURM_ARRAY_TASK_ID q=$Q seed=$S variant=$V chunk=$CH/$NCH host=$(hostname) start=$(date) attempt=${SLURM_RESTART_COUNT:-0}"
python -u results/2026-11_noise/noise_qsvm.py --mode kernel --q $Q --seed $S --variant $V --chunk $CH --n-chunks $NCH --threads 8 --batch 2000
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
EOF

cat > "$D/noise_assemble.sbatch" <<'EOF'
#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --job-name=noise_asm
#SBATCH --output=/home/sebasmos/orcd/pool/code/QML-MedImage/results/2026-11_noise/logs/noise_asm_%j.log
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
conda activate /home/sebasmos/orcd/pool/envs/qml-medimage-aer
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "host=$(hostname) start=$(date)"
set -e
for Q in 4 6; do for S in 0 1 2; do
  python -u results/2026-11_noise/noise_qsvm.py --mode assemble --q $Q --seed $S --n-chunks 4
done; done
python -u results/2026-11_noise/noise_qsvm.py --mode aggregate --qs 4,6 --seeds 0,1,2
echo "exit=$? end=$(date)"
EOF

JT=$(sbatch --parsable "$D/noise_timing.sbatch")
JK=$(sbatch --parsable "$D/noise_kernels.sbatch")
JA=$(sbatch --parsable --dependency=afterok:$JK "$D/noise_assemble.sbatch")
echo "timing=$JT kernels=$JK assemble=$JA"
echo "timing=$JT kernels=$JK assemble=$JA submitted=$(date -Is)" >> "$D/logs/job_ids.txt"
