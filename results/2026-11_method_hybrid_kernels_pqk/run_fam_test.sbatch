#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --constraint=rocky8
#SBATCH --job-name=hk_fam_test
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/fam_test_%j.log
# Follow-up F1: the tfi circuit of mps_fam.py (CPU and GPU path) against qiskit statevectors on synthetic angles, then GPU against CPU kernels of tfi at 16, 64, 128 and 256 qubits. No patient data.
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
module load miniforge/24.3.0-0
conda activate qml-medimage
NV=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")${LD_LIBRARY_PATH:-}
echo "host=$(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) start=$(date)"
python -u test_mps_fam.py gpu 2>&1 | tail -60
python - <<"PY"
import sys, time
import numpy as np
sys.path.insert(0, ".")
import mps_fam as F, mps_general as M
rng = np.random.RandomState(3)
print("tfi, GPU against CPU on synthetic angles")
for q in (16, 64, 128, 256):
    for beta in (1.0, 0.25, 0.03125):
        A = rng.uniform(0, np.pi, size=(20, q)) * beta
        off = ~np.eye(20, dtype=bool)
        for name, reps, chi in (("tfi2", 2, 4), ("tfi3", 3, 8)):
            t0 = time.time(); TG, dG = F.build(A, "tfi", reps, chi, True); KG = M.fidelity_gram(TG, TG, 8, 8, symmetric=True).get(); BG = M.bloch(TG, M._xp(True)).get(); tg = time.time() - t0
            t0 = time.time(); TC, dC = F.build(A, "tfi", reps, chi, False); KC = M.fidelity_gram(TC, TC, 8, 8, symmetric=True); BC = M.bloch(TC, M._xp(False)); tc = time.time() - t0
            d = np.abs(KG - KC)[off]; kc = KC[off]
            rel = float((d[kc > 1e-3] / kc[kc > 1e-3]).max()) if (kc > 1e-3).any() else float("nan")
            print(f"q={q} beta={beta} {name}: discarded gpu {dG:.1e} cpu {dC:.1e} | max|dK| {d.max():.1e} | max rel dK (K>1e-3) {rel:.1e} | median K {np.median(kc):.1e} | max|dBloch| {np.abs(BG - BC).max():.1e} | {tg:.0f}s gpu {tc:.0f}s cpu", flush=True)
PY
echo "end=$(date)"
