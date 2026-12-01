"""S5 feasibility probe: pool counts, GPU-vs-reference kernel validation, Gram timings, libsvm timings. Prints times and counts only."""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import s5_lib as L
from qml_exact import kernels
from qve.process import data_prepare_cv
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import rbf_kernel
import torch
print("gpu", torch.cuda.get_device_name(0), "mem GB", torch.cuda.get_device_properties(0).total_memory / 1e9, flush=True)
if not os.path.exists(f"{L.WORK}/split.npz"):
    t = time.time(); print("pool", L.build_pool(), f"{time.time()-t:.0f}s", flush=True)
X, y, trp, te = L.load("rad-dino")
print("pool rows", len(y), "train pool", len(trp), "test", len(te), "test prevalence", y[te].mean(), flush=True)
rs = np.random.RandomState(0)
# validation of the GPU Gram against the CPU references
for q, n in [(8, 300), (12, 200), (16, 60)]:
    F = rs.uniform(-1, 1, (n, q)); G = F[: n // 2]
    ps, pt = L.gpu_statevectors(F, 1.0), L.gpu_statevectors(G, 1.0)
    Kg = L.gpu_gram(pt, ps, round8=False)
    Kr = kernels.gram_abs2(kernels.statevectors_chunked(G), kernels.statevectors_chunked(F)) if q <= 12 else kernels.mps_kernel(G, F, workers=4, round8=False)
    print(f"validate q={q} max|dK| {np.abs(Kg-Kr).max():.2e}", flush=True)
# timings at scale on real features
for q in (8, 12, 16):
    for N in (16000, 36000):
        tr = np.random.RandomState(1).permutation(trp)[:N]
        Ftr, Fte = data_prepare_cv(q, X[tr], X[te], fix_leakage=True, pi_angles=False); Ftr, Fte = np.asarray(Ftr, float), np.asarray(Fte, float)
        torch.cuda.synchronize(); t = time.time()
        ps = L.gpu_statevectors(Ftr, 1.0); pt = L.gpu_statevectors(Fte, 1.0)
        K = L.gpu_gram(ps, ps, unit_diag=True); Kt = L.gpu_gram(pt, ps)
        torch.cuda.synchronize(); tq = time.time() - t
        gam = 1.0 / (q * Ftr.var()); t = time.time(); R = L.gpu_rbf(Ftr, Ftr, gam); Rt = L.gpu_rbf(Fte, Ftr, gam); torch.cuda.synchronize(); tr_g = time.time() - t
        t = time.time(); _ = rbf_kernel(Ftr[:4000], Ftr, gamma=gam); tr_c = (time.time() - t) * (N / 4000)  # CPU estimate scaled from 4000 rows
        print(f"gram q={q} N={N}: quantum GPU {tq:.1f}s (psi GB {ps.numel()*16/1e9:.1f}) | rbf GPU {tr_g:.1f}s | rbf CPU est {tr_c:.0f}s", flush=True)
        del ps, pt; torch.cuda.empty_cache()
        if q == 8:
            ytr = y[tr]
            for nm, KK in (("quantum", K), ("rbf", R)):
                for C in (1.0, 10.0):
                    t = time.time(); c = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(KK, ytr); fs = time.time() - t
                    t = time.time(); c.decision_function(Kt if nm == "quantum" else Rt); ds = time.time() - t
                    print(f"  libsvm {nm} N={N} C={C}: fit {fs:.0f}s predict {ds:.0f}s n_sv {c.n_support_.sum()}", flush=True)
            t = time.time(); LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(X[tr], ytr); print(f"  logreg full emb N={N}: {time.time()-t:.0f}s", flush=True)
        del K, Kt, R, Rt
