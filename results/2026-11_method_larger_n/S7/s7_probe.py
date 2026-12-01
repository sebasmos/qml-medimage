"""S7 probe: validation of the Triton MPS kernel against exact references and timing.  No accuracy figure is computed."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "S5"))
import numpy as np, torch
import s7_lib as L7
import s5_lib as L5
from qml_exact.kernels import mps_kernel, bsp_statevectors
print("gpu", torch.cuda.get_device_name(0), flush=True)
rs = np.random.RandomState(0)
for q in (4, 8, 12, 16):
    for beta in (0.25, 1.0, 2.0):
        F = rs.uniform(-1, 1, (300, q)); G = rs.uniform(-1, 1, (200, q))
        K7 = L7.mps_gram(F, G, beta)
        Kmps = mps_kernel(beta * F, beta * G, round8=False)                       # numpy MPS, qml_exact
        res = f"q={q} beta={beta} max|K7-Kmps|={np.abs(K7 - Kmps).max():.2e}"
        if q <= 16:
            pa = L5.gpu_statevectors(F, beta); pb = L5.gpu_statevectors(G, beta)
            Ksv = L5.gpu_gram(pa, pb, round8=False)                               # exact statevector, complex128 GEMM
            res += f" max|K7-Ksv|={np.abs(K7 - Ksv).max():.2e}"
            del pa, pb; torch.cuda.empty_cache()
        print(res, flush=True)
# CPU statevector reference too (independent code path, numpy)
F = rs.uniform(-1, 1, (60, 10)); G = rs.uniform(-1, 1, (50, 10))
sa, sb = bsp_statevectors(0.7 * F), bsp_statevectors(0.7 * G)
Kc = np.abs(sa.conj() @ sb.T) ** 2
print("q=10 cpu-statevector max|dK|=%.2e" % np.abs(L7.mps_gram(F, G, 0.7) - Kc).max(), flush=True)
# width calibration: -ln K / (beta^2 |dx|^2) for small angles, d = 16..1152, synthetic Gaussian features
for d in (16, 64, 256, 1152):
    X = rs.randn(400, d) * 0.01; Y = rs.randn(400, d) * 0.01
    K = L7.mps_gram(X, Y, 1.0); D2 = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
    k = -np.log(K) / D2
    print(f"d={d} small-angle -lnK/|dx|^2 median={np.median(k):.4f} min={k.min():.4f} max={k.max():.4f}", flush=True)
# timing
for d, A, B in ((128, 8000, 8000), (1152, 8000, 8000), (1152, 20000, 6000)):
    F = rs.uniform(-1, 1, (A, d)) * 0.05; G = rs.uniform(-1, 1, (B, d)) * 0.05
    torch.cuda.synchronize(); t = time.time(); K = L7.mps_gram(F, G, 1.0); torch.cuda.synchronize(); dt = time.time() - t
    print(f"timing d={d} {A}x{B}: {dt:.1f}s  ({A*B*d/dt/1e9:.2f} G pair-features/s)  full-pool(36837x42837) estimate {36837*42837/ (A*B) *dt/60:.1f} min", flush=True)
