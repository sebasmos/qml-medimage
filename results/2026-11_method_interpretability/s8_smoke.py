"""Smoke test of the S8 primitives on random angles (no data): Pauli features against dense Pauli matrices and the MPS code, noCX product state against its
statevector, mid-cut entropy, exact Shapley efficiency."""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s5_lib as L5, s8_lib as L
from pqk_mps import pqk_bloch_mps
rs = np.random.RandomState(0); n = 5; S = 40
F = rs.uniform(-1, 1, (S, n)); beta = 1.3
psi = L5.gpu_statevectors(F, beta)
PF = L.pauli_features(psi, n)
I2 = np.eye(2); Xm = np.array([[0, 1], [1, 0]], complex); Ym = np.array([[0, -1j], [1j, 0]]); Zm = np.diag([1., -1]).astype(complex); M = dict(X=Xm, Y=Ym, Z=Zm)
def dense(ops):
    out = np.array([[1.0 + 0j]])
    for k in range(n):
        out = np.kron(out, M[ops[k]] if k in ops else I2)
    return out
pc = psi.cpu().numpy(); err = 0
for ci, (ops, _) in enumerate(L.pauli_columns(n)):
    ex = np.einsum("si,ij,sj->s", pc.conj(), dense(ops), pc)
    assert np.abs(ex.imag).max() < 1e-12; err = max(err, np.abs(ex.real - PF[:, ci]).max())
print("pauli vs dense max err", err)
print("pauli singles vs MPS max err", np.abs(PF[:, :3 * n] - pqk_bloch_mps(beta * F)).max())
# noCX: product formula against explicit product statevector
U = L.prod_states(F, beta, torch); sv = U[:, 0, :]
for k in range(1, n):
    sv = (sv[:, :, None] * U[:, k, None, :]).reshape(S, -1)
ov_state = (sv[:5].conj() @ sv[5:12].T); k_state = (ov_state.real ** 2 + ov_state.imag ** 2).cpu().numpy()
k_prod = np.exp(L.prod_logk(U[:5], U[5:12]))
print("noCX product vs statevector kernel max err", np.abs(k_state - k_prod).max())
e, top = L.mid_cut(sv, n); print("noCX mid-cut entropy max (expect 0)", float(e.max()))
e, top = L.mid_cut(psi, n); print("BSP mid-cut entropy max, mean; max third weight", float(e.max()), float(e.mean()), float(top[:, 2].max()))
# exact Shapley efficiency with a toy decision function
y = rs.randint(0, 2, 300); Fte = rs.randn(300, 8); Fte[:, 0] += y; Fte[:, 3] += 0.5 * y; med = np.median(Fte, 0)
w = np.array([1, 0, 0, .5, 0, 0, 0, 0.]); r = L.importance_suite(lambda Z: Z @ w, Fte, y, med, 8, np.arange(300))
print("shapley sum", r["shap_sum"], "auc-0.5", r["auc_all"] - 0.5, "v_empty", r["v_empty"], "shap", np.round(r["shap"], 3))
q16 = L.importance_suite(lambda Z: Z[:, :16] @ np.r_[1, np.zeros(15)] if Z.shape[1] >= 16 else Z @ w, np.c_[Fte, Fte], y, np.r_[med, med], 16, np.arange(300), n_perm=4)
print("q16 sampled shapley sum", q16["shap_sum"], "full-0.5", q16["v_full"] - 0.5, "se max", max(q16["shap_se"]))

# Bloch form of the product kernel equals the complex form
Ub = L.prod_bloch(F, beta, torch); kb = torch.ones(5, 7, dtype=torch.float32, device="cuda")
for k in range(n):
    kb = kb * ((1.0 + Ub[:5, k, :] @ Ub[5:12, k, :].T) * 0.5)
print("Bloch vs complex product kernel max err", np.abs(kb.cpu().numpy() - k_prod).max())
