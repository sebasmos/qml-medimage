"""S9b primitive checks on synthetic data only (no cluster data, no S9b results): moment-matrix bootstrap against direct resampling, partial correlation, partial R2,
weighted KS and SMD, rotation orthogonality, permutation importance identical to the S8 suite."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s9b_cpu as C
import s9b_run as R
import s8_lib as L

rs = np.random.RandomState(0); n = 500; B = 20
x = rs.randn(n); a = 0.6 * x + rs.randn(n); b = 0.5 * a + rs.randn(n); c = rs.randn(n) + 0.3 * b
V = np.column_stack([x, a, b, c]); W = C.weights(B, n, seed=3)
ixs = np.random.RandomState(3)
Cb = C.cov_batch(W, V)


def direct_pcor(M, i, j, ctrl):
    Z = np.column_stack([np.ones(len(M))] + [M[:, k] for k in ctrl]); ri = M[:, i] - Z @ np.linalg.lstsq(Z, M[:, i], rcond=None)[0]; rj = M[:, j] - Z @ np.linalg.lstsq(Z, M[:, j], rcond=None)[0]
    return np.corrcoef(ri, rj)[0, 1]


# row 0 observed; rows 1.. rebuilt from the same rng stream
rs2 = np.random.RandomState(3)
for bb in range(1, 4):
    ix = rs2.randint(0, n, n); M = V[ix]
    assert abs(C.pcor(Cb, 0, 1, [2, 3])[bb] - direct_pcor(M, 0, 1, [2, 3])) < 1e-9
    assert abs(C.corr(Cb, 0, 3)[bb] - np.corrcoef(M[:, 0], M[:, 3])[0, 1]) < 1e-9
    y = M[:, 0]; X = np.column_stack([np.ones(n), M[:, 1], M[:, 2], M[:, 3]])
    rf = ((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2).mean(); X2 = X[:, [0, 2, 3]]; rw = ((y - X2 @ np.linalg.lstsq(X2, y, rcond=None)[0]) ** 2).mean()
    assert abs(C.rss(Cb, 0, [1, 2, 3])[bb] - rf) < 1e-9 and abs(C.rss(Cb, 0, [2, 3])[bb] - rw) < 1e-9
assert abs(C.pcor(Cb, 0, 1, [2, 3])[0] - direct_pcor(V, 0, 1, [2, 3])) < 1e-9
print("moment matrices, partial correlation, RSS: ok")

# weighted KS and SMD against scipy and direct formulas
from scipy.stats import ks_2samp
age = rs.randint(20, 90, n).astype(float); s = (rs.rand(n) < 0.2).astype(float) * 2
ages = np.unique(age); G = (age[:, None] == ages[None, :]).astype(float)
o = C.set_stats((s * np.ones((1, n))), (5 - s) * np.ones((1, n)), dict(age=age), G)
rep_s = np.repeat(age, s.astype(int)); rep_c = np.repeat(age, (5 - s).astype(int))
assert abs(o["ks_age"][0] - ks_2samp(rep_s, rep_c).statistic) < 1e-12
smd = (rep_s.mean() - rep_c.mean()) / np.sqrt((rep_s.var() + rep_c.var()) / 2)
assert abs(o["smd_age"][0] - smd) < 1e-12 and o["size"][0] == len(rep_s)
print("weighted KS and SMD: ok")

for q in (8, 12, 16):
    Q = R.rot_matrix(q, 3); assert np.abs(Q @ Q.T - np.eye(q)).max() < 1e-12
print("rotation orthogonal: ok")

# pi_occ equals the PI and OCC of the S8 suite
q = 5; Ftr = rs.randn(300, q); ytr = (Ftr[:, 0] + 0.5 * Ftr[:, 1] + rs.randn(300) > 0).astype(int); Fte = rs.randn(400, q); yte = (Fte[:, 0] + 0.5 * Fte[:, 1] + rs.randn(400) > 0).astype(int)
m = L.LRModel(Ftr, ytr, 1.0); med = np.median(Ftr, 0); sub = np.arange(200)
suite = L.importance_suite(m.dec, Fte, yte, med, q, sub)
pi, occ = R.pi_occ(m.dec, Fte, yte, med, q, L.auc(yte, m.dec(Fte)))
assert np.abs(pi - np.array(suite["pi"])).max() < 1e-12 and np.abs(occ - np.array(suite["occ"])).max() < 1e-12
print("pi_occ equals S8 importance suite: ok")
print("all S9b primitive checks passed")
