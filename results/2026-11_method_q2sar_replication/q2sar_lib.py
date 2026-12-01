"""
q2sar_lib.py -- replication of the QSAR hybrid quantum multiple-kernel pipeline described in arXiv 2506.14920 (v4), public data only.

Specified by the text: descriptors standardised (StandardScaler), PCA to 4 dimensions, 8 fidelity kernels from "varied feature maps"
(angle-embedding rotations and CNOT entangling gates, PennyLane) and 3 RBF kernels, combined by uniform average or by selecting the
single kernel with the highest centred kernel alignment, SVM on the result, Gradient Boosting on the same 4 PCA features as the classical
baseline, metrics AUC / accuracy / precision / recall / F1 on a held-out 20 percent.
NOT specified (assumptions made here, stated in the README): the eight feature maps, the angle scaling, the RBF widths, the SVM C, the
split procedure and seed, whether PCA was fitted before the split.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.metrics.pairwise import laplacian_kernel, rbf_kernel
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact.geometry import centre  # noqa: E402
from qml_exact.kernels import Sim  # noqa: E402

# ---- the eight angle-embedding + CNOT feature maps (assumption: rotation axis x entangler layout x repetitions)
FEATURE_MAPS = [
    ('RX_chain_r1', dict(rot='X', ent='chain', reps=1)),
    ('RY_chain_r1', dict(rot='Y', ent='chain', reps=1)),
    ('HRZ_chain_r1', dict(rot='Z', ent='chain', reps=1)),
    ('RX_ring_r1', dict(rot='X', ent='ring', reps=1)),
    ('RY_ring_r1', dict(rot='Y', ent='ring', reps=1)),
    ('RX_chain_r2', dict(rot='X', ent='chain', reps=2)),
    ('RY_chain_r2', dict(rot='Y', ent='chain', reps=2)),
    ('HRZ_ring_r2', dict(rot='Z', ent='ring', reps=2)),
]


def rx(theta):
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    U = np.zeros((len(theta), 2, 2), dtype=np.complex128)
    U[:, 0, 0] = c; U[:, 1, 1] = c
    U[:, 0, 1] = -1j * s; U[:, 1, 0] = -1j * s
    return U


def embed_states(A, rot, ent, reps):
    """Statevectors of: reps x [ (H on every qubit if rot == 'Z'), rotation(x_i) on qubit i, CNOT chain (i, i+1) (+ closing CNOT for a ring) ]."""
    S, n = A.shape
    sim = Sim(n)
    psi = sim.zero(S)
    gate = {'X': rx, 'Y': Sim.ry, 'Z': Sim.rz}[rot]
    for _ in range(reps):
        if rot == 'Z':
            psi = sim.h_all(psi)
        for q in range(n):
            psi = sim.apply_1q(psi, q, gate(A[:, q]))
        for i in range(n - 1):
            psi = sim.cx(psi, i, i + 1)
        if ent == 'ring' and n > 2:
            psi = sim.cx(psi, n - 1, 0)
    return psi


def fidelity(psi_a, psi_b):
    return np.abs(psi_a @ psi_b.conj().T) ** 2


def zz_states(A, reps=2, entanglement='full'):
    """qiskit ZZFeatureMap(n, reps, entanglement) statevectors (the follow-up design): H^n, P(2 x_i), ZZ phases 2 (pi - x_i)(pi - x_j) on b_i xor b_j = 1."""
    S, n = A.shape
    sim = Sim(n)
    psi = sim.zero(S)
    pairs = [(i, i + 1) for i in range(n - 1)] if entanglement == 'linear' else [(i, j) for i in range(n) for j in range(i + 1, n)]
    bits = sim.bits.astype(np.float64)
    for _ in range(reps):
        psi = sim.h_all(psi)
        phase = 2.0 * (A @ bits.T)                                   # P(2 x_i) on every qubit
        for i, j in pairs:
            xor = (sim.bits[:, i] ^ sim.bits[:, j]).astype(np.float64)
            phase = phase + 2.0 * ((np.pi - A[:, i]) * (np.pi - A[:, j]))[:, None] * xor[None, :]
        psi = psi * np.exp(1j * phase)
    return psi


def bloch_features(psi, n):
    return Sim(n).bloch(psi)


_P1 = {'I': np.eye(2, dtype=np.complex128), 'X': np.array([[0, 1], [1, 0]], dtype=np.complex128),
       'Y': np.array([[0, -1j], [1j, 0]], dtype=np.complex128), 'Z': np.diag([1.0, -1.0]).astype(np.complex128)}
PAIR_LABELS = [a + b for a in 'IXYZ' for b in 'IXYZ' if a + b != 'II']
_PAIR_OPS = np.array([np.kron(_P1[l[0]], _P1[l[1]]) for l in PAIR_LABELS])     # (15, 4, 4); first factor = the lower-numbered qubit


def pair_pauli_features(psi, n):
    """Expectations of the 15 non-identity two-qubit Paulis on the reduced state of every qubit pair (k < l), from the 4 x 4 reduced density matrix
    (qubit 0 = most significant bit, as in Sim). The projected kernel on two-qubit reduced states sums the squared Frobenius distances of these
    reduced states over all pairs, = (1/4) * the squared Euclidean distance of this feature vector; shape (S, 15 * n (n - 1) / 2)."""
    S = psi.shape[0]
    T = psi.reshape((S,) + (2,) * n)
    cols = []
    for k in range(n):
        for l in range(k + 1, n):
            rest = [1 + i for i in range(n) if i not in (k, l)]
            M = np.transpose(T, [0] + rest + [1 + k, 1 + l]).reshape(S, -1, 4)      # (S, 2**(n-2), a), a = 2 b_k + b_l
            rho = np.matmul(M.transpose(0, 2, 1), M.conj())                         # rho[a, a'] = sum_r psi[r, a] conj(psi[r, a'])
            cols.append(np.real(np.einsum('sab,pba->sp', rho, _PAIR_OPS)))
    return np.concatenate(cols, axis=1)


def pqk_kernel(Rtr, Rte, gamma_mult=1.0):
    from sklearn.metrics.pairwise import euclidean_distances
    D_tr = 0.5 * euclidean_distances(Rtr, squared=True)
    med = float(np.median(D_tr[~np.eye(len(D_tr), dtype=bool)]))
    g = gamma_mult / med
    K_tr = np.exp(-g * D_tr)
    np.fill_diagonal(K_tr, 1.0)
    K_te = np.exp(-g * 0.5 * euclidean_distances(Rte, Rtr, squared=True))
    return K_tr, K_te


# ---- classical kernels
def rbf_set(Ftr, Fte, mults=(0.25, 1.0, 4.0)):
    g = 1.0 / (Ftr.shape[1] * Ftr.var())
    return {f'rbf_g{m:g}': (rbf_kernel(Ftr, gamma=m * g), rbf_kernel(Fte, Ftr, gamma=m * g)) for m in mults}


def extra_classical(Ftr, Fte):
    """8 further classical kernels, to give the classical-only control the same number of kernels as the hybrid set."""
    g = 1.0 / (Ftr.shape[1] * Ftr.var())
    out = {}
    for m in (1 / 16, 0.5, 2.0, 16.0):
        out[f'rbf_g{m:g}'] = (rbf_kernel(Ftr, gamma=m * g), rbf_kernel(Fte, Ftr, gamma=m * g))
    out['linear'] = (Ftr @ Ftr.T, Fte @ Ftr.T)
    for d in (2, 3):
        out[f'poly{d}'] = ((Ftr @ Ftr.T / Ftr.shape[1] + 1.0) ** d, (Fte @ Ftr.T / Ftr.shape[1] + 1.0) ** d)
    out['laplacian'] = (laplacian_kernel(Ftr, gamma=g), laplacian_kernel(Fte, Ftr, gamma=g))
    return out


def scale_pair(Ktr, Kte):
    s = float(np.mean(np.diag(Ktr)))
    return Ktr / s, Kte / s


def cka(K, y_pm):
    Kc = centre(K)
    Y = np.outer(y_pm, y_pm)
    Yc = Y - Y.mean(0, keepdims=True) - Y.mean(1, keepdims=True) + Y.mean()
    return float((Kc * Yc).sum() / (np.linalg.norm(Kc) * np.linalg.norm(Yc) + 1e-300))


# ---- data
def load_data(data_dir):
    g = pd.read_csv(os.path.join(data_dir, 'dyrk1a_curated.csv'))
    D = pd.read_csv(os.path.join(data_dir, 'dyrk1a_descriptors.csv.gz'))
    return g, D


def make_dataset(g, mode, seed):
    """Row indices of the molecules used: 'full' = every molecule; 'n354_p35' = 354 molecules with 35 percent actives (124 + 230, the regime
    of the replicated test set); 'n354_nat' = 354 molecules at the natural active fraction."""
    rng = np.random.RandomState(1000 + seed)
    y = g.active.values
    if mode == 'full':
        return np.arange(len(g))
    if mode == 'n354_p35':
        act, ina = np.where(y == 1)[0], np.where(y == 0)[0]
        return np.sort(np.concatenate([rng.choice(act, 124, replace=False), rng.choice(ina, 230, replace=False)]))
    if mode == 'n354_nat':
        return np.sort(rng.choice(len(g), 354, replace=False))
    raise ValueError(mode)


def prepare(D, y, idx, q, seed, leak=False, angle='pi'):
    """Stratified 80/20 split; StandardScaler + PCA(q) fitted on the training rows (or on all rows if leak=True); angles = MinMax to [0, pi]."""
    X = D.values[idx].astype(np.float64)
    yy = y[idx]
    tr, te = train_test_split(np.arange(len(idx)), test_size=0.2, stratify=yy, random_state=seed)
    fit_rows = np.arange(len(idx)) if leak else tr
    sc = StandardScaler().fit(X[fit_rows])
    pca = PCA(n_components=q, svd_solver='full', random_state=0).fit(sc.transform(X[fit_rows]))
    Ztr, Zte = pca.transform(sc.transform(X[tr])), pca.transform(sc.transform(X[te]))
    if angle == 'raw':
        Atr, Ate = Ztr, Zte
    else:
        top = np.pi if angle == 'pi' else 2 * np.pi
        mm = MinMaxScaler(feature_range=(0, top)).fit(Ztr)
        Atr, Ate = mm.transform(Ztr), mm.transform(Zte)
    return dict(Ztr=Ztr, Zte=Zte, Atr=Atr, Ate=Ate, ytr=yy[tr], yte=yy[te], tr=tr, te=te)


def metrics(y, dec, pred):
    return dict(auc=float(roc_auc_score(y, dec)), acc=float(accuracy_score(y, pred)), prec=float(precision_score(y, pred, zero_division=0)),
                rec=float(recall_score(y, pred, zero_division=0)), f1=float(f1_score(y, pred, zero_division=0)))


def svc_eval(Ktr, ytr, Kte, yte, C=1.0):
    svc = SVC(kernel='precomputed', C=C).fit(Ktr, ytr)
    dec = svc.decision_function(Kte)
    return metrics(yte, dec, (dec > 0).astype(int))
