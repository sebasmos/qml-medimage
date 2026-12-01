#!/usr/bin/env python
"""p4_lib.py -- constants, the differentiable circuit and the trained bottleneck of results/2026-11_pos_p4_bottleneck (RUNBOOK.md).

Exact state vectors of Q qubits in torch (float64, CPU), differentiated by autograd.  Nothing per row is printed."""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)

PRIV = '/orcd/pool/005/sebasmos/p4_bottleneck'          # per-row working files, outside git
S5W = '/orcd/pool/005/sebasmos/s5_scale'                # stored pool of the larger-cohort round
CHEX = '/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-chexpert.csv.gz'
SEED = 20261115
ENCS = ['rad-dino', 'medsiglip']
FINDINGS = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Enlarged Cardiomediastinum', 'Fracture',
            'Lung Lesion', 'Lung Opacity', 'Pleural Effusion', 'Pleural Other', 'Pneumonia', 'Pneumothorax']
NS = [80, 320]            # training rows per draw (half cases, half controls); the 80 are the first 40 + 40 of the 320
N_DRAWS = 5
N_VAL = 500               # validation cases; the same number of controls
MIN_CASES = 700           # a finding enters when it has at least this many case patients (1,000 before amendment 1 of the runbook)
Q, R = 10, 2              # qubits, repetitions of the circuit block
LAMS = [0.01, 1.0]        # weight decay of the projection (relative to the size of its start value)
SNAPS = [0, 50, 200]      # training steps at which the model is read (0 = the start value: PLS, no training)
ORTHO = 0.1               # weight of the orthogonality penalty on the rows of the projection
ETAS = [0.5, 1.0, 2.0]    # weight of the connected two-body block, tuned with the SVM (training uses 1.0)
MULTS = [0.25, 0.5, 1.0, 2.0, 4.0]      # kernel bandwidth multipliers on the median rule
CS = [0.1, 1.0, 10.0, 100.0]
EDGES = [(i, i + 1) for i in range(Q - 1)]
DT = torch.complex128


def slug(s):
    return s.replace(' ', '_')


# ----------------------------------------------------------------------------- circuit
_PAULI = None


def paulis():
    global _PAULI
    if _PAULI is None:
        X = torch.tensor([[0, 1], [1, 0]], dtype=DT)
        Y = torch.tensor([[0, -1j], [1j, 0]], dtype=DT)
        Z = torch.tensor([[1, 0], [0, -1]], dtype=DT)
        I = torch.eye(2, dtype=DT)
        one = [X, Y, Z]
        two = torch.stack([torch.kron(a, b) for a in one for b in one])          # (9, 4, 4), order XX XY XZ YX ...
        left = torch.stack([torch.kron(a, I) for a in one])                      # (3, 4, 4)
        right = torch.stack([torch.kron(I, b) for b in one])
        _PAULI = (two, left, right)
    return _PAULI


def apply_1q(psi, q, U, n):
    """U: (2, 2) constant or (S, 2, 2) per sample; qubit 0 is the most significant index (convention of qml_exact.kernels.Sim)."""
    S = psi.shape[0]
    p = psi.reshape(S, 2 ** q, 2, 2 ** (n - 1 - q))
    if U.dim() == 2:
        out = torch.einsum('ab,sibj->siaj', U, p)
    else:
        out = torch.einsum('sab,sibj->siaj', U, p)
    return out.reshape(S, 2 ** n)


def rz(t):
    U = torch.zeros(len(t), 2, 2, dtype=DT)
    U[:, 0, 0] = torch.exp(-0.5j * t)
    U[:, 1, 1] = torch.exp(0.5j * t)
    return U


def ry(t):
    c, s = torch.cos(t / 2).to(DT), torch.sin(t / 2).to(DT)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


_CX = {}


def cx_perm(n, c, t):
    if (n, c, t) not in _CX:
        idx = np.arange(2 ** n)
        bit = (idx >> (n - 1 - c)) & 1
        _CX[(n, c, t)] = torch.as_tensor(idx ^ (bit << (n - 1 - t)), dtype=torch.long)
    return _CX[(n, c, t)]


def circuit(Z, Lam, ent=True):
    """Z: (S, n) inputs in [-pi/R, pi/R]; Lam: (R, n) rotation scales.  Per repetition l: H on every qubit, Rz(a) then Ry(a) on
    every qubit with a = Lam[l] * z, a CX chain (dropped when ent is False), Rz(a) on every qubit.  With Lam = 1 this is the
    repository circuit bsp_reps (the block of the paper repeated)."""
    S, n = Z.shape
    H = torch.tensor([[1, 1], [1, -1]], dtype=DT) / np.sqrt(2.0)
    psi = torch.zeros(S, 2 ** n, dtype=DT)
    psi[:, 0] = 1.0
    for l in range(Lam.shape[0]):
        A = Z * Lam[l][None, :]
        for q in range(n):
            psi = apply_1q(psi, q, H, n)
        for q in range(n):
            U = torch.einsum('sab,sbc->sac', ry(A[:, q]), rz(A[:, q]))
            psi = apply_1q(psi, q, U, n)
        if ent:
            for i in range(n - 1):
                psi = psi[:, cx_perm(n, i, i + 1)]
        for q in range(n):
            psi = apply_1q(psi, q, rz(A[:, q]), n)
    return psi


def features(psi, n):
    """One-body block (S, 3n): <X_k>, <Y_k>, <Z_k> for every qubit.  Connected two-body block (S, 9 (n - 1)): for every
    neighbouring pair (i, i+1) and Pauli pair (a, b): <a_i b_j> - <a_i><b_j>.  Both from the two-qubit reduced states."""
    two, left, right = paulis()
    S = psi.shape[0]
    one = [None] * n
    conn = []
    for i in range(n - 1):
        p = psi.reshape(S, 2 ** i, 4, 2 ** (n - 2 - i))
        rho = torch.einsum('sicj,sidj->scd', p, p.conj())                          # rho[c, d] = sum psi_c conj(psi_d)
        e2 = torch.einsum('pdc,scd->sp', two, rho).real                            # tr(P rho), (S, 9)
        el = torch.einsum('pdc,scd->sp', left, rho).real                           # (S, 3) of qubit i
        er = torch.einsum('pdc,scd->sp', right, rho).real                          # (S, 3) of qubit i + 1
        one[i] = el
        one[i + 1] = er
        conn.append(e2 - (el[:, :, None] * er[:, None, :]).reshape(S, 9))
    return torch.cat(one, 1), torch.cat(conn, 1)


# ----------------------------------------------------------------------------- kernels and the alignment objective
def sqdist(F):
    G = F @ F.T
    d = torch.diagonal(G)
    return (d[:, None] + d[None, :] - 2 * G).clamp_min(0.0)


def median_off(D):
    n = D.shape[0]
    iu = torch.triu_indices(n, n, 1)
    return torch.median(D[iu[0], iu[1]]).detach().clamp_min(1e-12)


def ckta(K, ypm):
    n = K.shape[0]
    Kc = K - K.mean(0, keepdim=True) - K.mean(1, keepdim=True) + K.mean()
    Yc = torch.outer(ypm, ypm)
    Yc = Yc - Yc.mean(0, keepdim=True) - Yc.mean(1, keepdim=True) + Yc.mean()
    return (Kc * Yc).sum() / (torch.linalg.norm(Kc) * torch.linalg.norm(Yc) + 1e-12)


class Bottleneck:
    """z = (pi / R) tanh(W x + b).  kind: 'q' (circuit with CX chain, connected two-body features), 'q0' (the same circuit
    without the CX chain), 'rbf' (classical counterpart: Gaussian kernel on Lam * z, Lam of shape (R, n) so that the parameter
    count equals the quantum arm; the kernel reads the R * n scaled inputs), 'mlp' (classical counterpart: linear read-out of
    z trained with the logistic loss; Lam unused)."""

    def __init__(self, kind, W0, n=Q, r=R):
        self.kind, self.n, self.r = kind, n, r
        self.W0 = torch.as_tensor(W0, dtype=torch.float64)
        self.W = self.W0.clone().requires_grad_(True)
        self.b = torch.zeros(n, dtype=torch.float64, requires_grad=True)
        self.Lam = torch.ones(r, n, dtype=torch.float64, requires_grad=True)
        self.v = torch.zeros(n, dtype=torch.float64, requires_grad=True)          # read-out of the mlp arm
        self.c = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        self.w0n = float((self.W0 ** 2).sum())

    def z(self, X):
        return (np.pi / self.r) * torch.tanh(X @ self.W.T + self.b)

    def phi(self, X, eta=1.0):
        """Feature vector whose squared distances define the kernel."""
        z = self.z(X)
        if self.kind in ('q', 'q0'):
            one, conn = features(circuit(z, self.Lam, ent=(self.kind == 'q')), self.n)
            return torch.cat([one, eta * conn], 1)
        if self.kind == 'rbf':
            return (z[:, None, :] * self.Lam[None, :, :]).reshape(len(z), -1)
        return z

    def penalty(self, lam):
        Wn = self.W / self.W.norm(dim=1, keepdim=True)
        off = Wn @ Wn.T - torch.eye(self.n, dtype=torch.float64)
        return ORTHO * (off ** 2).sum() / self.n + lam * (self.W ** 2).sum() / self.w0n

    def loss(self, X, ypm, lam, med=None):
        """The bandwidth is the median squared distance of the current step, treated as a constant in the gradient."""
        if self.kind == 'mlp':
            s = self.z(X) @ self.v + self.c
            return torch.nn.functional.softplus(-ypm * s).mean() + self.penalty(lam)
        D = sqdist(self.phi(X))
        K = torch.exp(-D / (median_off(D) if med is None else med))
        return -ckta(K, ypm) + self.penalty(lam)

    def params(self):
        rms = float(self.W0.pow(2).mean().sqrt())
        g = [{'params': [self.W], 'lr': 0.05 * rms}, {'params': [self.b], 'lr': 0.02}]
        if self.kind == 'mlp':
            g.append({'params': [self.v, self.c], 'lr': 0.05})
        else:
            g.append({'params': [self.Lam], 'lr': 0.02})
        return g

    def state(self):
        return {k: getattr(self, k).detach().clone() for k in ('W', 'b', 'Lam', 'v', 'c')}

    def load(self, st):
        for k, v in st.items():
            setattr(self, k, v.clone())


def train(kind, W0, X, y, lam, snaps=SNAPS, seed=SEED):
    """Adam on the full batch; returns {step: state} for the steps in `snaps` and the loss at those steps.
    For the mlp arm step 0 has a zero read-out, so its snapshot 0 is not a model; the caller skips it."""
    torch.manual_seed(seed)
    m = Bottleneck(kind, W0)
    Xt = torch.tensor(np.asarray(X), dtype=torch.float64)
    ypm = torch.as_tensor(2.0 * np.asarray(y) - 1.0, dtype=torch.float64)
    opt = torch.optim.Adam(m.params())
    out, losses = {}, {}
    for step in range(max(snaps) + 1):
        loss = m.loss(Xt, ypm, lam)
        if step in snaps:
            out[step] = m.state()
            losses[step] = float(loss)
        if step == max(snaps):
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    return out, losses


def embed(kind, st, X, eta=1.0, rows=512):
    """Feature vectors (numpy) of the rows X under a stored state; also the bottleneck outputs z."""
    m = Bottleneck(kind, st['W'])
    m.load(st)
    Xt = torch.tensor(np.asarray(X), dtype=torch.float64)
    with torch.no_grad():
        P = torch.cat([m.phi(Xt[a:a + rows], eta) for a in range(0, len(Xt), rows)])
        Zb = m.z(Xt)
    return P.numpy(), Zb.numpy()


def self_test():
    """Checks on random inputs before any data is read.  Returns a list of (name, value, ok)."""
    from qml_exact import kernels
    rng = np.random.RandomState(0)
    out = []
    for n in (4, 6):
        A = rng.uniform(-1, 1, size=(5, n))
        sim = kernels.Sim(n)
        for reps in (1, 2):
            psi = circuit(torch.as_tensor(A), torch.ones(reps, n, dtype=torch.float64)).numpy()
            ref = sim.bsp_reps(A, reps)
            d = float(np.abs(psi - ref).max())
            out.append((f'r{reps}_n{n}_max_abs_diff_to_repository_circuit', d, d < 1e-12))
            one, conn = features(torch.as_tensor(ref), n)
            b = sim.bloch(ref)                                                    # order X_0.., Y_0.., Z_0..
            mine = one.numpy().reshape(5, n, 3).transpose(0, 2, 1).reshape(5, 3 * n)
            d = float(np.abs(mine - b).max())
            out.append((f'r{reps}_n{n}_max_abs_diff_one_body_to_repository_bloch', d, d < 1e-12))
            # two-body block against a dense computation
            X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Zm = np.diag([1.0 + 0j, -1.0])
            P = [X, Y, Zm]
            worst = 0.0
            for i in range(n - 1):
                for a in range(3):
                    for bb in range(3):
                        ops = [np.eye(2)] * n
                        ops[i], ops[i + 1] = P[a], P[bb]
                        O = ops[0]
                        for o in ops[1:]:
                            O = np.kron(O, o)
                        e2 = np.einsum('sa,ab,sb->s', ref.conj(), O, ref).real
                        ea, eb = b[:, a * n + i], b[:, bb * n + i + 1]
                        worst = max(worst, float(np.abs(conn.numpy()[:, 9 * i + 3 * a + bb] - (e2 - ea * eb)).max()))
            out.append((f'r{reps}_n{n}_max_abs_diff_connected_block_to_dense', worst, worst < 1e-12))
    A = torch.as_tensor(rng.uniform(-1, 1, size=(6, Q)))
    Lam = torch.as_tensor(rng.uniform(0.5, 1.5, size=(R, Q)))
    for ent in (True, False):
        psi = circuit(A, Lam, ent)
        d = float(((psi.abs() ** 2).sum(1) - 1).abs().max())
        out.append((f'q{Q}_ent{int(ent)}_norm_error', d, d < 1e-10))
        one, conn = features(psi, Q)
        v = float(conn.abs().max())
        if ent:
            out.append((f'q{Q}_with_cx_largest_connected_correlator', v, v > 1e-3))
        else:
            out.append((f'q{Q}_without_cx_largest_connected_correlator', v, v < 1e-12))
    # gradient check of the alignment objective (autograd against central differences, one entry of W and of Lam)
    torch.manual_seed(0)
    Xs = torch.randn(12, 7, dtype=torch.float64)
    ys = torch.as_tensor([1.0, -1.0] * 6, dtype=torch.float64)
    m = Bottleneck('q', 0.3 * torch.randn(Q, 7, dtype=torch.float64))
    med = median_off(sqdist(m.phi(Xs)))                       # the bandwidth is a constant in the gradient: hold it fixed here
    L0 = m.loss(Xs, ys, 0.1, med)
    gW, gL = torch.autograd.grad(L0, [m.W, m.Lam])
    for name, par, g in (('W', m.W, gW), ('Lam', m.Lam, gL)):
        h = 1e-6
        with torch.no_grad():
            par[0, 0] += h
            lp = float(m.loss(Xs, ys, 0.1, med))
            par[0, 0] -= 2 * h
            lm = float(m.loss(Xs, ys, 0.1, med))
            par[0, 0] += h
        d = abs((lp - lm) / (2 * h) - float(g[0, 0]))
        out.append((f'gradient_{name}_abs_diff_to_central_difference', d, d < 1e-6))
    return out
