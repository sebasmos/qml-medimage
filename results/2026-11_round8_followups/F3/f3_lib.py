"""F3 shared code: ORIGINAL DeepCore GradMatch OMP (numpy/scipy path, device cpu) with resumable checkpoints.  See RUNBOOK_F3.md.
Arithmetic of omp_exact_ckpt is line for line the loop of deepcore/methods/gradmatch.py orthogonal_matching_pursuit_np (scipy lstsq, scipy nnls);
only checkpoint save/restore is added.  Private arrays (gradients, selections) live in F3/private/ (git-ignored, never committed)."""
import os, sys, json, time, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
S6 = os.path.abspath(os.path.join(HERE, "..", "..", "2026-11_method_larger_n", "S6"))
PRIV = os.path.join(HERE, "private")
PROD = os.path.expanduser("~/orcd/pool/s5_scale/s6")          # stored production selections (cluster only)
N = 16000


def save_atomic(path, **arrs):
    tmp = path + ".tmp.npz"; np.savez(tmp, **arrs); os.replace(tmp, path)


def omp_exact_ckpt(A, b, budget, ckpt=None, every=50, lam=1., max_steps=None, log=None):
    """Original orthogonal_matching_pursuit_np.  A (d, n) float32, b (d,) float32.  Resumes from ckpt (the list of chosen indices) if it exists."""
    from scipy.linalg import lstsq
    d, n = A.shape
    if budget <= 0: budget = 0
    elif budget > n: budget = n
    x = np.zeros(n, dtype=np.float32); resid = np.copy(b); indices = []
    boolean_mask = np.ones(n, dtype=bool); all_idx = np.arange(n)
    start = 0
    if ckpt and os.path.exists(ckpt):
        indices = [int(i) for i in np.load(ckpt)["indices"]]; start = len(indices)
        boolean_mask[indices] = False
        if start == 1:
            A_i = A[:, indices[0]]; projections = A.T.dot(b)
            x_i = projections[indices[0]] / A_i.T.dot(A_i)
        else:
            A_i = np.vstack([A[:, j] for j in indices])
            x_i = lstsq(A_i.dot(A_i.T) + lam * np.identity(A_i.shape[0]), A_i.dot(b))[0]
        resid = b - A_i.T.dot(x_i)
        if log: log(f"resumed at step {start}")
    t0 = time.time()
    for i in range(start, budget):
        if max_steps is not None and i >= max_steps: return None
        projections = A.T.dot(resid)
        index = np.argmax(projections[boolean_mask])
        index = all_idx[boolean_mask][index]
        indices.append(index.item())
        boolean_mask[index] = False
        if indices.__len__() == 1:
            A_i = A[:, index]
            x_i = projections[index] / A_i.T.dot(A_i)
        else:
            A_i = np.vstack([A_i, A[:, index]])
            x_i = lstsq(A_i.dot(A_i.T) + lam * np.identity(A_i.shape[0]), A_i.dot(b))[0]
        resid = b - A_i.T.dot(x_i)
        if ckpt and (len(indices) % every == 0):
            save_atomic(ckpt, indices=np.array(indices, dtype=np.int64))
            if log and len(indices) % (every * 10) == 0: log(f"step {len(indices)}/{budget} elapsed_this_job {time.time() - t0:.0f}s")
    if ckpt: save_atomic(ckpt, indices=np.array(indices, dtype=np.int64))
    return indices


def nnls_stage(A, b, indices, lam=1.):
    """Final step of the original: x_i = nnls(A_i A_i^T + lam I, A_i b)[0]; x[indices] = x_i (budget > 1)."""
    from scipy.optimize import nnls
    A_i = np.vstack([A[:, j] for j in indices])
    x = np.zeros(A.shape[1], dtype=np.float32)
    x[indices] = nnls(A_i.dot(A_i.T) + lam * np.identity(A_i.shape[0]), A_i.dot(b))[0]
    return x
