#!/usr/bin/env python
"""F4: S9 echo arm with the regularisation C grid extended.  Thin wrapper around the unchanged S9 code (imported from ../../2026-11_method_larger_n/S9):
only the work folders, the C ladder and the starting grid are replaced.  Design and fixed reading: RUNBOOK_F4.md.
  python f4_run.py pilot      grid-extension pilot (inner-CV AUC only), writes pilot_echo.json and grids.json
  python f4_run.py worker     production, 80 echo tasks (resumable; claims, caches, per-row scores in _private/, never committed)
  python f4_run.py list
"""
import glob, json, os, shutil, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
S9 = os.path.abspath(os.path.join(HERE, "..", "..", "2026-11_method_larger_n", "S9"))
sys.path.insert(0, S9)
import s9_lib as L
import s9_run as R

PRIV = os.path.join(HERE, "_private")
R.HERE = HERE; R.PARTS = os.path.join(HERE, "parts"); R.GRIDS = os.path.join(HERE, "grids.json")
R.CLAIMS = os.path.join(PRIV, "claims"); R.SCORES = os.path.join(PRIV, "scores"); R.CACHE = os.path.join(PRIV, "cache")
R.C_LADDER = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000, 300000, 1000000, 3000000, 10000000]
s9g = json.load(open(os.path.join(S9, "grids.json")))["echo"]
R.START["echo"] = {k: s9g[k] for k in ("mode", "q_bw", "r_bw", "C_q", "C_r")}


def cv_kernel_plateau(K, y, folds, Cs, nthr):
    """Same inner-CV AUC per C as R.cv_kernel, computed exactly but faster.  Per fold the C values are fitted in ascending order; once a fit has no bounded support
    vector (every |alpha| below its box bound C * class weight) the dual solution is the hard-margin solution and is feasible and optimal for every larger C,
    so the AUC of all larger C equals that fit's AUC (exact up to solver tolerance).  Parallel over folds."""
    from joblib import Parallel, delayed
    import numpy as np
    from sklearn.svm import SVC
    from sklearn.metrics import roc_auc_score
    order = sorted(Cs)

    def one(tr, va):
        ytr = y[tr]; n1 = ytr.sum(); n0 = len(ytr) - n1; w = {0: len(ytr) / (2.0 * n0), 1: len(ytr) / (2.0 * n1)}
        bound_w = np.where(ytr == 1, w[1], w[0])
        Ktr = K[np.ix_(tr, tr)]; Kva = K[np.ix_(va, tr)]; res = {}; plateau = None
        for C in order:
            if plateau is not None:
                res[C] = plateau; continue
            c = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(Ktr, ytr)
            res[C] = roc_auc_score(y[va], c.decision_function(Kva))
            a = np.abs(c.dual_coef_[0]); sv = ytr[c.support_]; bw_ = np.where(sv == 1, w[1], w[0]) * C
            if (a < bw_ * (1 - 1e-7)).all():
                plateau = res[C]
        return res
    out = Parallel(n_jobs=min(nthr, len(folds)), prefer="threads")(delayed(one)(tr, va) for tr, va in folds)
    return {C: float(np.mean([o[C] for o in out])) for C in Cs}


ORIG_CV = R.cv_kernel
R.cv_kernel = cv_kernel_plateau


def seed_cache():
    """No reuse of S9 cells: the S9 inner-CV cache does not reproduce with the committed code in the current environment (Amendment 2), so every cell is recomputed."""
    os.makedirs(R.CACHE, exist_ok=True)


def selftest():
    """The plateau shortcut must reproduce the original per-C solver loop (R.cv_kernel as in S9) on fresh fits, to 1e-6, at C from 0.3 to 10000."""
    import numpy as np
    t = ("echopilot", "ins", "vjepa2-vitl", 128, 4000, 0)
    P = R.Prep(t, pilot=True); worst = 0.0; n = 0
    for bw in (0.0015625, 0.3):
        K = L.gpu_rbf(P.Ftr, P.Ftr, bw * P.gs); Cs = [0.3, 10, 300, 1000, 3000, 10000]
        new = cv_kernel_plateau(K, P.ytr, P.folds, Cs, R.NTHR); old = ORIG_CV(K, P.ytr, P.folds, Cs, R.NTHR)
        for c in Cs:
            worst = max(worst, abs(new[c] - old[c])); n += 1
    print(f"selftest: {n} cells, max abs diff to the original solver loop {worst:.2e}", flush=True)
    assert worst < 1e-6, "plateau shortcut does not reproduce the original solver"


def prefill():
    # computation-order helper only: compute every (bandwidth, C up to 1e7) inner-CV cell of the pilot tasks in one wide parallel call per bandwidth,
    # so the sequential pilot rounds become cache hits.  The cells are the deterministic S9 inner-CV scores, the extension rule itself is unchanged.
    seed_cache()
    Cs = R.START["echo"]["C_q"] + [c for c in R.C_LADDER if c > 1000]
    for t in R.pilot_tasks("echo"):
        P = R.Prep(t, pilot=True); tu = R.Tuner(P, R.START["echo"]["mode"], f"{R.CACHE}/pilot_{R.tid(t)}.json")
        for m, bws in (("q", R.START["echo"]["q_bw"]), ("r", R.START["echo"]["r_bw"])):
            for bw in bws:
                tu.score(m, bw, Cs)
        print("prefilled", R.tid(t), flush=True)

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "list":
        T = [t for t in R.tasks() if t[0] == "echo"]; print(len(T), "echo tasks")
    elif cmd == "pilot":
        seed_cache(); R.pilot("echo")
    elif cmd == "pilotall":
        seed_cache(); selftest(); prefill(); R.pilot("echo")
    elif cmd == "selftest":
        seed_cache(); selftest()
    elif cmd == "prefill":
        seed_cache(); prefill()
    elif cmd == "worker":
        if not os.path.exists(R.GRIDS):
            print("grids.json missing: pilot not finished, worker not started", flush=True); sys.exit(0)
        seed_cache(); R.worker(["echo"])
