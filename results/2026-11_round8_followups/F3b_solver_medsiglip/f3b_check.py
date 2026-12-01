#!/usr/bin/env python
"""F3b: original DeepCore GradMatch solver against the S6 fast solver (omp_fast) on IDENTICAL gradients, MedSigLIP v2 selection embeddings.
See RUNBOOK_F3b.md.  python f3b_check.py N [N ...]     (draw 0; F3B_SMOKE=1 writes to the private smoke folder only)
Only shares, counts and seconds are written to this folder; selections stay in WORK/f3b (cluster only)."""
import json, os, sys, time, socket
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); S6 = os.path.abspath(os.path.join(HERE, "..", "..", "2026-11_method_larger_n", "S6")); sys.path.insert(0, S6)
import s6_select as S                                   # unchanged S6 module: omp_fast, ArrayDS, run_method, torch.lstsq mapping
L = S.L; ENC = "medsiglip"; DRAW = 0; SMOKE = os.environ.get("F3B_SMOKE") == "1"
TAG = os.environ.get("F3B_TAG", "")                      # amendment 2 (14 Nov 2026): "_a100" for the repeat on the GPU type of the stored selections; empty = the run of the runbook
PRIV = os.path.join(L.WORK, "f3b_smoke" if SMOKE else "f3b" + TAG); os.makedirs(PRIV, exist_ok=True)
OUT = PRIV if SMOKE else HERE
ORIG = S.methods.GradMatch.orthogonal_matching_pursuit  # the unchanged DeepCore function (GPU branch)
assert ORIG is not S.omp_fast and ORIG.__name__ == "orthogonal_matching_pursuit"
CALLS = []


def both(self, A, b, budget, lam=1.):
    """Original solver, then the fast solver, on the same A, b, budget.  Returns the fast solver's weights (as in S6b)."""
    t = time.time(); xo = ORIG(self, A, b, budget, lam); so = time.time() - t
    S.SHORT.clear(); t = time.time(); xf = S.omp_fast(self, A, b, budget, lam); sf = time.time() - t
    CALLS.append(dict(xo=np.asarray(xo), xf=np.asarray(xf), n_class=int(A.shape[1]), grad_dim=int(A.shape[0]), budget=int(budget), sec_orig=so, sec_fast=sf,
                      shortcut=(bool(S.SHORT[-1]) if S.SHORT else None)))
    print("class call", len(CALLS) - 1, "budget", int(budget), "sec original", round(so), "sec fast", round(sf), flush=True)
    return xf


S.methods.GradMatch.orthogonal_matching_pursuit = both


def share(a, b): return float(len(np.intersect1d(a, b)) / len(b))


def run(N):
    part = f"{PRIV}/result_N{N}.json"
    if os.path.exists(part): print("exists", os.path.basename(part), flush=True); return json.load(open(part))
    p = np.load(f"{L.WORK}/pool_{ENC}.npz"); X = p["X"].astype(np.float32); dic = p["dicom_id"]; pth = np.load(f"{L.WORK}/labels.npz")["path"]
    trp = np.load(f"{L.WORK}/split.npz")["train_pool"]; ds = S.ArrayDS(X[trp], pth[trp], dic[trp])
    CALLS.clear(); t0 = time.time()
    ix = np.asarray(S.run_method("GradMatch", ds, N / len(trp), DRAW)); sec = time.time() - t0
    assert len(CALLS) == 2, len(CALLS)
    fast = trp[ix]; orig = []; fchk = []
    for c in range(2):
        ci = np.arange(len(ds.targets))[ds.targets == c]; assert len(ci) == CALLS[c]["n_class"]
        orig.append(trp[ci[np.nonzero(CALLS[c]["xo"])[0]]]); fchk.append(trp[ci[np.nonzero(CALLS[c]["xf"])[0]]])
    orig = np.concatenate(orig); assert set(np.concatenate(fchk).tolist()) == set(fast.tolist())
    r = dict(N=N, draw=DRAW, selection_encoder=ENC, n_original=int(len(orig)), n_fast=int(len(fast)),
             overlap_share_original_vs_fast_identical_gradients=share(fast, orig), rows_differing_original_vs_fast=int(len(orig) - len(np.intersect1d(fast, orig))),
             nnls_shortcut_used_per_class=[c["shortcut"] for c in CALLS], budget_per_class=[c["budget"] for c in CALLS], gradient_dim=CALLS[0]["grad_dim"],
             max_abs_weight_difference=float(max(np.abs(c["xo"] - c["xf"]).max() for c in CALLS)),
             seconds_original_per_class=[round(c["sec_orig"], 1) for c in CALLS], seconds_fast_per_class=[round(c["sec_fast"], 1) for c in CALLS], seconds_total=round(sec, 1),
             host=socket.gethostname(), gpu=torch.cuda.get_device_name(0), torch=torch.__version__)
    st = f"{L.WORK}/s6b/sel_GradMatch_N{N}_d{DRAW}.npy"
    if os.path.exists(st):
        b = np.load(st); r.update(n_stored_s6b=int(len(b)), overlap_share_fast_rerun_vs_stored_s6b=share(fast, b), overlap_share_original_vs_stored_s6b=share(orig, b))
    np.save(f"{PRIV}/orig_sel_N{N}_d{DRAW}.npy", orig); np.save(f"{PRIV}/fast_sel_N{N}_d{DRAW}.npy", fast)
    json.dump(r, open(part + ".tmp", "w")); os.replace(part + ".tmp", part); print("F3B", r, flush=True); return r


if __name__ == "__main__":
    Ns = [int(a) for a in sys.argv[1:]]; R = [run(N) for N in Ns]
    ok = bool(all(r["overlap_share_original_vs_fast_identical_gradients"] >= 0.98 for r in R))
    out = dict(results=R, rule="pass if overlap_share_original_vs_fast_identical_gradients >= 0.98 at N = 2000 and N = 8000 (RUNBOOK_F3b.md)", **{"pass": ok})
    json.dump(out, open(f"{OUT}/solver_check_medsiglip{TAG}.json", "w"), indent=1)
    import pandas as pd; pd.DataFrame(R).to_csv(f"{OUT}/solver_check_medsiglip{TAG}.csv", index=False)
    print("DONE pass", ok, flush=True)
