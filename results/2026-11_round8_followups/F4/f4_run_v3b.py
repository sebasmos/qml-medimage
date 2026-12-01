#!/usr/bin/env python
"""F4 v3b (RUNBOOK_F4.md Amendment 3b, infrastructure only): the v3 scheduler of f4_run_v3.py (imported unchanged) with the Gram matrices computed once on a GPU
and kept on the cluster outside git, so the inner-CV fits run in CPU-only array jobs and no GPU is held for CPU work.  Same estimator, folds, kernels, grids, ladder
and reading.  Per-row files (Gram matrices, test scores, claims) live under /orcd/pool/005/sebasmos/f4_scale, never in the clone.
  python f4_run_v3b.py kernels pilot|prod      GPU: self-test gate, then every tuning Gram matrix of the pilot or production tasks into the store (skips existing)
  python f4_run_v3b.py fits pilot|prod I       CPU: inner-CV fits of task number I from the stored Gram matrices (resumable per fit)
  python f4_run_v3b.py pilot                   GPU: self-test gate, then the extension rule of the runbook on the 32 pilot tasks (cache hits); writes pilot_echo.json, grids_v3.json
  python f4_run_v3b.py worker                  GPU: production, 80 echo tasks (tuning from the cache, final Gram, fit and test scoring as in S9); needs grids_v3.json
  python f4_run_v3b.py status pilot|prod       counts of stored kernels and finished tuning cells (aggregates only)
"""
import hashlib, json, os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import f4_run_v3 as V
R, L = V.R, V.L
STORE = os.environ.get("F4_STORE", "/orcd/pool/005/sebasmos/f4_scale")
KDIR = os.path.join(STORE, "kernels")
R.GRIDS = os.path.join(HERE, "grids_v3.json")            # grids.json is written only by the old chain's code path; see Amendment 3b
R.CLAIMS = os.path.join(STORE, "claims"); R.SCORES = os.path.join(STORE, "scores")


def _sig(P):
    h = hashlib.md5(np.ascontiguousarray(P.ytr[:P.nt]).tobytes())
    for tr, va in P.folds:
        h.update(np.ascontiguousarray(va).tobytes())
    return dict(n=int(P.nt), sig=h.hexdigest())


def kernel(P, mode, model, bw, name, save=False):
    """Tuning Gram matrix of one (task, kernel, bandwidth): from the store if present, otherwise computed on the GPU with the S9 calls."""
    p = os.path.join(KDIR, f"{name}__{model}__{R.rd(bw)}.npy"); mp_ = os.path.join(KDIR, f"{name}.meta.json")
    if os.path.exists(p):
        assert json.load(open(mp_)) == _sig(P), f"stored kernels of {name} belong to other rows, labels or folds"
        return None if save else np.load(p)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(f"kernel not in the store and no GPU on this node: {os.path.basename(p)}")
    Ft = P.Ftr[:P.nt]
    K = P.gram_q(bw, mode, Ft, Ft, True) if model == "q" else L.gpu_rbf(Ft, Ft, bw * P.gs)
    if save:
        os.makedirs(KDIR, exist_ok=True)
        if not os.path.exists(mp_):
            json.dump(_sig(P), open(mp_ + ".tmp", "w")); os.replace(mp_ + ".tmp", mp_)
        assert json.load(open(mp_)) == _sig(P)
        np.save(p + ".tmp.npy", K); os.replace(p + ".tmp.npy", p)
    return K


class TunerV3b(V.TunerV3):
    """R.Tuner.score with the Gram matrix taken from the store and the fits run by the v3 scheduler (per-fit cache)."""
    def score(self, model, bw, Cs):
        need = [C for C in Cs if R.ckey(model, bw, C) not in self.cache]
        if need:
            P = self.P; name = os.path.basename(self.cf)[:-5]
            K = kernel(P, self.mode, model, bw, name)
            V.CUR = os.path.join(R.CACHE, "fits", f"{name}__{model}__{R.rd(bw)}.json")
            try:
                res = V.cv_kernel_v3(K, P.ytr[:P.nt], P.folds, need, self.nthr)
            finally:
                V.CUR = None
            for C, s in res.items():
                self.cache[R.ckey(model, bw, C)] = s
            del K
            os.makedirs(os.path.dirname(self.cf), exist_ok=True); json.dump(self.cache, open(self.cf + ".tmp", "w")); os.replace(self.cf + ".tmp", self.cf)
        return {C: self.cache[R.ckey(model, bw, C)] for C in Cs}


R.Tuner = TunerV3b


def plan(stage):
    """(task, pilot flag, cache name, bandwidths per kernel, C values per kernel) for every task of the stage."""
    if stage == "pilot":
        g = R.START["echo"]; Cs = g["C_q"] + [c for c in R.C_LADDER if c > 1000]
        return [(t, True, f"pilot_{R.tid(t)}", {"q": g["q_bw"], "r": g["r_bw"]}, {"q": Cs, "r": Cs}) for t in R.pilot_tasks("echo")], g["mode"]
    g = R.grids()["echo"]
    return [(t, False, R.tid(t), {"q": g["q_bw"], "r": g["r_bw"]}, {"q": g["C_q"], "r": g["C_r"]}) for t in R.tasks() if t[0] == "echo"], g["mode"]


def kernels(stage):
    T, mode = plan(stage)
    for t, pil, name, bws, Cs in T:
        P = R.Prep(t, pilot=pil)
        for m in ("q", "r"):
            for bw in bws[m]:
                kernel(P, mode, m, bw, name, save=True)
        print("kernels stored", name, flush=True)


def fits(stage, i):
    T, mode = plan(stage); t, pil, name, bws, Cs = T[i]
    P = R.Prep(t, pilot=pil); tu = R.Tuner(P, mode, f"{R.CACHE}/{name}.json")
    for m in ("q", "r"):
        for bw in bws[m]:
            tu.score(m, bw, Cs[m]); print("scored", name, m, bw, flush=True)
    print("fits done", name, flush=True)


def status(stage):
    T, mode = plan(stage); nk = nc = tk = tc = 0
    for t, pil, name, bws, Cs in T:
        c = json.load(open(f"{R.CACHE}/{name}.json")) if os.path.exists(f"{R.CACHE}/{name}.json") else {}
        for m in ("q", "r"):
            for bw in bws[m]:
                tk += 1; nk += os.path.exists(os.path.join(KDIR, f"{name}__{m}__{R.rd(bw)}.npy"))
                tc += len(Cs[m]); nc += sum(R.ckey(m, bw, C) in c for C in Cs[m])
    print(f"{stage}: tasks {len(T)}, kernels stored {nk} of {tk}, tuning cells done {nc} of {tc}", flush=True)
    return nc == tc


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "kernels":
        V.selftest(); kernels(sys.argv[2])
    elif cmd == "fits":
        fits(sys.argv[2], int(sys.argv[3]))
    elif cmd == "status":
        status(sys.argv[2])
    elif cmd == "pilot":
        V.selftest(); os.makedirs(R.CACHE, exist_ok=True); R.pilot("echo")
    elif cmd == "worker":
        if not os.path.exists(R.GRIDS):
            print("grids_v3.json missing: pilot not finished, worker not started", flush=True); sys.exit(0)
        V.selftest(); R.worker(["echo"])
