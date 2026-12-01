#!/usr/bin/env python
"""F4 v3 (RUNBOOK_F4.md Amendment 3, infrastructure only): same estimator, folds, kernels, grids and reading as f4_run.py; only how the inner-CV fits are scheduled changes.
Every (fold, C) fit of one kernel is its own CPU process (fork, the Gram blocks are shared copy-on-write), each finished fit is saved at once, and the plateau rule of
Amendment 1 is applied identically (per fold, C* = smallest C whose fit has no bounded support vector; every larger C takes the AUC of the fit at C*).
f4_run.py and f4_job.sbatch are not edited, so jobs queued before this amendment run the code they were submitted with.  v3 has its own cache (_private/cache_v3).
  python f4_run_v3.py selftest    v3 scheduler against the original S9 per-C loop on the 12 self-test cells, max abs diff must be exactly 0
  python f4_run_v3.py probe       timing probe (seconds and solver iterations per fit, no AUC is written); writes probe_timing_v3.json
  python f4_run_v3.py prefill | pilot | pilotall | worker | list     as in f4_run.py, with the v3 scheduler
"""
import json, os, sys, tempfile, time
import multiprocessing as mp
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
S9 = os.path.abspath(os.path.join(HERE, "..", "..", "2026-11_method_larger_n", "S9"))
sys.path.insert(0, S9)
import numpy as np
import s9_lib as L
import s9_run as R

PRIV = os.path.join(HERE, "_private")
R.HERE = HERE; R.PARTS = os.path.join(HERE, "parts"); R.GRIDS = os.path.join(HERE, "grids.json")
R.CLAIMS = os.path.join(PRIV, "claims"); R.SCORES = os.path.join(PRIV, "scores"); R.CACHE = os.path.join(PRIV, "cache_v3")
R.C_LADDER = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000, 300000, 1000000, 3000000, 10000000]
s9g = json.load(open(os.path.join(S9, "grids.json")))["echo"]
R.START["echo"] = {k: s9g[k] for k in ("mode", "q_bw", "r_bw", "C_q", "C_r")}
NPROC = int(os.environ.get("F4_PROCS", "8"))
FORK = mp.get_context("fork")
_G = {}          # blocks handed to the forked children: key -> (Ktr, ytr, Kva, yva)
CUR = None       # per-fit cache file of the kernel call being scored (set by TunerV3)


def _fit(key, C, path):
    """One fit, the same calls as cv_kernel_plateau in f4_run.py: AUC on the validation fold and the no-bounded-support-vector flag.  Result goes to a file."""
    from sklearn.svm import SVC
    from sklearn.metrics import roc_auc_score
    Ktr, ytr, Kva, yva = _G[key]; t = time.time()
    n1 = ytr.sum(); n0 = len(ytr) - n1; w = {0: len(ytr) / (2.0 * n0), 1: len(ytr) / (2.0 * n1)}
    c = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(Ktr, ytr)
    auc = roc_auc_score(yva, c.decision_function(Kva))
    a = np.abs(c.dual_coef_[0]); sv = ytr[c.support_]; bw_ = np.where(sv == 1, w[1], w[0]) * C
    res = [float(auc), bool((a < bw_ * (1 - 1e-7)).all()), time.time() - t, int(np.max(getattr(c, "n_iter_", [-1])))]
    json.dump(res, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)


class Pool:
    """Forked fit processes; each writes its result to a file on node-local disk (no shared queue, so stopping a process cannot block the others)."""
    def __init__(self):
        self.dir = tempfile.mkdtemp(prefix="f4v3_"); self.run = {}; self.k = 0

    def start(self, tag, key, C):
        path = os.path.join(self.dir, f"{self.k}.json"); self.k += 1
        p = FORK.Process(target=_fit, args=(key, C, path), daemon=True); p.start(); self.run[tag] = (p, path, time.time())

    def poll(self):
        out = []
        for tag, (p, path, ts) in list(self.run.items()):
            alive = p.is_alive()
            if os.path.exists(path):
                p.join(); out.append((tag, json.load(open(path)))); os.remove(path); del self.run[tag]
            elif not alive:
                out.append((tag, None)); del self.run[tag]
        if not out:
            time.sleep(0.5)
        return out

    def kill(self, tag):
        p, path, ts = self.run.pop(tag); p.terminate(); p.join()
        if os.path.exists(path):
            os.remove(path)


def cv_kernel_v3(K, y, folds, Cs, nthr):
    """Inner-CV AUC per C, identical to cv_kernel_plateau (f4_run.py) and so to R.cv_kernel (S9), with one process per (fold, C) fit and a per-fit cache."""
    done = json.load(open(CUR)) if CUR and os.path.exists(CUR) else {}          # "fold|C" -> [auc, plateau]
    order = sorted(Cs); nf = len(folds)
    for fi, (tr, va) in enumerate(folds):
        _G[fi] = (np.ascontiguousarray(K[np.ix_(tr, tr)]), y[tr], np.ascontiguousarray(K[np.ix_(va, tr)]), y[va])
    pstar = {fi: min([float(k.split("|")[1]) for k, v in done.items() if int(k.split("|")[0]) == fi and v[1]], default=None) for fi in range(nf)}
    pend = [(fi, C) for C in order for fi in range(nf) if f"{fi}|{float(C)}" not in done and (pstar[fi] is None or C < pstar[fi])]
    pool = Pool()
    while pend or pool.run:
        while pend and len(pool.run) < NPROC:
            fi, C = pend.pop(0)
            if pstar[fi] is None or C < pstar[fi]:
                pool.start((fi, C), fi, C)
        for (fi, C), res in pool.poll():
            if res is None:
                raise RuntimeError(f"fit process fold {fi} C {C} died without a result")
            done[f"{fi}|{float(C)}"] = res[:2]
            if CUR:
                os.makedirs(os.path.dirname(CUR), exist_ok=True); json.dump(done, open(CUR + ".tmp", "w")); os.replace(CUR + ".tmp", CUR)
            if res[1] and (pstar[fi] is None or C < pstar[fi]):
                pstar[fi] = C
                for tag in [t for t in pool.run if t[0] == fi and t[1] > C]:
                    pool.kill(tag)
    _G.clear()
    out = {}
    for C in Cs:
        v = []
        for fi in range(nf):
            src = C if (pstar[fi] is None or C <= pstar[fi]) else pstar[fi]
            v.append(done[f"{fi}|{float(src)}"][0])
        out[C] = float(np.mean(v))
    return out


ORIG_CV = R.cv_kernel
R.cv_kernel = cv_kernel_v3


class TunerV3(R.Tuner):
    def score(self, model, bw, Cs):
        global CUR
        CUR = os.path.join(R.CACHE, "fits", f"{os.path.basename(self.cf)[:-5]}__{model}__{R.rd(bw)}.json") if self.cf else None
        try:
            return super().score(model, bw, Cs)
        finally:
            CUR = None


R.Tuner = TunerV3


def selftest():
    """Same 12 cells as the f4_run.py self-test (one pilot task, two RBF bandwidths, C from 0.3 to 10000): v3 scheduler against the original S9 loop, exact equality."""
    global CUR
    CUR = None
    t = ("echopilot", "ins", "vjepa2-vitl", 128, 4000, 0)
    P = R.Prep(t, pilot=True); worst = 0.0; n = 0
    for bw in (0.0015625, 0.3):
        K = L.gpu_rbf(P.Ftr, P.Ftr, bw * P.gs); Cs = [0.3, 10, 300, 1000, 3000, 10000]
        new = cv_kernel_v3(K, P.ytr, P.folds, Cs, R.NTHR); old = ORIG_CV(K, P.ytr, P.folds, Cs, R.NTHR)
        for c in Cs:
            worst = max(worst, abs(new[c] - old[c])); n += 1
    print(f"selftest v3: {n} cells, max abs diff to the original solver loop {worst:.2e}", flush=True)
    assert worst == 0.0, "v3 scheduler does not reproduce the original solver exactly"


def prefill():
    os.makedirs(R.CACHE, exist_ok=True)
    Cs = R.START["echo"]["C_q"] + [c for c in R.C_LADDER if c > 1000]
    for t in R.pilot_tasks("echo"):
        P = R.Prep(t, pilot=True); tu = R.Tuner(P, R.START["echo"]["mode"], f"{R.CACHE}/pilot_{R.tid(t)}.json")
        for m, bws in (("q", R.START["echo"]["q_bw"]), ("r", R.START["echo"]["r_bw"])):
            for bw in bws:
                tu.score(m, bw, Cs)
        print("prefilled", R.tid(t), flush=True)


# ------------------------------------------------------------------ timing probe (Amendment 3): seconds and iterations per fit, nothing else
PROBE_TASKS = [("echopilot", "ins", "vjepa2-vitl", 128, "full", 0), ("echopilot", "ins", "vjepa2-vitl", 128, 4000, 0), ("echopilot", "gender", "vjepa2-vitl", 128, 4000, 0)]
PROBE_BW = [0.0015625, 0.1, 3.0]
PROBE_C = [1000, 10000, 100000, 1000000, 10000000]
PROBE_TMO = float(os.environ.get("F4_PROBE_TMO", "600"))           # seconds per fit, then the fit is stopped and recorded as censored
PROBE_DEADLINE = float(os.environ.get("F4_PROBE_DEADLINE", "3300"))  # seconds after which no new fit is started


def probe():
    t00 = time.time(); chains = []; mode = R.START["echo"]["mode"]; meta = {}
    for t in PROBE_TASKS:
        P = R.Prep(t, pilot=True); meta[R.tid(t)] = dict(n_train=int(P.n), n_features=int(P.dd))
        for m in ("q", "r"):
            for bw in PROBE_BW:
                K = P.gram_q(bw, mode, P.Ftr, P.Ftr, True) if m == "q" else L.gpu_rbf(P.Ftr, P.Ftr, bw * P.gs)
                for fi, (tr, va) in enumerate(P.folds):
                    key = (R.tid(t), m, bw, fi)
                    _G[key] = (np.ascontiguousarray(K[np.ix_(tr, tr)]), P.ytr[tr], np.ascontiguousarray(K[np.ix_(va, tr)]), P.ytr[va])
                    chains.append(dict(key=key, i=0, n_fold_train=int(len(tr))))
                del K
        print("probe kernels ready", R.tid(t), f"{time.time() - t00:.0f}s", flush=True)
    pool = Pool(); rec = []; idle = list(chains); t0 = time.time(); byk = {ch["key"]: ch for ch in chains}

    def add(ch, C, status, sec=None, it=None):
        k = ch["key"]; rec.append(dict(task=k[0], model=k[1], bw=k[2], fold=k[3], n_fold_train=ch["n_fold_train"], C=C, status=status, seconds=sec, n_iter=it))

    def close(ch, status):
        for C in PROBE_C[ch["i"]:]:
            add(ch, C, status)
        ch["i"] = len(PROBE_C)
    while idle or pool.run:
        while idle and len(pool.run) < NPROC:
            ch = idle.pop(0)
            if time.time() - t0 > PROBE_DEADLINE:
                close(ch, "not_run_deadline"); continue
            pool.start(ch["key"], ch["key"], PROBE_C[ch["i"]])
        for key, res in pool.poll():
            ch = byk[key]; C = PROBE_C[ch["i"]]; ch["i"] += 1
            if res is None:
                add(ch, C, "died"); close(ch, "skipped_after_died"); continue
            add(ch, C, "plateau" if res[1] else "done", round(res[2], 1), res[3])
            if res[1]:
                close(ch, "skipped_plateau")
            elif ch["i"] < len(PROBE_C):
                idle.append(ch)
        for key, (p, path, ts) in list(pool.run.items()):
            if time.time() - ts > PROBE_TMO and not os.path.exists(path):
                pool.kill(key); ch = byk[key]; add(ch, PROBE_C[ch["i"]], "censored", round(time.time() - ts, 1)); ch["i"] += 1; close(ch, "skipped_after_censored")
    import sklearn
    json.dump(dict(what="F4 v3 timing probe: seconds and libsvm iterations per (kernel, fold, C) fit; no AUC, no per-row data", tasks=meta, C=PROBE_C, bw=PROBE_BW,
                   timeout_sec=PROBE_TMO, procs=NPROC, host=os.uname().nodename, job=os.environ.get("SLURM_JOB_ID"), sklearn=sklearn.__version__,
                   wall_sec=round(time.time() - t00, 1), fits=sorted(rec, key=lambda r: (r["task"], r["model"], r["bw"], r["fold"], r["C"]))),
              open(os.path.join(HERE, "probe_timing_v3.json"), "w"), indent=1)
    print(f"probe done: {len(rec)} records in {time.time() - t00:.0f}s", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "list":
        T = [t for t in R.tasks() if t[0] == "echo"]; print(len(T), "echo tasks")
    elif cmd == "selftest":
        selftest()
    elif cmd == "probe":
        selftest(); probe()
    elif cmd == "prefill":
        selftest(); prefill()
    elif cmd == "pilot":
        os.makedirs(R.CACHE, exist_ok=True); R.pilot("echo")
    elif cmd == "pilotall":
        selftest(); prefill(); R.pilot("echo")
    elif cmd == "worker":
        if not os.path.exists(R.GRIDS):
            print("grids.json missing: pilot not finished, worker not started", flush=True); sys.exit(0)
        os.makedirs(R.CACHE, exist_ok=True); R.worker(["echo"])
