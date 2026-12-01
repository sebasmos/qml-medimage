#!/usr/bin/env python
"""F4 v3c (RUNBOOK_F4.md Amendment 3c, infrastructure only): f4_run_v3b.py imported unchanged, with the inner-CV folds of every echo task fixed once and read
by every later stage.  Reason: the S9 fold code (GroupKFold over patients) gives a different, equally valid patient partition on some CPU types of the cluster,
so a fit job that lands on such a node fails the signature check of the stored Gram matrices.  v3c stores the folds that belong to the stored Gram matrices
(per-row, on the cluster only, under /orcd/pool/005/sebasmos/f4_scale/folds) and every stage loads them; the signature check of v3b is kept and must pass.
Same estimator, kernels, grids, ladder and reading.
  python f4_run_v3c.py foldstore pilot|prod    CPU: store the folds of each task if this node reproduces the signature written with the Gram matrices
  python f4_run_v3c.py kernels pilot|prod      GPU: as v3b; the folds computed here are stored first (first definition wins) and used for the signature
  python f4_run_v3c.py fits pilot|prod I       CPU: as v3b, folds read from the store (refuses to run without them)
  python f4_run_v3c.py pilot                   GPU: as v3b, only if every pilot tuning cell of the start grid is in the cache (stop rule), folds from the store
  python f4_run_v3c.py worker                  GPU: as v3b, folds from the store
  python f4_run_v3c.py status pilot|prod       counts only
"""
import json, os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import f4_run_v3b as B
V, R = B.V, B.R
FDIR = os.path.join(B.STORE, "folds")
REQUIRE = False          # True: an echo task without stored folds is an error (fits, pilot, worker)
_Prep = R.Prep


def _name(t, pilot):
    return ("pilot_" if pilot else "") + R.tid(t)


def _fp(name):
    return os.path.join(FDIR, name + ".npz")


def _save(name, P):
    os.makedirs(FDIR, exist_ok=True)
    d = {"k": np.array(len(P.folds))}
    for i, (tr, va) in enumerate(P.folds):
        d[f"tr{i}"] = np.asarray(tr); d[f"va{i}"] = np.asarray(va)
    tmp = _fp(name) + f".tmp{os.getpid()}.npz"
    np.savez(tmp, **d); os.replace(tmp, _fp(name))


def _load(name, n):
    z = np.load(_fp(name)); folds = [(z[f"tr{i}"], z[f"va{i}"]) for i in range(int(z["k"]))]
    seen = np.zeros(n, int)
    for tr, va in folds:
        assert len(np.intersect1d(tr, va)) == 0 and len(tr) + len(va) == n, f"stored folds of {name} are not a partition"
        seen[va] += 1
    assert (seen == 1).all(), f"stored folds of {name} do not cover every row exactly once"
    return folds


class Prep(_Prep):
    """S9 Prep, then the stored folds of the task in place of the folds computed on this node."""
    def __init__(self, t, pilot=False):
        super().__init__(t, pilot)
        if self.dom != "echo":
            return
        name = _name(t, pilot)
        if os.path.exists(_fp(name)):
            self.folds = _load(name, int(self.nt))
        elif REQUIRE:
            raise RuntimeError(f"no stored folds for {name}: run foldstore or kernels first")


R.Prep = Prep


def foldstore(stage):
    """Store the folds of a task only when the folds computed on this node reproduce the signature saved with the task's Gram matrices."""
    T, mode = B.plan(stage); ok = 0
    flags = open("/proc/cpuinfo").read().split("flags")[1].split("\n")[0].split() if os.path.exists("/proc/cpuinfo") else []
    print("cpu flags: avx2", "avx2" in flags, "avx512f", "avx512f" in flags, "host", os.uname().nodename, flush=True)
    for t, pil, name, bws, Cs in T:
        if os.path.exists(_fp(name)):
            ok += 1; continue
        mp_ = os.path.join(B.KDIR, f"{name}.meta.json")
        if not os.path.exists(mp_):
            print("no stored kernels yet", name, flush=True); continue
        P = _Prep(t, pilot=pil)
        if json.load(open(mp_)) == B._sig(P):
            _save(name, P); ok += 1; print("folds stored", name, flush=True)
        else:
            print("this node gives other folds, nothing stored", name, flush=True)
    print(f"foldstore {stage}: {ok} of {len(T)} tasks have stored folds", flush=True)
    return ok == len(T)


def kernels(stage):
    T, mode = B.plan(stage)
    for t, pil, name, bws, Cs in T:
        P = R.Prep(t, pilot=pil)
        if not os.path.exists(_fp(name)):
            assert not os.path.exists(os.path.join(B.KDIR, f"{name}.meta.json")), f"{name}: kernels stored without folds, run foldstore first"
            _save(name, P)
        for m in ("q", "r"):
            for bw in bws[m]:
                B.kernel(P, mode, m, bw, name, save=True)
        print("kernels stored", name, flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "foldstore":
        sys.exit(0 if foldstore(sys.argv[2]) else 1)
    elif cmd == "kernels":
        V.selftest(); kernels(sys.argv[2])
    elif cmd == "fits":
        REQUIRE = True; B.fits(sys.argv[2], int(sys.argv[3]))
    elif cmd == "status":
        sys.exit(0 if B.status(sys.argv[2]) else 1)
    elif cmd == "pilot":
        if not B.status("pilot"):
            print("pilot fits not complete: stop rule of Amendment 3b point 7 as restated in Amendment 3c, pilot rounds not run", flush=True); sys.exit(3)
        REQUIRE = True; V.selftest(); os.makedirs(R.CACHE, exist_ok=True); R.pilot("echo")
    elif cmd == "worker":
        if not os.path.exists(R.GRIDS):
            print("grids_v3.json missing: pilot not finished, worker not started", flush=True); sys.exit(0)
        REQUIRE = True; V.selftest(); R.worker(["echo"])
    else:
        print(__doc__); sys.exit(2)
