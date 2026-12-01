#!/usr/bin/env python
"""F4b: the echo refit F4 repeated on the other valid patient partition of the inner folds and with two more low bandwidth points (RUNBOOK_F4b.md).
The F4 code (../F4/f4_run_v3c.py and what it imports, down to the S9 code) is imported unchanged; nothing under ../F4 or under the F4 store is written.
Only locations, the fold store, the grid file and the kernel lookup are replaced.

Variants (partition, grid):
  p1g0  stored partition of F4, frozen grid of F4      control: must reproduce the committed F4 results exactly
  p2g0  other partition,        frozen grid of F4
  p1g1  stored partition,       frozen grid plus two lower bandwidth points for both kernels
  p2g1  other partition,        frozen grid plus two lower bandwidth points for both kernels

Per-row files (folds, Gram matrices, test scores, claims) and the tuning caches live under /orcd/pool/005/sebasmos/f4b_scale, outside the clone.
The Gram matrices of the frozen grid are read from the F4 store (read only): a tuning Gram matrix does not depend on the folds.

  python f4b_run.py grids                 write grids_g0.json (copy of ../F4/grids_v3.json) and grids_g1.json (two lower bandwidth points added)
  python f4b_run.py nodecheck             CPU, read only: does this node give the stored partition of F4 or another one (counts only)
  python f4b_run.py foldpin               CPU: store the folds of the 80 tasks as computed on this node, only if the node gives another partition than F4
  python f4b_run.py seedcache             copy the 80 F4 tuning caches (inner-CV AUC per cell, aggregates) into the p1 cache of this run
  python f4b_run.py kernels               GPU: Gram matrices of the two new bandwidth points, 80 tasks, both kernels
  python f4b_run.py fits p1|p2 I          CPU: inner-CV fits of task I (p1: the new bandwidth points only, the rest is in the seeded cache; p2: every cell)
  python f4b_run.py worker VARIANT        GPU: final Gram, fit and test scoring of the 80 tasks of one variant (S9 run_task, unchanged)
  python f4b_run.py status                counts only
  python f4b_run.py smoke                 GPU: smoke test, writes only under the store (smoke/)
"""
import hashlib, itertools, json, os, shutil, sys, time, types
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
F4 = os.path.abspath(os.path.join(HERE, "..", "F4")); sys.path.insert(0, F4)
import numpy as np
import f4_run_v3c as C
B, V, R = C.B, C.V, C.R
L = V.L
STORE = os.environ.get("F4B_STORE", "/orcd/pool/005/sebasmos/f4b_scale")
F4K, F4FOLDS, F4CACHE, F4GRIDS, F4PARTS = B.KDIR, C.FDIR, R.CACHE, R.GRIDS, R.PARTS      # read only
KDIR = os.path.join(STORE, "kernels")
VARIANTS = {"p1g0": ("p1", "g0"), "p2g0": ("p2", "g0"), "p1g1": ("p1", "g1"), "p2g1": ("p2", "g1")}
NEW_BW = [1.52587890625e-06, 6.103515625e-06]            # two steps of 4 below the lowest point of the frozen grid (2.44140625e-05), the step of the F4 pilot


def configure(variant, root=None):
    """Point the unchanged F4 and S9 code at the folders of one variant.  root (smoke test) redirects every output folder."""
    part, grid = VARIANTS[variant]; root = root or STORE
    R.HERE = HERE
    R.PARTS = os.path.join(HERE, "parts", variant) if root == STORE else os.path.join(root, "parts", variant)
    R.GRIDS = os.path.join(HERE, f"grids_{grid}.json")
    R.CLAIMS = os.path.join(root, variant, "claims"); R.SCORES = os.path.join(root, variant, "scores")
    R.CACHE = os.path.join(root, f"cache_{part}")
    C.FDIR = F4FOLDS if part == "p1" else os.path.join(STORE, "folds_p2")
    C.REQUIRE = True
    B.kernel = kernel
    for d in (R.PARTS, R.CLAIMS, R.SCORES, R.CACHE):
        os.makedirs(d, exist_ok=True)
    return part, grid


def load_folds(fdir, name, n):
    z = np.load(os.path.join(fdir, name + ".npz")); folds = [(z[f"tr{i}"], z[f"va{i}"]) for i in range(int(z["k"]))]
    seen = np.zeros(n, int)
    for tr, va in folds:
        assert len(np.intersect1d(tr, va)) == 0 and len(tr) + len(va) == n, f"stored folds of {name} are not a partition"
        seen[va] += 1
    assert (seen == 1).all(), f"stored folds of {name} do not cover every row exactly once"
    return folds


def same(a, b):
    return len(a) == len(b) and all(np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) for x, y in zip(a, b))


def labsig(P):
    return dict(n=int(P.nt), sig=hashlib.md5(np.ascontiguousarray(P.ytr[:P.nt]).tobytes()).hexdigest())


_checked = set()


def kernel(P, mode, model, bw, name, save=False):
    """Tuning Gram matrix of one (task, kernel, bandwidth).  Frozen-grid points: read from the F4 store after checking that it holds the rows and labels of
    this task (the F4 signature covers the labels and the stored partition, so it is recomputed with the stored F4 folds).  New points: store of this run."""
    fn = f"{name}__{model}__{R.rd(bw)}.npy"; p4 = os.path.join(F4K, fn)
    if os.path.exists(p4):
        if name not in _checked:
            Q = types.SimpleNamespace(ytr=P.ytr, nt=P.nt, folds=load_folds(F4FOLDS, name, int(P.nt)))
            assert json.load(open(os.path.join(F4K, f"{name}.meta.json"))) == B._sig(Q), f"F4 kernels of {name} belong to other rows or labels"
            _checked.add(name)
        return None if save else np.load(p4)
    kd = KERNEL_DIR[0]; p = os.path.join(kd, fn); mp_ = os.path.join(kd, f"{name}.meta.json")
    if os.path.exists(p):
        assert json.load(open(mp_)) == labsig(P), f"stored kernels of {name} belong to other rows or labels"
        return None if save else np.load(p)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(f"kernel not in the store and no GPU on this node: {fn}")
    Ft = P.Ftr[:P.nt]
    K = P.gram_q(bw, mode, Ft, Ft, True) if model == "q" else L.gpu_rbf(Ft, Ft, bw * P.gs)
    if save:
        os.makedirs(kd, exist_ok=True)
        if not os.path.exists(mp_):
            json.dump(labsig(P), open(mp_ + ".tmp", "w")); os.replace(mp_ + ".tmp", mp_)
        assert json.load(open(mp_)) == labsig(P)
        np.save(p + ".tmp.npy", K); os.replace(p + ".tmp.npy", p)
    return K


KERNEL_DIR = [KDIR]


def grids():
    g = json.load(open(F4GRIDS))["echo"]
    g0 = {k: g[k] for k in ("mode", "q_bw", "r_bw", "C_q", "C_r")}
    g1 = dict(g0); g1["q_bw"] = [R.rd(x) for x in NEW_BW] + g0["q_bw"]; g1["r_bw"] = [R.rd(x) for x in NEW_BW] + g0["r_bw"]
    assert g1["q_bw"][:2] == R.extend(g0["q_bw"], R.STEP[("echo", "q")], ["lo"])[:2] and g1["r_bw"][:2] == R.extend(g0["r_bw"], R.STEP[("echo", "r")], ["lo"])[:2]
    json.dump({"echo": g0}, open(os.path.join(HERE, "grids_g0.json"), "w"), indent=1)
    json.dump({"echo": g1}, open(os.path.join(HERE, "grids_g1.json"), "w"), indent=1)
    print("g0 bandwidth points", len(g0["q_bw"]), "g1", len(g1["q_bw"]), "lowest", g1["q_bw"][:3], "C points", len(g0["C_q"]))


def cpu():
    fl = open("/proc/cpuinfo").read()
    return dict(host=os.uname().nodename, cpu=[l.split(":")[1].strip() for l in fl.splitlines() if l.startswith("model name")][0], avx512f=" avx512f" in fl, avx2=" avx2" in fl)


def moved(a, b, n):
    """Share of rows whose validation fold differs between two partitions, after the best matching of the fold labels."""
    la = np.empty(n, int); lb = np.empty(n, int)
    for i, (tr, va) in enumerate(a):
        la[va] = i
    for i, (tr, va) in enumerate(b):
        lb[va] = i
    return float(min(np.mean(la != np.array(pm)[lb]) for pm in itertools.permutations(range(len(a)))))


def foldpin(store):
    configure("p2g0"); T, _ = B.plan("prod"); info = cpu(); rec = []; node = {}
    for t, pil, name, bws, Cs in T:
        P = C._Prep(t, pilot=False)                       # the folds this node computes with the unchanged S9 code (patient-disjoint, asserted there)
        f1 = load_folds(F4FOLDS, name, int(P.nt)); node[name] = (P.folds, int(P.nt))
        rec.append(dict(task=name, full_pool=t[4] == "full", n=int(P.nt), differs_from_F4=not same(P.folds, f1), share_rows_in_another_fold=moved(P.folds, f1, int(P.nt)),
                        fold_sizes=[int(len(va)) for tr, va in P.folds], fold_sizes_F4=[int(len(va)) for tr, va in f1]))
        del P
    nd = sum(r["differs_from_F4"] for r in rec); nf = sum(r["differs_from_F4"] for r in rec if r["full_pool"])
    print(f"node {info}: tasks whose folds differ from the stored F4 folds: {nd} of {len(rec)}; full-pool tasks: {nf} of 8; "
          f"mean share of rows in another validation fold {np.mean([r['share_rows_in_another_fold'] for r in rec]):.4f}", flush=True)
    out = dict(what="inner folds computed on this node against the stored folds of F4; counts and shares per task, no row or patient identifier", node=info,
               job=os.environ.get("SLURM_JOB_ID"), tasks_differing=nd, full_pool_tasks_differing=nf, n_tasks=len(rec), stored=False, tasks=rec)
    if not store:
        json.dump(out, open(os.path.join(HERE, f"nodecheck_{info['host']}.json"), "w"), indent=1); return 0
    if nd == 0:
        print("this node gives the stored partition of F4: nothing stored", flush=True); return 1
    if nf < 8:
        print("fewer than 8 full-pool tasks differ on this node: nothing stored", flush=True); return 1
    new = agree = 0
    for name, (folds, n) in node.items():
        if os.path.exists(C._fp(name)):
            ok = same(load_folds(C.FDIR, name, n), folds); agree += int(ok)
            if not ok:
                print("a third partition: this node disagrees with the folds already stored for", name, "- nothing changed", flush=True); return 2
        else:
            C._save(name, types.SimpleNamespace(folds=folds)); new += 1
    out["stored"] = True; out["stored_now"] = new; out["equal_to_already_stored"] = agree
    json.dump(out, open(os.path.join(HERE, f"foldpin_p2_{info['host']}.json"), "w"), indent=1)
    print(f"foldpin p2: {new} stored now, {agree} equal to the folds already stored, {new + agree} of {len(rec)} tasks pinned", flush=True)
    return 0 if new + agree == len(rec) else 1


def seedcache():
    part, _ = configure("p1g0"); T, _ = B.plan("prod"); n = cells = 0
    for t, pil, name, bws, Cs in T:
        src = os.path.join(F4CACHE, name + ".json"); dst = os.path.join(R.CACHE, name + ".json")
        c = json.load(open(src)); miss = sum(R.ckey(m, bw, Cv) not in c for m in ("q", "r") for bw in bws[m] for Cv in Cs[m])
        assert miss == 0, f"F4 cache of {name} lacks {miss} cells"
        if not os.path.exists(dst):
            shutil.copyfile(src, dst + ".tmp"); os.replace(dst + ".tmp", dst)
        n += 1; cells += len(c)
    print(f"seedcache: {n} F4 tuning caches in {R.CACHE}, {cells} cells", flush=True)


def kernels():
    configure("p1g1"); T, mode = B.plan("prod")
    for t, pil, name, bws, Cs in T:
        P = R.Prep(t, pilot=pil)
        for m in ("q", "r"):
            for bw in bws[m]:
                kernel(P, mode, m, bw, name, save=True)
        print("kernels stored", name, flush=True)


def status():
    ok = True
    for v in VARIANTS:
        configure(v); T, mode = B.plan("prod"); nk = nc = tk = tc = 0
        for t, pil, name, bws, Cs in T:
            c = json.load(open(f"{R.CACHE}/{name}.json")) if os.path.exists(f"{R.CACHE}/{name}.json") else {}
            for m in ("q", "r"):
                for bw in bws[m]:
                    fn = f"{name}__{m}__{R.rd(bw)}.npy"; tk += 1; nk += os.path.exists(os.path.join(F4K, fn)) or os.path.exists(os.path.join(KDIR, fn))
                    tc += len(Cs[m]); nc += sum(R.ckey(m, bw, Cv) in c for Cv in Cs[m])
        npart = len([f for f in os.listdir(R.PARTS) if f.endswith(".json")]); nfail = len([f for f in os.listdir(R.CLAIMS) if f.endswith(".failed")])
        nfold = sum(os.path.exists(C._fp(name)) for t, pil, name, bws, Cs in T)
        print(f"{v}: tasks {len(T)}, folds {nfold}, kernels {nk} of {tk}, tuning cells {nc} of {tc}, parts {npart}, failed claims {nfail}", flush=True)
        ok = ok and nc == tc and npart == len(T)
    return ok


def worker(variant):
    configure(variant)
    C.REQUIRE = False; V.selftest(); C.REQUIRE = True       # the self-test uses one pilot task, whose folds exist only in the F4 store
    R.worker(["echo"])


def smoke():
    """One small task (the last of the 80, 1,000 training rows), every output under STORE/smoke.  (a) cells of the frozen grid recomputed on the stored partition
    from the stored F4 Gram matrices must equal the F4 cache exactly; (b) the Gram matrices of the two new bandwidth points are computed, checked for
    resolution and fitted; (c) the S9 run_task of variant p1g0 must reproduce the committed F4 part of that task."""
    S = os.path.join(STORE, "smoke"); shutil.rmtree(S, ignore_errors=True); KERNEL_DIR[0] = os.path.join(S, "kernels")
    configure("p1g1", root=S); C.REQUIRE = False; V.selftest(); C.REQUIRE = True
    T, mode = B.plan("prod"); t, pil, name, bws, Cs = T[-1]
    f4c = json.load(open(os.path.join(F4CACHE, name + ".json")))
    P = R.Prep(t, pilot=pil); tu = R.Tuner(P, mode, f"{R.CACHE}/{name}.json"); worst = 0.0; n = 0; t0 = time.time()
    for m in ("q", "r"):
        for bw in (bws[m][2], bws[m][8]):                 # the lowest point of the frozen grid and one in the middle
            for Cv, s in tu.score(m, bw, Cs[m]).items():
                worst = max(worst, abs(s - f4c[R.ckey(m, bw, Cv)])); n += 1
    print(f"smoke (a): {n} cells recomputed from the stored F4 Gram matrices, max abs diff to the F4 cache {worst:.2e}, {time.time() - t0:.0f}s", flush=True)
    assert worst == 0.0
    for m in ("q", "r"):
        for bw in bws[m][:2]:
            t0 = time.time(); K = kernel(P, mode, m, bw, name, save=True); K = K if K is not None else kernel(P, mode, m, bw, name)
            off = 1.0 - K[~np.eye(len(K), dtype=bool)]; sym = float(np.abs(K - K.T).max())
            sc = tu.score(m, bw, Cs[m]); v = np.array(list(sc.values()))
            print(f"smoke (b): {m} bw {bw:g}: 1-K off the diagonal min {off.min():.3e} median {np.median(off):.3e} max {off.max():.3e}, asymmetry {sym:.1e}, "
                  f"{len(v)} cells, all finite {bool(np.isfinite(v).all())}, {time.time() - t0:.0f}s", flush=True)
            assert np.isfinite(v).all() and np.median(off) > 1e-9 and sym < 1e-12   # median 1-K far above the float64 resolution of 1e-16
    configure("p1g0", root=S)
    R.run_task(t)
    new = json.load(open(os.path.join(R.PARTS, name + ".json"))); old = json.load(open(os.path.join(F4PARTS, name + ".json"))); bad = 0
    for a, b in zip(new, old):
        d = max(abs(a["auc"] - b["auc"]), abs(a["cv_auc"] - b["cv_auc"])); bad += int(d != 0 or a["hyper"] != b["hyper"] or a["method"] != b["method"])
        print("smoke (c)", a["method"], a["hyper"], "max abs diff of AUC and inner-CV AUC to the F4 part", d, flush=True)
    assert bad == 0, "the p1g0 path does not reproduce the F4 part"
    print("SMOKE PASSED", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "grids":
        grids()
    elif cmd == "nodecheck":
        sys.exit(foldpin(False))
    elif cmd == "foldpin":
        sys.exit(foldpin(True))
    elif cmd == "seedcache":
        seedcache()
    elif cmd == "kernels":
        C.REQUIRE = False; V.selftest(); kernels()
    elif cmd == "fits":
        configure(sys.argv[2] + "g1"); B.fits("prod", int(sys.argv[3]))
    elif cmd == "worker":
        worker(sys.argv[2])
    elif cmd == "status":
        sys.exit(0 if status() else 1)
    elif cmd == "smoke":
        smoke()
    else:
        print(__doc__); sys.exit(2)
