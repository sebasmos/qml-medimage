#!/usr/bin/env python
"""S9R: full rerun of the 169 S9 production tasks into NEW empty folders.  Thin wrapper around the unchanged S9 code (imported from ../S9); only the output
folders are replaced.  Design and the fixed decision rule: RUNBOOK_S9R.md.

  python s9r_run.py init               once, before any worker: refuses unless every output folder is empty; writes run_manifest.json
  python s9r_run.py worker [arm ...]   production (arms: cov, covtune, echo, fair, lr), resumable; frozen grids of ../S9/grids.json, no pilots
  python s9r_run.py list

Aggregates go to parts/ here (committed).  Claims, the inner-CV cache and per-row scores go to /orcd/pool/005/sebasmos/s9r_scale (cluster only, never committed).
S9R_SMOKE=1 sends everything, parts included, to /orcd/pool/005/sebasmos/s9r_smoke; S9R_ONLY=<task id>[,<task id>] restricts the worker (smoke test only).
"""
import glob, hashlib, json, os, socket, sys, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
S9 = os.path.abspath(os.path.join(HERE, "..", "S9"))
sys.path.insert(0, S9)
import s9_lib as L
import s9_run as R

SMOKE = os.environ.get("S9R_SMOKE", "") == "1"
WORK = "/orcd/pool/005/sebasmos/s9r_smoke" if SMOKE else "/orcd/pool/005/sebasmos/s9r_scale"
OUT = os.path.join(WORK, "out") if SMOKE else HERE
R.PARTS = os.path.join(OUT, "parts")
R.CLAIMS = os.path.join(WORK, "claims"); R.SCORES = os.path.join(WORK, "scores"); R.CACHE = os.path.join(WORK, "cache")
assert R.GRIDS == os.path.join(S9, "grids.json")          # the frozen S9 grids, read only
MANIFEST = os.path.join(WORK, "run_manifest.json")
CODE = [os.path.join(S9, "s9_run.py"), os.path.join(S9, "s9_lib.py"), os.path.join(S9, "grids.json"), os.path.abspath(__file__)]
INPUTS = [f"{L.WORK}/pub_covtype_c2.npz", f"{L.WORK}/split.npz"] + [f"{L.WORK}/pool_{e}.npz" for e in R.ENCS] + [f"{L.ECHO}/echo_{m}.npz" for m in R.ECHO_MODELS]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def versions():
    import platform, numpy, scipy, sklearn, joblib, torch, triton, pandas
    v = dict(python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__, libsvm="bundled with scikit-learn " + sklearn.__version__,
             joblib=joblib.__version__, pandas=pandas.__version__, torch=torch.__version__, triton=triton.__version__, torch_cuda=torch.version.cuda,
             gpu=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None), host=socket.gethostname(), job=os.environ.get("SLURM_JOB_ID"),
             env=sys.prefix, threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "S9_THREADS")}, time=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    try:
        import cupy; v["cupy"] = cupy.__version__ + " (installed, not used by S9)"
    except Exception:
        v["cupy"] = None
    try:
        from threadpoolctl import threadpool_info
        v["blas"] = [dict(api=i.get("internal_api"), version=i.get("version"), threads=i.get("num_threads")) for i in threadpool_info()]
    except Exception:
        v["blas"] = None
    return v


def init():
    for d in (R.PARTS, R.CLAIMS, R.SCORES, R.CACHE):
        assert not os.path.exists(d) or len(os.listdir(d)) == 0, f"not empty: {d}"
    assert not os.path.exists(MANIFEST), "already initialised"
    for d in (R.PARTS, R.CLAIMS, R.SCORES, R.CACHE):
        os.makedirs(d, exist_ok=True)
    import subprocess
    head = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    man = dict(init_time=time.time(), init_time_text=time.strftime("%Y-%m-%d %H:%M:%S %Z"), git_head=head, work=WORK, parts=R.PARTS, grids=R.GRIDS,
               code_md5={os.path.relpath(p, os.path.dirname(S9)): md5(p) for p in CODE}, input_md5={os.path.basename(p): md5(p) for p in INPUTS},
               input_mtime={os.path.basename(p): time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(p))) for p in INPUTS}, versions_at_init=versions(), n_tasks=len(R.tasks()))
    fd = os.open(MANIFEST, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, json.dumps(man, indent=1).encode()); os.close(fd)
    json.dump(man, open(os.path.join(OUT, "run_manifest.json"), "w"), indent=1)
    print("initialised", WORK, "cache files:", len(os.listdir(R.CACHE)), "tasks:", man["n_tasks"], flush=True)


def check():
    """Every worker start: the run was initialised from empty folders, nothing in the cache predates it, no pilot cache, code and grids unchanged."""
    assert os.path.exists(MANIFEST), "run s9r_run.py init first"
    man = json.load(open(MANIFEST))
    for p in CODE:
        k = os.path.relpath(p, os.path.dirname(S9)); assert md5(p) == man["code_md5"][k], f"changed since init: {k}"
    for d in (R.CACHE, R.SCORES, R.CLAIMS, R.PARTS):
        for f in os.listdir(d):
            assert not f.startswith("pilot_"), f"pilot file in {d}"
            assert os.path.getmtime(os.path.join(d, f)) >= man["init_time"] - 1, f"file older than init in {d}: {f}"
    vd = os.path.join(OUT, "versions"); os.makedirs(vd, exist_ok=True)
    json.dump(versions(), open(os.path.join(vd, f"versions_{os.environ.get('SLURM_JOB_ID', 'nojob')}_{socket.gethostname()}_{int(time.time())}.json"), "w"), indent=1)
    print(f"check ok: cache files at start {len(os.listdir(R.CACHE))}, parts {len(os.listdir(R.PARTS))}, init {man['init_time_text']}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "list":
        T = R.tasks(); print(len(T), "tasks;", {a: sum(1 for t in T if t[0] == a) for a in sorted({t[0] for t in T})})
    elif cmd == "init":
        init()
    elif cmd == "worker":
        check()
        only = [s for s in os.environ.get("S9R_ONLY", "").split(",") if s]
        if only:
            assert SMOKE, "S9R_ONLY is for the smoke test"
            full = R.tasks; R.tasks = lambda: [t for t in full() if R.tid(t) in only]
            assert len(R.tasks()) == len(only)
        R.worker(sys.argv[2:])
    else:
        raise SystemExit("S9R has no pilots: the frozen ../S9/grids.json is used as is")
