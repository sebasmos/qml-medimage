#!/usr/bin/env python
"""R7d: state-vector and CPU baselines for ONE kernel entry, next to the GPU tensor-network contraction of the authors, on the same node and the same pair.

The circuit is the authors' (`make_bsp`, `build_qsvm_qc`, exec-ed verbatim from their benchmark file); the entry is |<0|U(x')^dagger U(x)|0>|^2 as in all their benchmarks.
Methods (each timed on the same pair, the first call of each method after a warm-up is never timed):
  tn_cutn  : their method, cuTensorNet on the GPU (CircuitToEinsum + Network, path search and autotune of 20 iterations as in their scripts, then the contraction of the pair)
  oe_gpu   : the same tensor network, opt_einsum with cupy operands (what their released opt_einsum script does)
  oe_cpu   : the same tensor network, opt_einsum with numpy operands (our patch of that script: backend numpy; the released script contracts cupy arrays)
  aer_cpu  : Qiskit Aer statevector simulator on the CPU, double precision, `save_statevector`, kernel time = transpile + run + get_statevector (their state-vector script accounting,
             with Aer in place of the cuQuantum Appliance, which is not installed)
  aer_gpu  : the same on the GPU (qiskit-aer-gpu)
  sv_cupy  : OUR OWN state-vector implementation on the GPU (cupy): the state of one point (product state, chain of CX as sweeps, final diagonal layer) and the overlap of two states;
             it measures the two primitives from which a Gram matrix with one state per point is built (aggregate_r7d.py combines them)
Synthetic data only: pair "a" angles uniform in [-1, 1] (as in bench_mpi.py), pair "b" uniform in [-0.25, 0.25] (entries of order one, a sharper agreement check; only q <= 20).
Output: <out>/results.jsonl, one line per (tag, method, q, pair); resumable (a done line is not repeated).
Usage: python run_r7d.py --qs 2-33,42,64,128,256 --tag a100 --out out_r7d
"""
import argparse
import json
import os
import statistics
import subprocess
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--qs", default="2-33")
ap.add_argument("--methods", default="tn_cutn,oe_gpu,oe_cpu,aer_cpu,aer_gpu,sv_cupy")
ap.add_argument("--tag", default="a100")
ap.add_argument("--out", default="out_r7d")
ap.add_argument("--max-q-sv", type=int, default=30, help="largest q for the state-vector methods (memory)")
ap.add_argument("--max-mem-mb", type=int, default=90000)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def parse_qs(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out += list(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


import cupy as cp                                      # noqa: E402
import opt_einsum as oe                                # noqa: E402
import qiskit                                          # noqa: E402
import qiskit_aer                                      # noqa: E402
from cuquantum import CircuitToEinsum, Network, NetworkOptions   # noqa: E402
from qiskit import QuantumCircuit, transpile           # noqa: E402,F401
from qiskit.circuit import ParameterVector             # noqa: E402,F401
from qiskit_aer import AerSimulator                    # noqa: E402

src = open(os.path.expanduser("~/orcd/pool/code/quantum/cutn-qsvm/benchmark/banchmark_qsvm_tnsm-mpi_mgpu.py")).read()
exec(src[src.index("def make_bsp"):src.index("def renew_operand")])      # verbatim author functions: make_bsp, build_qsvm_qc

NT = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
cpu_model = subprocess.run("lscpu | grep 'Model name' | head -1", shell=True, capture_output=True, text=True).stdout.split(":", 1)[-1].strip()
gpu_name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
host = os.uname().nodename
OUT = f"{a.out}/results.jsonl"
done = set()
if os.path.exists(OUT):
    for l in open(OUT):
        r = json.loads(l)
        done.add((r["tag"], r["method"], r["q"], r["pair"]))
meta = dict(tag=a.tag, host=host, gpu=gpu_name, cpu=cpu_model, threads=NT, qiskit=qiskit.__version__, aer=qiskit_aer.__version__, cupy=cp.__version__, opt_einsum=oe.__version__)


def sync():
    cp.cuda.Device().synchronize()


def med(x):
    return float(statistics.median(x))


def reps_for(q, big=1):
    return 5 if q <= 20 else (3 if q <= 26 else big)


def to_float(r):
    r = r.get() if hasattr(r, "get") else r
    return float(abs(complex(np.asarray(r).reshape(()))) ** 2)


def run_tn_cutn(circ, q, params):
    t0 = time.time()
    conv = CircuitToEinsum(circ, dtype="complex128", backend="cupy")
    exp, oper = conv.amplitude("0" * q)
    sync()
    t_exp = time.time() - t0
    t0 = time.time()
    net = Network(exp, *oper, options=NetworkOptions(blocking="auto", device_id=0))
    net.contract_path()
    net.autotune(iterations=20)
    sync()
    t_path = time.time() - t0
    ts = []
    with net as tn:
        for _ in range(reps_for(q, 3)):
            t0 = time.time()
            r = tn.contract()
            sync()
            ts.append(time.time() - t0)
    return to_float(r), dict(exp_s=t_exp, path_s=t_path, contract_s=med(ts))


def run_oe(circ, q, params, backend):
    t0 = time.time()
    conv = CircuitToEinsum(circ, dtype="complex128", backend=backend)
    exp, oper = conv.amplitude("0" * q)
    if backend == "cupy":
        sync()
    t_exp = time.time() - t0
    t0 = time.time()
    path, _ = oe.contract_path(exp, *oper)
    t_path = time.time() - t0
    ts = []
    for _ in range(reps_for(q, 3)):
        t0 = time.time()
        r = oe.contract(exp, *oper, optimize=path)
        if backend == "cupy":
            sync()
        ts.append(time.time() - t0)
    return to_float(r), dict(exp_s=t_exp, path_s=t_path, contract_s=med(ts))


def run_aer(circ, q, params, device):
    sim = AerSimulator(method="statevector", device=device, precision="double", max_parallel_threads=NT, max_memory_mb=a.max_mem_mb)
    qc = circ.copy()
    qc.save_statevector()
    t0 = time.time()
    tq = transpile(qc, sim)
    t_tr = time.time() - t0
    ts = []
    for _ in range(reps_for(q, 1)):
        t0 = time.time()
        res = sim.run(tq).result()
        if not res.success:
            raise RuntimeError(f"aer failed: {res.status}")
        amp = abs(res.get_statevector()[0]) ** 2          # their script: the whole state is returned, then element 0 is read
        ts.append(time.time() - t0)
        del res
    return float(amp), dict(transpile_s=t_tr, run_s=med(ts))


def sv_state(q, p):
    """|psi(p)> = U(p)|0> for the authors' circuit: H on all, RZ(p_k) then RY(p_k) on each qubit (a product state), CX(k, k+1) for k = 0..q-2, RZ(p_k) on each qubit (qubit 0 = most significant bit of the index).
    The chain of CX gates is the Gray-code permutation of the basis, new[j] = old[j ^ (j >> 1)], so the state is built from the product state by one gather instead of q sweeps
    (the first version, gate by gate, took 4.5 s at q = 20 in the smoke test; this one reproduces the entries of Aer and of the tensor network to 4e-16)."""
    s = cp.ones(1, dtype=cp.complex128)
    for k in range(q):
        h = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2)
        z = np.diag([np.exp(-0.5j * p[k]), np.exp(0.5j * p[k])])
        y = np.array([[np.cos(p[k] / 2), -np.sin(p[k] / 2)], [np.sin(p[k] / 2), np.cos(p[k] / 2)]])
        s = (s[:, None] * cp.asarray(y @ z @ h)[None, :]).reshape(-1)          # outer product by broadcasting (cp.kron was ~4 microseconds per element: 842 s per state at q = 27)
    idx = cp.arange(2 ** q, dtype=cp.int32 if q <= 30 else cp.int64)
    idx ^= idx >> 1
    new = s[idx]
    del s, idx
    ph = cp.ones(1, dtype=cp.complex128)
    for k in range(q):
        ph = (ph[:, None] * cp.asarray(np.array([np.exp(-0.5j * p[k]), np.exp(0.5j * p[k])]))[None, :]).reshape(-1)
    new *= ph
    del ph
    return new


def run_sv_cupy(circ, q, params):
    x, y = params
    sv_state(min(q, 6), np.zeros(min(q, 6)))              # warm-up of the cupy kernels at small size
    sync()
    ts_state, ts_ov = [], []
    pool = cp.get_default_memory_pool()
    sy = None
    for _ in range(3 if q <= 26 else 1):
        sy = None
        pool.free_all_blocks()                              # outside the timing: keeps the pool from holding fragments of the previous state
        t0 = time.time()
        sy = sv_state(q, y)
        sync()
        ts_state.append(time.time() - t0)
    sx = sv_state(q, x)
    sync()
    for _ in range(5 if q <= 26 else 3):
        t0 = time.time()
        ov = cp.vdot(sx, sy)
        sync()
        ts_ov.append(time.time() - t0)
    amp = float(abs(complex(ov.get())) ** 2)
    del sx, sy
    cp.get_default_memory_pool().free_all_blocks()
    return amp, dict(state_s=med(ts_state), overlap_s=med(ts_ov), state_bytes=16 * 2 ** q)


METHODS = a.methods.split(",")
RUN = {"tn_cutn": run_tn_cutn, "oe_gpu": lambda c, q, p: run_oe(c, q, p, "cupy"), "oe_cpu": lambda c, q, p: run_oe(c, q, p, "numpy"),
       "aer_cpu": lambda c, q, p: run_aer(c, q, p, "CPU"), "aer_gpu": lambda c, q, p: run_aer(c, q, p, "GPU"), "sv_cupy": run_sv_cupy}
SV_METHODS = {"aer_cpu", "aer_gpu", "sv_cupy"}
dead = set()
warm = set()
for q in parse_qs(a.qs):
    rng = np.random.default_rng(1000 + q)
    pairs = {"a": rng.uniform(-1, 1, size=(2, q))}
    if q <= 20:
        pairs["b"] = 0.25 * rng.uniform(-1, 1, size=(2, q))
    for pair, (x, y) in pairs.items():
        circ = build_qsvm_qc(make_bsp(q), q, y, x)
        for m in METHODS:
            if m in dead or (m in SV_METHODS and q > a.max_q_sv) or (a.tag, m, q, pair) in done:
                continue
            if m not in warm:                              # warm-up (library start, CUDA context, kernels), never timed
                try:
                    wq = 4
                    wx, wy = np.zeros(wq) + 0.1, np.zeros(wq) + 0.2
                    RUN[m](build_qsvm_qc(make_bsp(wq), wq, wy, wx), wq, (wx, wy))
                except Exception as e:                      # noqa: BLE001
                    print(f"warm-up of {m} failed: {type(e).__name__}: {e}", flush=True)
                warm.add(m)
            rec = dict(**meta, method=m, q=q, pair=pair)
            t0 = time.time()
            try:
                entry, T = RUN[m](circ, q, (x, y))
                rec.update(status="ok", entry=entry, **{k: round(v, 6) if isinstance(v, float) else v for k, v in T.items()})
            except Exception as e:                          # noqa: BLE001  (out of memory, backend failure): recorded, the method stops at larger q
                rec.update(status=f"{type(e).__name__}: {str(e)[:200]}")
                dead.add(m)
            rec["wall_s"] = round(time.time() - t0, 3)
            open(OUT, "a").write(json.dumps(rec) + "\n")
            print(json.dumps({k: rec[k] for k in rec if k in ("method", "q", "pair", "status", "entry", "contract_s", "run_s", "transpile_s", "state_s", "overlap_s", "wall_s")}), flush=True)
print("done", time.strftime("%c"), flush=True)
