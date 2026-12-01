"""R7 extension to 6 GPUs: ONE RANK of the split of bench_mpi.py, run without MPI as its own single-GPU process.

Why: no single job can hold 6 GPUs under the per-user limits (4 in mit_preemptable, 2 in mit_normal_gpu), so a 6-rank MPI job cannot be allocated. The scheme of Chen et al. has no communication before the
final gather: every rank takes a contiguous chunk of the N(N-1)/2 upper-triangle pairs (their `data_partition`, exec-ed verbatim), builds the same tensor network, autotunes it and contracts its own pairs. The work of rank r of S
is therefore identical in an MPI run and here. Each process writes its amplitudes and its phase timings; merge_split.py rebuilds the kernel exactly as their `get_kernel_matrix` does after the gather and compares it with the 1-GPU kernel
of the MPI run. What is NOT exercised beyond 4 ranks is the MPI gather itself (small: see the gather time of the 4-GPU run).
Synthetic data only (seeded uniform in [-1, 1], as in bench_mpi.py); no patient data.
Usage: python bench_split.py --n 400 --q 64 --size 6 --rank 3 --tag split --out out_split
"""
import argparse
import json
import os
import time
from itertools import combinations, chain

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from cuquantum import *            # noqa: F401,F403  (CircuitToEinsum, Network, NetworkOptions, as in bench_mpi.py)
import cupy as cp

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=400)
ap.add_argument("--q", type=int, default=64)
ap.add_argument("--size", type=int, default=6)
ap.add_argument("--rank", type=int, default=0)
ap.add_argument("--tag", default="split")
ap.add_argument("--autotune", type=int, default=20)
ap.add_argument("--out", default="out_split")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rank, size = a.rank, a.size
device_id = 0                                          # the one GPU of the job
cp.cuda.Device(device_id).use()
src = open(os.path.expanduser("~/orcd/pool/code/quantum/cutn-qsvm/benchmark/banchmark_qsvm_tnsm-mpi_mgpu.py")).read()
seg = src[src.index("def make_bsp"):src.index("def run_tnsm")]
exec(seg)                                              # verbatim author functions (make_bsp, build_qsvm_qc, renew_operand, data_partition, data_to_operand, operand_to_amp, get_kernel_matrix)

rng = np.random.default_rng(0)
data = rng.uniform(-1, 1, size=(a.n, a.q))
print(f"rank {rank}/{size} on {os.uname().nodename}", flush=True)
T = {}
t_all = time.time()
t0 = time.time()
lst = list(combinations(range(1, len(data) + 1), 2))
part = data_partition(lst, size, rank)
bsp_qc = make_bsp(a.q)
circuit = build_qsvm_qc(bsp_qc, a.q, data[0], data[0])
converter = CircuitToEinsum(circuit, dtype="complex128", backend="cupy")
exp, oper = converter.amplitude(str(0).zfill(a.q))
T["exp"] = time.time() - t0
t0 = time.time()
oper_train = data_to_operand(a.q, oper, data, data, part)
cp.cuda.Device().synchronize()
T["operand"] = time.time() - t0
t0 = time.time()
network = Network(exp, *oper, options=NetworkOptions(blocking="auto", device_id=device_id))
network.contract_path()
network.autotune(iterations=a.autotune)
T["path"] = time.time() - t0
t0 = time.time()
amp_list = operand_to_amp(oper_train, network)
amp = cp.array(amp_list[:len(oper_train)])
cp.cuda.Device().synchronize()
T["contract"] = time.time() - t0
T["total"] = time.time() - t_all
np.save(f"{a.out}/amp_{a.tag}_q{a.q}_n{a.n}_r{rank}of{size}.npy", cp.asnumpy(amp))      # q and n are in the name: the first version used amp_<tag>_r<rank>of<size>.npy and the 128-qubit ranks overwrote parts of the 64-qubit run
res = dict(tag=a.tag, q=a.q, n=a.n, pairs=len(lst), size=size, rank=rank, pairs_rank=len(part), host=os.uname().nodename,
           gpu=cp.cuda.runtime.getDeviceProperties(device_id)["name"].decode(), **{k + "_s": round(v, 3) for k, v in T.items()})
print("RESULT " + json.dumps(res), flush=True)
open(f"{a.out}/results_split.jsonl", "a").write(json.dumps(res) + "\n")
