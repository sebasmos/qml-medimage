"""R7: MPI scaling of the Chen et al. cuTensorNet QSVM kernel. Their functions are exec-ed verbatim from
cutn-qsvm/benchmark/banchmark_qsvm_tnsm-mpi_mgpu.py (make_bsp .. get_kernel_matrix); only the driver differs
(synthetic data instead of zeros, no fetch_openml, no qubit sweep, saves kernel + timings).
Usage: mpirun -np R python bench_mpi.py --n 400 --q 64 --tag x
"""
import argparse, json, time, re, os
import numpy as np
from itertools import combinations, chain
from qiskit.circuit.library import PauliFeatureMap
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from cuquantum import *
import cupy as cp
from cupy.cuda.runtime import getDeviceCount
from mpi4py import MPI

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=400); ap.add_argument("--q", type=int, default=64)
ap.add_argument("--tag", default="run"); ap.add_argument("--autotune", type=int, default=20)
ap.add_argument("--out", default="out")
ap.add_argument("--scale", type=float, default=1.0, help="angles uniform in [-scale, scale] (default 1, as in all earlier runs); R7e uses 0.05 so that the kernel entries are not all zero at 128 qubits")
a = ap.parse_args()

comm_mpi = MPI.COMM_WORLD
rank, size = comm_mpi.Get_rank(), comm_mpi.Get_size()
device_id = rank % getDeviceCount()
cp.cuda.Device(device_id).use()
root = 0
src = open(os.path.expanduser("~/orcd/pool/code/quantum/cutn-qsvm/benchmark/banchmark_qsvm_tnsm-mpi_mgpu.py")).read()
seg = src[src.index("def make_bsp"):src.index("def run_tnsm")]
exec(seg)  # verbatim author functions

def bar(): comm_mpi.Barrier()

def run(data, n_dim):
    T = {}
    bar(); t_all = time.time(); t0 = time.time()
    lst = list(combinations(range(1, len(data) + 1), 2))
    part = data_partition(lst, size, rank)
    bsp_qc = make_bsp(n_dim)
    circuit = build_qsvm_qc(bsp_qc, n_dim, data[0], data[0])
    converter = CircuitToEinsum(circuit, dtype="complex128", backend="cupy")
    exp, oper = converter.amplitude(str(0).zfill(n_dim))
    T["exp"] = time.time() - t0
    bar(); t0 = time.time()
    oper_train = data_to_operand(n_dim, oper, data, data, part)
    cp.cuda.Device().synchronize(); T["operand"] = time.time() - t0
    bar(); t0 = time.time()
    network = Network(exp, *oper, options=NetworkOptions(blocking="auto", device_id=device_id))
    network.contract_path(); network.autotune(iterations=a.autotune)
    T["path"] = time.time() - t0
    bar(); t0 = time.time()
    amp_list = operand_to_amp(oper_train, network)
    amp = cp.array(amp_list[:len(oper_train)])
    cp.cuda.Device().synchronize(); T["contract"] = time.time() - t0
    t0 = time.time()
    gathered = comm_mpi.gather(amp, root=0)
    T["gather"] = time.time() - t0
    bar(); T["total"] = time.time() - t_all
    allT = comm_mpi.gather(T, root=0)
    if rank == root:
        K = get_kernel_matrix(data, data, gathered, lst, "train")
        np.save(f"{a.out}/K_{a.tag}.npy", K)
        np.save(f"{a.out}/amp_{a.tag}.npy", cp.asnumpy(cp.concatenate([cp.asarray(g) for g in gathered])))      # unrounded amplitudes (added 4 Nov for R7e)
        mx = {k: max(t[k] for t in allT) for k in T}
        res = dict(tag=a.tag, q=n_dim, n=len(data), pairs=len(lst), ranks=size, host=MPI.Get_processor_name(),
                   gpu=cp.cuda.runtime.getDeviceProperties(device_id)["name"].decode(), **{k + "_s": round(v, 3) for k, v in mx.items()},
                   per_rank_pairs=[len(data_partition(lst, size, r)) for r in range(size)], scale=a.scale, offdiag_share_ge_1e3=float(np.mean(K[np.triu_indices(len(K), 1)] >= 1e-3)))
        print("RESULT " + json.dumps(res), flush=True)
        open(f"{a.out}/results.jsonl", "a").write(json.dumps(res) + "\n")

rng = np.random.default_rng(0)
data = rng.uniform(-1, 1, size=(a.n, a.q)) * a.scale
print(f"rank {rank}/{size} dev {device_id} on {MPI.Get_processor_name()}", flush=True)
run(data, a.q)
