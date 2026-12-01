#!/usr/bin/env python3
"""R5b part A: ONE RANK of the authors' cuTensorNet kernel (cutn-qsvm, benchmark/banchmark_qsvm_tnsm-mpi_mgpu.py) on real MNIST features, run without MPI as its own one-GPU job
(no job can hold six GPUs). Their functions (make_bsp, build_qsvm_qc, renew_operand, data_partition, data_to_operand, get_kernel_matrix) are exec-ed verbatim from the released script;
`operand_to_amp` is replaced by an equivalent loop (reset_operands, contract, abs()**2) that keeps the network alive between checkpoints. Nothing else differs.
The rank takes its contiguous chunk (data_partition) of (1) the training pairs combinations(1..n_train, 2) and (2) the validation-by-training pairs product(1..n_val, 1..n_train),
in chunks of CH pairs with a checkpoint per chunk (the job may be preempted and is restarted: finished chunks are skipped).
Usage: python nv_rank.py --feat nv_feat_q128.npz --q 128 --size 6 --rank 3 --tag nv --out out_nv"""
import argparse
import json
import os
import time
from itertools import combinations, product

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from cuquantum import *            # noqa: F401,F403  (CircuitToEinsum, Network, NetworkOptions, as in the authors' script)
import cupy as cp

ap = argparse.ArgumentParser()
ap.add_argument('--feat', required=True)
ap.add_argument('--q', type=int, required=True)
ap.add_argument('--size', type=int, default=6)
ap.add_argument('--rank', type=int, default=0)
ap.add_argument('--tag', default='nv')
ap.add_argument('--out', default='out_nv')
ap.add_argument('--ch', type=int, default=4000)
ap.add_argument('--autotune', type=int, default=20)
a = ap.parse_args()
os.makedirs(f'{a.out}/chunks', exist_ok=True)
rank, size, q, CH = a.rank, a.size, a.q, a.ch
device_id = 0
cp.cuda.Device(device_id).use()
src = open(os.path.expanduser('~/orcd/pool/code/quantum/cutn-qsvm/benchmark/banchmark_qsvm_tnsm-mpi_mgpu.py')).read()
exec(src[src.index('def make_bsp'):src.index('def run_tnsm')])       # verbatim: make_bsp ... get_kernel_matrix

z = np.load(a.feat)
A, B = z['a'], z['b']
nt, nv = len(A), len(B)
assert A.shape[1] == q and B.shape[1] == q
list_tr = list(combinations(range(1, nt + 1), 2))
list_va = list(product(range(1, nv + 1), range(1, nt + 1)))            # (validation index, training index)
part = {'tr': data_partition(list_tr, size, rank), 'va': data_partition(list_va, size, rank)}
data = {'tr': (A, A), 'va': (B, A)}
print(f'rank {rank}/{size} on {os.uname().nodename}, q={q}, n_train={nt}, n_val={nv}, pairs: train {len(list_tr)} (this rank {len(part["tr"])}), validation {len(list_va)} (this rank {len(part["va"])})', flush=True)

T = {}
t0 = time.time()
circuit = build_qsvm_qc(make_bsp(q), q, A[0], A[0])
converter = CircuitToEinsum(circuit, dtype='complex128', backend='cupy')
exp, oper = converter.amplitude(str(0).zfill(q))
T['exp'] = time.time() - t0
t0 = time.time()
network = Network(exp, *oper, options=NetworkOptions(blocking='auto', device_id=device_id))
network.contract_path()
network.autotune(iterations=a.autotune)
T['path'] = time.time() - t0

T['contract'] = 0.0
T['operand'] = 0.0
for name in ('tr', 'va'):
    plist = part[name]
    d1, d2 = data[name]
    for ci, c0 in enumerate(range(0, len(plist), CH)):
        f = f'{a.out}/chunks/{a.tag}_q{q}_nt{nt}_nv{nv}_{name}_r{rank}of{size}_c{ci:04d}.npy'
        if os.path.exists(f):
            continue
        t0 = time.time()
        ops = data_to_operand(q, oper, d1, d2, plist[c0:c0 + CH])
        T['operand'] += time.time() - t0
        t0 = time.time()
        amps = []
        for o in ops:
            network.reset_operands(*o)
            amps.append(float(abs(network.contract()) ** 2))
        cp.cuda.Device().synchronize()
        T['contract'] += time.time() - t0
        np.save(f, np.array(amps))
        print(f'  {name} chunk {ci} ({len(amps)} pairs) done, {T["contract"]:.0f} s contracting so far', flush=True)
        del ops
network.free()
res = dict(tag=a.tag, q=q, n_train=nt, n_val=nv, size=size, rank=rank, pairs_tr=len(part['tr']), pairs_va=len(part['va']), host=os.uname().nodename,
           gpu=cp.cuda.runtime.getDeviceProperties(device_id)['name'].decode(), **{k + '_s': round(v, 2) for k, v in T.items()})
print('RESULT ' + json.dumps(res), flush=True)
open(f'{a.out}/results_nv.jsonl', 'a').write(json.dumps(res) + '\n')
