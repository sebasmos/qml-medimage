"""Timing of the GPU path at the sizes of the planned runs (random angles, no data)."""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cupy as cp
import mps_general as M

print('GPU:', cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), '| free MB', cp.cuda.runtime.memGetInfo()[0] // 2 ** 20, flush=True)
rng = np.random.RandomState(0)
S = 2134
for n in (64, 256):
    A = rng.uniform(-1, 1, size=(S, n)) * 0.5
    for name, circ, reps, chi in [('zz_r2', 'zz', 2, 4), ('hwe_r2', 'hwe', 2, 8)]:
        cp.cuda.Stream.null.synchronize(); t0 = time.time()
        T, disc = M.build(A, circ, reps, chi, use_gpu=True)
        cp.cuda.Stream.null.synchronize(); tb = time.time() - t0
        t0 = time.time(); b = M.bloch(T, cp); cp.cuda.Stream.null.synchronize(); tp = time.time() - t0
        rb = 128 if chi == 8 else 256
        t0 = time.time(); K = M.fidelity_gram([t[:rb] for t in T], [t[:rb * 2] for t in T], rb, rb); cp.cuda.Stream.null.synchronize(); tk = time.time() - t0
        pairs_block = rb * rb * 2
        full_pairs = 1896 * 1896 + 238 * 1896
        print(f'n={n} {name} chi={chi}: build {tb:.1f}s (discarded {disc:.1e}), bloch {tp:.1f}s, fidelity block of {pairs_block} pairs {tk:.2f}s -> full Gram estimate {tk / pairs_block * full_pairs / 60:.1f} min | mem used MB {(cp.cuda.runtime.memGetInfo()[1] - cp.cuda.runtime.memGetInfo()[0]) // 2 ** 20}', flush=True)
        del T, b, K; cp.get_default_memory_pool().free_all_blocks()
