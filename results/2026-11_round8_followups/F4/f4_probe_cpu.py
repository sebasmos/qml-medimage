#!/usr/bin/env python
"""F4 Amendment 3a: the timing probe of f4_run_v3.py run without a GPU.  f4_run_v3.py is imported unchanged; only the two Gram calls are replaced by their CPU
forms (quantum: qml_exact.kernels.mps_kernel, the numpy original of the Triton kernel, same closed form; RBF: the same torch code with device cpu) and the output
goes to probe_cpu/probe_timing_v3.json.  The probe writes seconds and solver iterations only, so no result of F4 is computed with these CPU kernels.
  python f4_probe_cpu.py"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import f4_run_v3 as V
from qml_exact.kernels import mps_kernel

_rbf = V.L.gpu_rbf
V.L.gpu_rbf = lambda Fa, Fb, gamma, device="cpu": _rbf(Fa, Fb, gamma, device="cpu")
V.R.Prep.gram_q = lambda self, bw, mode, Fa, Fb, unit_diag: mps_kernel(np.asarray(Fa, float) * self.beta(bw, mode), np.asarray(Fb, float) * self.beta(bw, mode),
                                                                       workers=V.NPROC, round8=False, unit_diag=unit_diag)
V.HERE = os.path.join(HERE, "probe_cpu"); os.makedirs(V.HERE, exist_ok=True)
V.selftest(); V.probe()
