# Cosine and centred normalisation take the training reference for rectangular kernels or raise; the
# map of the paper is available as convention="qiskit_linear"; the module imports without cuquantum and cupy.
import os
os.environ["CUQUANTUM_LOG_LEVEL"] = "OFF"
import time
import warnings
from itertools import  chain

import numpy as np

# GPU stack of the cuTensorNet path.  Optional since 14 Nov 2026: on a machine without cuquantum and
# cupy this module still imports, the circuit builders and the kernel helpers work, and the functions
# that build GPU operands or contract on a GPU raise ImportError when they are called.
try:
    from cuquantum import *
    import cupy as cp
    HAS_GPU_STACK = True
    _GPU_IMPORT_ERROR = None
except ImportError as _gpu_import_error:
    cp = None
    HAS_GPU_STACK = False
    _GPU_IMPORT_ERROR = _gpu_import_error
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

from functools import cache


def _require_gpu_stack(name):
    """Raise a clear ImportError when a GPU function is called without cuquantum and cupy."""
    if not HAS_GPU_STACK:
        raise ImportError(
            "qve.core.%s needs cuquantum and cupy (GPU tensor-network path), which could not be imported: %s. "
            "The circuit builders and the kernel helpers of qve.core work without them; the exact CPU "
            "kernels are in qml_exact." % (name, _GPU_IMPORT_ERROR))


def make_bsp(n_dim):
    """Creates a basic quantum circuit for feature mapping."""
    param = ParameterVector("p", n_dim)
    bsp_qc = QuantumCircuit(n_dim)
    bsp_qc.h(list(range(n_dim)))
    for q in range(n_dim):
        bsp_qc.rz(param.params[q], [q])
        bsp_qc.ry(param.params[q], [q])
    for i in range(n_dim - 1):
        bsp_qc.cx(i, i + 1)
    for q in range(n_dim):
        bsp_qc.rz(param.params[q], [q])
    return bsp_qc


def make_bsp_reps(n_dim, reps: int = 2):
    """BSP circuit with data re-uploading (Pérez-Salinas 2020).

    Stacks the BSP block `reps` times using the same ParameterVector.
    Each repetition re-encodes the data: H → Rz+Ry → CNOT chain → Rz.
    Uses the assign_parameters kernel path (like ZZ), not renew_operand.
    """
    param = ParameterVector("p", n_dim)
    qc = QuantumCircuit(n_dim)
    for _ in range(reps):
        qc.h(list(range(n_dim)))
        for q in range(n_dim):
            qc.rz(param.params[q], q)
            qc.ry(param.params[q], q)
        for i in range(n_dim - 1):
            qc.cx(i, i + 1)
        for q in range(n_dim):
            qc.rz(param.params[q], q)
    return qc


def make_bsp_3dof(n_dim):
    """Creates a 3-DOF quantum circuit: each qubit gets 3 distinct angles (Rz, Ry, Rz).
    Requires 3*n_dim input features. params layout: [rz0..rz_{n-1}, ry0..ry_{n-1}, rz2_0..rz2_{n-1}]
    """
    param = ParameterVector("p", 3 * n_dim)
    bsp_qc = QuantumCircuit(n_dim)
    bsp_qc.h(list(range(n_dim)))
    for q in range(n_dim):
        bsp_qc.rz(param.params[q], [q])           # first Rz: param[q]
        bsp_qc.ry(param.params[q + n_dim], [q])   # Ry: param[q + n_dim]
    for i in range(n_dim - 1):
        bsp_qc.cx(i, i + 1)
    for q in range(n_dim):
        bsp_qc.rz(param.params[q + 2 * n_dim], [q])  # second Rz: param[q + 2*n_dim]
    return bsp_qc

ZZ_CONVENTIONS = ("legacy", "qiskit_linear")


def make_zz_featuremap(n_dim: int, reps: int = 1, convention: str = None):
    """ZZ feature map (Havlicek et al. 2019) in one of two conventions that give DIFFERENT kernels.

    convention="legacy": what this function built until 14 Nov 2026, and what it still builds when
    `convention` is left out (then with a FutureWarning).  Per repetition:
      1. H on all qubits
      2. Rz(x_i) on each qubit i
      3. For EVERY pair (i < j): CNOT(i,j), Rz((pi - x_i)(pi - x_j)) on j, CNOT(i,j)
    As a unitary: exp(-i/2 [sum_i x_i Z_i + sum_{i<j} (pi - x_i)(pi - x_j) Z_i Z_j]) H^n, that is all
    pairs and HALF the rotation angles of Qiskit's ZZFeatureMap.  It is the map selected by
    `--circuit zz`.  No result of the paper uses it.

    convention="qiskit_linear": the ZZ map of the paper and of qml_exact.kernels.Sim.zz_featuremap,
    Qiskit's ZZFeatureMap(n, reps, entanglement="linear") with its default data map.  Per repetition:
      1. H on all qubits
      2. P(2 x_i) on each qubit i
      3. For NEIGHBOURING pairs (i, i+1): CNOT(i,i+1), P(2 (pi - x_i)(pi - x_{i+1})) on i+1, CNOT(i,i+1)

    Both use ParameterVector("p", n_dim), the same number of parameters as make_bsp (PCA input
    dimension = n_dim), and both go through the assign_parameters kernel path
    (compute_zz_kernel_entries).  tests/test_zz_conventions.py pins each convention.
    """
    if convention is None:
        warnings.warn(
            "make_zz_featuremap without `convention` builds the legacy map (all pairs, Rz with half the "
            "angles of Qiskit's ZZFeatureMap). That is not the ZZ map of the paper. Pass convention='legacy' "
            "to keep it without this warning, or convention='qiskit_linear' for Qiskit's ZZFeatureMap with "
            "linear entanglement (qml_exact.kernels.Sim.zz_featuremap).", FutureWarning, stacklevel=2)
        convention = "legacy"
    if convention not in ZZ_CONVENTIONS:
        raise ValueError("convention must be one of %s, got %r" % (ZZ_CONVENTIONS, convention))

    params = ParameterVector("p", n_dim)
    qc = QuantumCircuit(n_dim)

    if convention == "qiskit_linear":
        for rep in range(reps):
            for q in range(n_dim):
                qc.h(q)
            for q in range(n_dim):
                qc.p(2.0 * params[q], q)
            for i in range(n_dim - 1):
                qc.cx(i, i + 1)
                qc.p(2.0 * (np.pi - params[i]) * (np.pi - params[i + 1]), i + 1)
                qc.cx(i, i + 1)
        return qc

    for rep in range(reps):
        # Layer 1: Hadamard on all qubits
        for q in range(n_dim):
            qc.h(q)
        # Layer 2: Single-qubit Rz rotations
        for q in range(n_dim):
            qc.rz(params[q], q)
        # Layer 3: Pairwise ZZ interactions
        for i in range(n_dim):
            for j in range(i + 1, n_dim):
                qc.cx(i, j)
                qc.rz((np.pi - params[i]) * (np.pi - params[j]), j)
                qc.cx(i, j)

    return qc


def compute_zz_kernel_entries(zz_qc, n_dim, pairs, data1, data2, device_id=0):
    """Compute quantum kernel entries for ZZFeatureMap using assign_parameters.

    This function uses Qiskit's assign_parameters to bind values before passing
    to cuTensorNet, bypassing the renew_operand optimisation (which is tied to
    the BSP gate-tensor offsets).  Correctness is guaranteed; throughput is
    lower than the renew_operand path.

    Args:
        zz_qc:     Unbound ZZFeatureMap QuantumCircuit (from make_zz_featuremap).
        n_dim:     Number of qubits.
        pairs:     List of (i1, i2) 1-based index pairs to evaluate.
        data1:     Array of shape (N, n_dim): first dataset (1-indexed by i1).
        data2:     Array of shape (M, n_dim): second dataset (1-indexed by i2).
        device_id: CUDA device id.

    Returns:
        List of float amplitudes |<0|U†(x2) U(x1)|0>|² for each pair.
    """
    _require_gpu_stack("compute_zz_kernel_entries")
    options = NetworkOptions(blocking="auto", device_id=device_id)
    a = str(0).zfill(n_dim)
    results = []
    for i1, i2 in pairs:
        y_val = tuple(float(v) for v in data1[i1 - 1])
        x_val = tuple(float(v) for v in data2[i2 - 1])
        kernel_qc = build_qsvm_qc(zz_qc, n_dim, y_val, x_val)
        converter = CircuitToEinsum(kernel_qc, dtype='complex128', backend='cupy')
        exp, oper = converter.amplitude(a)
        with Network(exp, *oper, options=options) as tn:
            tn.contract_path()
            amp = abs(tn.contract()) ** 2
        results.append(amp)
    return results


def build_qsvm_qc(bsp_qc, n_dim, y_t, x_t):
    """Builds a quantum circuit for the quantum SVM kernel."""
    qc_1 = bsp_qc.assign_parameters(y_t).to_gate()
    qc_2 = bsp_qc.assign_parameters(x_t).inverse().to_gate()
    kernel_qc = QuantumCircuit(n_dim)
    kernel_qc.append(qc_1, list(range(n_dim)))
    kernel_qc.append(qc_2, list(range(n_dim)))
    return kernel_qc

# Angle caches (sin_cos, get_from_d1, get_from_d2).  They are keyed by the angle value.  Inside one
# kernel every row of the data enters about N pairs, so each angle is asked for about N times and the
# caches are hit on nearly every call (tests/test_core_cpu_import.py measures it).  They are unbounded
# on purpose: a size limit below rows x qubits would evict angles that are still needed.  They grow by
# about rows x qubits entries per data set, so a process that loops over seeds or data sets should call
# clear_angle_caches() between them (the scripts with run_qsvm_splits do, since 14 Nov 2026).
# EDIT V2
@cache
def sin_cos(d):
    return np.sin(d), np.cos(d)

# EDIT V2
@cache
def get_from_d1(d1):
    half_d1 = d1 / 2
    z_g  = [[np.exp(-1j*half_d1), 0],[0, np.exp(1j*half_d1)]]
    s, c = sin_cos(half_d1)
    return s, c, z_g
# EDIT V2
@cache
def get_from_d2(d2):
    half_d2 = d2 / 2
    z_gd  = [[np.exp(1j*half_d2),0],[0,np.exp(-1j*half_d2)]]
    s, c = sin_cos(half_d2)
    return s, c, z_gd

def clear_angle_caches():
    """Empty the three angle caches.  Call between seeds or data sets; values are unaffected."""
    sin_cos.cache_clear()
    get_from_d1.cache_clear()
    get_from_d2.cache_clear()


def angle_cache_info():
    """functools cache statistics (hits, misses, currsize) of the three angle caches, by name."""
    return {f.__name__: f.cache_info() for f in (sin_cos, get_from_d1, get_from_d2)}


# EDIT V2: pre-computing parts..

def renew_operand(n_dim, oper_tmp, y_t, x_t):
    if not HAS_GPU_STACK:
        _require_gpu_stack("renew_operand")
    oper = oper_tmp.copy()
    n_zg, n_zy_g = [], []
    for d1 in y_t:
        s, c, z_g = get_from_d1(d1)
        n_zg.append(z_g)
        n_zy_g.extend([z_g, [[c, -s],[s, c]]])

    oper[n_dim*2:n_dim*4] = cp.array(n_zy_g)
    oper[n_dim*5-1:n_dim*6-1] = cp.array(n_zg)

    n_zgd, n_zy_gd = [], []
    for d2 in x_t[::-1]:
        s, c, z_gd = get_from_d2(d2)
        n_zgd.append(z_gd)
        n_zy_gd.extend([[[c, s],[-s, c]], z_gd])


    oper[n_dim*6-1:n_dim*7-1] = cp.array(n_zgd)
    oper[n_dim*8-2:n_dim*10-2] = cp.array(n_zy_gd)

    return oper


def renew_operand_3dof(n_dim, oper_tmp, y_t, x_t):
    """renew_operand variant for 3-DOF circuits (make_bsp_3dof).

    y_t and x_t have 3*n_dim values each:
      - first  Rz for qubit q: y_t[q]
      - Ry      for qubit q: y_t[q + n_dim]
      - second Rz for qubit q: y_t[q + 2*n_dim]
    Tensor slice offsets mirror renew_operand: only the angle values differ.
    """
    if not HAS_GPU_STACK:
        _require_gpu_stack("renew_operand_3dof")
    oper = oper_tmp.copy()
    n_zg, n_zy_g = [], []
    for q in range(n_dim):
        d1_rz = y_t[q]
        d1_ry = y_t[q + n_dim]
        s_rz, c_rz, z_g = get_from_d1(d1_rz)
        s_ry, c_ry, _   = get_from_d1(d1_ry)
        n_zg.append(z_g)
        n_zy_g.extend([z_g, [[c_ry, -s_ry], [s_ry, c_ry]]])

    oper[n_dim*2:n_dim*4] = cp.array(n_zy_g)
    oper[n_dim*5-1:n_dim*6-1] = cp.array(n_zg)

    n_zgd, n_zy_gd = [], []
    for q in range(n_dim - 1, -1, -1):
        d2_rz2 = x_t[q + 2 * n_dim]
        d2_ry  = x_t[q + n_dim]
        s_rz2, c_rz2, z_gd = get_from_d2(d2_rz2)
        s_ry2, c_ry2, _    = get_from_d2(d2_ry)
        n_zgd.append(z_gd)
        n_zy_gd.extend([[[c_ry2, s_ry2], [-s_ry2, c_ry2]], z_gd])

    oper[n_dim*6-1:n_dim*7-1] = cp.array(n_zgd)
    oper[n_dim*8-2:n_dim*10-2] = cp.array(n_zy_gd)

    return oper

def renew_operand_reps(n_dim, reps, oper_tmp, y_t, x_t):
    """Fast operand renewal for BSP reps>1 (data re-uploading) circuits.

    Generalises renew_operand() to arbitrary repetition depth. For reps=1
    the output is identical to renew_operand().

    Empirically verified layout for kernel circuit U_R(y) U†_R(x):
      - [0 : n]                  Initial state tensors (fixed, shape (2,))
      period = 5n-1  (each rep block: H(n) + Rz+Ry(2n) + CNOT(n-1) + Rz(n))
      base_fwd = n
      Forward rep i (0 .. R-1): s0 = n + i*period
        H(n)         [s0        : s0+n]         (fixed)
        Rz(y)+Ry(y)  [s0+n      : s0+3n]
        CX chain     [s0+3n     : s0+4n-1]      (fixed)
        Rz(y)        [s0+4n-1   : s0+5n-1]
      base_bwd = n + R*period
      Backward rep j (0 .. R-1): s0 = base_bwd + j*period
        Rz†(x)       [s0        : s0+n]
        CX† chain    [s0+n      : s0+2n-1]      (fixed)
        Ry†(x)+Rz†(x)[s0+2n-1  : s0+4n-1]
        H†(n)        [s0+4n-1   : s0+5n-1]      (fixed)
      - [n+2R*period : n+2R*period+n]  Final state tensors (fixed, shape (2,))

    Args:
        n_dim:    Number of qubits.
        reps:     Number of BSP repetitions (data re-uploading depth).
        oper_tmp: Template operand list from CircuitToEinsum on kernel circuit.
        y_t:      First data point (tuple of n_dim floats).
        x_t:      Second data point (tuple of n_dim floats).

    Returns:
        Updated copy of oper_tmp with parametric gate tensors patched.
    """
    if not HAS_GPU_STACK:
        _require_gpu_stack("renew_operand_reps")
    n = n_dim
    oper = oper_tmp.copy()
    period = 5 * n - 1          # gate slots per rep block (H+Rz+Ry+CNOT+Rz = 5n-1)
    base_fwd = n                # forward reps start after initial state tensors
    base_bwd = n + reps * period

    # Pre-compute forward gate matrices (same values for every rep)
    n_zy_g, n_zg = [], []
    for d1 in y_t:
        s, c, z_g = get_from_d1(d1)
        n_zg.append(z_g)
        n_zy_g.extend([z_g, [[c, -s], [s, c]]])
    arr_zy_g = cp.array(n_zy_g)
    arr_zg   = cp.array(n_zg)

    for i in range(reps):
        s0 = base_fwd + i * period
        # H at s0 : s0+n (fixed, skip)
        oper[s0 + n     : s0 + 3*n]   = arr_zy_g   # Rz(y)+Ry(y)
        # CNOT at s0+3n : s0+4n-1 (fixed, skip)
        oper[s0 + 4*n-1 : s0 + 5*n-1] = arr_zg     # Rz(y) second layer

    # Pre-compute backward gate matrices (same values for every backward rep)
    n_zgd, n_zy_gd = [], []
    for d2 in x_t[::-1]:
        s, c, z_gd = get_from_d2(d2)
        n_zgd.append(z_gd)
        n_zy_gd.extend([[[c, s], [-s, c]], z_gd])
    arr_zgd   = cp.array(n_zgd)
    arr_zy_gd = cp.array(n_zy_gd)

    for j in range(reps):
        s0 = base_bwd + j * period
        oper[s0        : s0 + n]       = arr_zgd    # Rz†(x)
        # CNOT† at s0+n : s0+2n-1 (fixed, skip)
        oper[s0 + 2*n-1 : s0 + 4*n-1] = arr_zy_gd  # Ry†(x)+Rz†(x)
        # H† at s0+4n-1 : s0+5n-1 (fixed, skip)

    return oper


def data_to_operand_reps(n_dim, reps, operand_tmp, data1, data2, indices_list):
    return [renew_operand_reps(n_dim, reps, operand_tmp, data1[i1-1], data2[i2-1])
            for i1, i2 in indices_list]


def data_partition(indices_list, size, rank):
    """
    Partitions a list of indices for distributed processing.
    """
    num_data = len(indices_list)
    chunk, extra = num_data // size, num_data % size
    data_begin = rank * chunk + min(rank, extra)
    data_end = num_data if rank == size - 1 else (rank + 1) * chunk + min(rank + 1, extra)
    return indices_list[data_begin:data_end]

# EDITED: reduced for-loop so its a comprenhension list 
def data_to_operand(n_dim,operand_tmp,data1,data2,indices_list):
    return [renew_operand(n_dim, operand_tmp, data1[i1-1], data2[i2-1]) for i1, i2 in indices_list]


def data_to_operand_3dof(n_dim, operand_tmp, data1, data2, indices_list):
    return [renew_operand_3dof(n_dim, operand_tmp, data1[i1-1], data2[i2-1]) for i1, i2 in indices_list]


# EDITED: removing the append so instead does direct mapping 
def operand_to_amp(opers, network):
    amp_tmp = [None]*len(opers)
    with network as tn:
        for i, op in enumerate(opers):
            tn.reset_operands(*op)
            amp_tmp[i] = abs(tn.contract()) ** 2
    return amp_tmp

def get_kernel_matrix(data1, data2, amp_data, indices_list, mode=None):
    """Builds the precomputed kernel matrix from amplitudes."""
    amp_m = list(chain.from_iterable(amp_data))
    kernel_matrix = np.zeros((len(data1), len(data2)))
    i = -1
    for i1, i2 in indices_list:
        i += 1
        kernel_matrix[i1 - 1][i2 - 1] = np.round(amp_m[i], 8)
    if mode == "train":
        kernel_matrix = kernel_matrix + kernel_matrix.T + np.diag(np.ones((len(data2))))
    return kernel_matrix


def normalize_kernel_trace(K, trace=None):
    """
    Trace normalization: K_norm = K / trace

    For a square training Gram K (n_train, n_train), trace defaults to np.trace(K) and the
    result has unit trace.  A rectangular test or validation kernel (n_test, n_train) has no
    trace of its own and MUST be divided by the same training trace, otherwise the SVC is
    fitted at one scale and scored at another: pass trace=np.trace(K_train_raw).

    History: from commit 1e3c163b (8 Feb 2026, "fix broadcasting error") until Nov 2026 this
    function returned rectangular matrices unchanged, so the pure-QSVM path of
    scripts/qsvm_cuda_embeddings_insurance.py scored K_test raw against a trace-normalised
    K_train (see results/2026-11_audit/ and results/2026-11_balanced_qsvm/ experiment A2).
    Since Nov 2026 it raises instead of skipping silently.

    Args:
        K: kernel matrix, square (n, n) or rectangular (m, n)
        trace: scale to divide by; None (default) is only allowed for square K and means
            np.trace(K)

    Raises:
        ValueError: if K is rectangular and trace is None
    """
    if trace is None:
        if K.ndim != 2 or K.shape[0] != K.shape[1]:
            raise ValueError("rectangular kernel needs the training trace: pass trace=np.trace(K_train)")
        trace = np.trace(K)
    if trace > 0:
        return K / trace
    return K


def normalize_kernel_frobenius(K, norm=None):
    """
    Frobenius normalization: K_norm = K / norm

    For a square training Gram, norm defaults to ||K||_F and the result has unit Frobenius
    norm.  A rectangular test or validation kernel must be divided by the TRAINING norm so
    both live on the same scale: pass norm=np.linalg.norm(K_train_raw, ord='fro').  Before
    Nov 2026 each matrix was divided by its own norm (same mismatch as normalize_kernel_trace,
    see results/2026-11_audit/).

    Args:
        K: kernel matrix, square (n, n) or rectangular (m, n)
        norm: scale to divide by; None (default) is only allowed for square K and means
            np.linalg.norm(K, ord='fro')

    Raises:
        ValueError: if K is rectangular and norm is None
    """
    if norm is None:
        if K.ndim != 2 or K.shape[0] != K.shape[1]:
            raise ValueError("rectangular kernel needs the training Frobenius norm: "
                             "pass norm=np.linalg.norm(K_train, ord='fro')")
        norm = np.linalg.norm(K, ord='fro')
    if norm > 0:
        return K / norm
    return K


def kernel_scale(K_train, normalize_method):
    """
    Scale of a square training kernel that its test / validation kernels must share.

    Returns np.trace(K_train) for "trace", ||K_train||_F for "frobenius", None otherwise
    (none carries no training scale; cosine and centered need more than one number, see
    normalize_kernel_cosine and normalize_kernel_centered).  Pass the result as
    trace= / norm= to normalize_kernel_trace / normalize_kernel_frobenius, or as
    classical_scale= / quantum_scale= to get_hybrid_kernel_matrix, for rectangular kernels.
    """
    if normalize_method == "trace":
        return np.trace(K_train)
    if normalize_method == "frobenius":
        return np.linalg.norm(K_train, ord='fro')
    return None


def normalize_kernel_centered(K, K_train=None):
    """
    Centring in feature space with the TRAINING mean (as sklearn.preprocessing.KernelCenterer).

    Square training Gram K (n, n) with K_train=None:  K_c = H K H,  H = I - 11^T / n.

    A rectangular test or validation kernel K (m, n) = k(test_i, train_j) has to lose the same
    feature-space mean, which needs the raw square training Gram:
        K_c = K - 1_m colmean(K_train)^T - rowmean(K) 1_n^T + mean(K_train)
    Pass K_train=<raw square training Gram>.  With K_train given, a square K is treated the same way
    (K = K_train gives H K H again); a test kernel that happens to be square must be passed with
    K_train as well.

    History: from 8 Feb 2026 until 14 Nov 2026 a rectangular K was returned unchanged, so a model
    fitted on the centred training kernel was scored on an uncentred test kernel (the fault class of
    normalize_kernel_trace, see results/2026-11_audit/).  No reported result used this method.  Since
    14 Nov 2026 the function raises instead of skipping silently.

    Raises:
        ValueError: if K is rectangular and K_train is None, or if the shapes do not match
    """
    K = np.asarray(K)
    if K_train is None:
        if K.ndim != 2 or K.shape[0] != K.shape[1]:
            raise ValueError("rectangular kernel needs the training kernel: "
                             "pass K_train=<raw square training Gram>")
        n = K.shape[0]
        H = np.eye(n) - np.ones((n, n)) / n
        K_centered = H @ K @ H
        return K_centered
    K_train = np.asarray(K_train)
    if K_train.ndim != 2 or K_train.shape[0] != K_train.shape[1]:
        raise ValueError("K_train must be the square training Gram")
    if K.ndim != 2 or K.shape[1] != K_train.shape[0]:
        raise ValueError("K must have one column per training row: K is %s, K_train is %s"
                         % (K.shape, K_train.shape))
    return K - K_train.mean(axis=0)[None, :] - K.mean(axis=1, keepdims=True) + K_train.mean()


def normalize_kernel_cosine(K, row_diag=None, col_diag=None):
    """
    Cosine normalization: K_norm[i,j] = K[i,j] / sqrt(k(x_i, x_i) * k(x_j, x_j))

    Also known as "normalized kernel" or "angular kernel".

    Square training Gram with row_diag = col_diag = None: the self-similarities are its diagonal,
    and the result has unit diagonal.

    A rectangular test or validation kernel K (m, n) = k(test_i, train_j) does not contain the
    self-similarities, so they must be passed:
        row_diag: k(test_i, test_i), length m
        col_diag: k(train_j, train_j), length n, that is np.diag(K_train_raw)
    For a kernel with unit self-similarity (the fidelity quantum kernel, the RBF kernel) both are
    vectors of ones and the normalisation is the identity; kernel_self_similarity(X, kernel) gives
    them for the linear and polynomial kernels of the hybrid scripts.

    History: from 8 Feb 2026 until 14 Nov 2026 a rectangular K was returned unchanged.  That is
    correct only for kernels with unit self-similarity; for a linear or polynomial kernel the model
    was fitted on a normalised training kernel and scored on a raw test kernel (the fault class of
    normalize_kernel_trace, see results/2026-11_audit/).  Since 14 Nov 2026 the function raises
    instead of skipping silently.

    Args:
        K: kernel matrix, square (n, n) or rectangular (m, n)
        row_diag, col_diag: self-similarities of the row and column points; both None is only
            allowed for a square training Gram

    Raises:
        ValueError: if K is rectangular and the self-similarities are missing, if only one of the
            two is given, or if the shapes do not match
    """
    K = np.asarray(K)
    if row_diag is None and col_diag is None:
        if K.ndim != 2 or K.shape[0] != K.shape[1]:
            raise ValueError("rectangular kernel needs the self-similarities: pass "
                             "row_diag=k(x_row, x_row) and col_diag=np.diag(K_train)")
        # Get diagonal elements
        diag = np.diag(K).reshape(-1, 1)

        # Compute normalization matrix: sqrt(K[i,i] * K[j,j])
        normalization = np.sqrt(diag @ diag.T)

        # Avoid division by zero
        normalization[normalization == 0] = 1

        return K / normalization

    if row_diag is None or col_diag is None:
        raise ValueError("pass both row_diag and col_diag (or neither, for a square training Gram)")
    row_diag = np.asarray(row_diag, dtype=float).reshape(-1)
    col_diag = np.asarray(col_diag, dtype=float).reshape(-1)
    if K.ndim != 2 or K.shape != (row_diag.size, col_diag.size):
        raise ValueError("K is %s but row_diag has %d and col_diag has %d entries"
                         % (K.shape, row_diag.size, col_diag.size))
    normalization = np.sqrt(np.outer(row_diag, col_diag))
    normalization[normalization == 0] = 1
    return K / normalization


def kernel_self_similarity(X, classical_kernel="rbf", degree=3, gamma=None, coef0=1.0):
    """
    k(x_i, x_i) for every row of X under the sklearn pairwise kernels of the hybrid scripts.

    "rbf": ones.  "linear": ||x_i||^2.  "poly": (gamma ||x_i||^2 + coef0)^degree with the sklearn
    defaults of polynomial_kernel(X, Y, degree=3), gamma = 1 / n_features and coef0 = 1.
    This is the row_diag that normalize_kernel_cosine needs for a test or validation kernel.
    """
    X = np.asarray(X, dtype=float)
    if classical_kernel == "rbf":
        return np.ones(X.shape[0])
    sq = np.einsum("ij,ij->i", X, X)
    if classical_kernel == "linear":
        return sq
    if classical_kernel == "poly":
        g = 1.0 / X.shape[1] if gamma is None else gamma
        return (g * sq + coef0) ** degree
    raise ValueError("classical_kernel must be 'rbf', 'poly' or 'linear', got %r" % (classical_kernel,))


def _cosine_with_reference(K, K_train, row_diag, which):
    if K_train is None and row_diag is None:
        return normalize_kernel_cosine(K)        # square training call; raises for a rectangular K
    if K_train is None or row_diag is None:
        raise ValueError("cosine on a test or validation kernel needs the raw training kernel "
                         "(%s_train=) and the self-similarities of its rows (%s_row_diag=)" % (which, which))
    return normalize_kernel_cosine(K, row_diag=row_diag, col_diag=np.diag(np.asarray(K_train)))


def get_hybrid_kernel_matrix(classical_kernel, quantum_kernel, alpha=0.5, normalize_method="none",
                             classical_scale=None, quantum_scale=None,
                             classical_train=None, quantum_train=None,
                             classical_row_diag=None, quantum_row_diag=None):
    """
    Compute hybrid kernel matrix combining classical and quantum kernels.

    Args:
        classical_kernel: Classical kernel matrix (n_samples, n_train)
        quantum_kernel: Quantum kernel matrix (n_samples, n_train)
        alpha: Mixing parameter (0 to 1). 0 = pure classical, 1 = pure quantum
        normalize_method: Normalization method
            - "cosine": Angular normalization
            - "trace": Trace normalization
            - "frobenius": Frobenius norm normalization
            - "centered": Centring in feature space
            - "none": No normalization
        classical_scale, quantum_scale: for "trace" / "frobenius" on a RECTANGULAR
            (test or validation) kernel, the scale of the corresponding square training
            kernel, i.e. kernel_scale(K_train, normalize_method).  Leave None for the
            square training call.  Required since Nov 2026 (results/2026-11_audit/).
        classical_train, quantum_train: the raw square training kernels.  Required for
            "cosine" and "centered" on a rectangular kernel (14 Nov 2026); for "trace" and
            "frobenius" they may be passed instead of the scales.
        classical_row_diag, quantum_row_diag: for "cosine" on a rectangular kernel, the
            self-similarities k(x, x) of its rows (ones for the fidelity quantum kernel and for
            RBF; kernel_self_similarity for linear and polynomial kernels).

    "minmax" and "ideal" were removed on 1 Jan 2026 (they do not keep the kernel positive
    semi-definite) but stayed in the argument choices of the hybrid scripts; they combine the raw
    kernels, as "none" does, now with a warning.  Any other name raises ValueError.

    Returns:
        Hybrid kernel matrix
    """
    if normalize_method == "cosine":
        classical_norm = _cosine_with_reference(classical_kernel, classical_train, classical_row_diag, "classical")
        quantum_norm = _cosine_with_reference(quantum_kernel, quantum_train, quantum_row_diag, "quantum")
    elif normalize_method in ("trace", "frobenius"):
        if classical_scale is None and classical_train is not None:
            classical_scale = kernel_scale(np.asarray(classical_train), normalize_method)
        if quantum_scale is None and quantum_train is not None:
            quantum_scale = kernel_scale(np.asarray(quantum_train), normalize_method)
        if normalize_method == "trace":
            classical_norm = normalize_kernel_trace(classical_kernel, trace=classical_scale)
            quantum_norm = normalize_kernel_trace(quantum_kernel, trace=quantum_scale)
        else:
            classical_norm = normalize_kernel_frobenius(classical_kernel, norm=classical_scale)
            quantum_norm = normalize_kernel_frobenius(quantum_kernel, norm=quantum_scale)
    elif normalize_method == "centered":
        classical_norm = normalize_kernel_centered(classical_kernel, K_train=classical_train)
        quantum_norm = normalize_kernel_centered(quantum_kernel, K_train=quantum_train)
    elif normalize_method in ("none", None):
        classical_norm = classical_kernel
        quantum_norm = quantum_kernel
    elif normalize_method in ("minmax", "ideal"):
        warnings.warn("normalize_method=%r was removed on 1 Jan 2026 and is not implemented: the raw "
                      "kernels are combined, as with 'none'" % (normalize_method,), UserWarning, stacklevel=2)
        classical_norm = classical_kernel
        quantum_norm = quantum_kernel
    else:
        raise ValueError("unknown normalize_method %r (use cosine, trace, frobenius, centered or none)"
                         % (normalize_method,))
    return alpha * quantum_norm + (1 - alpha) * classical_norm


def compute_projected_features(circuit, data, n_dim):
    """Compute projected quantum features for Huang et al. 2021 local kernel.

    For each sample x in data, returns the Pauli-Z expectation vector:
        f_i(x) = <ψ_x|Z_i|ψ_x>  for i = 0, ..., n_dim-1
    where |ψ_x> = U(x)|0⟩.

    Uses Qiskit Statevector (CPU): O(N) quantum evals vs O(N²) for standard QSVM.

    Args:
        circuit: Unbound QuantumCircuit (e.g. from make_bsp) with n_dim parameters.
        data:    Array of shape (N, n_dim), pre-scaled features.
        n_dim:   Number of qubits.

    Returns:
        features: np.ndarray of shape (N, n_dim), Pauli-Z expectations in [-1, 1].
    """
    from qiskit.quantum_info import Statevector
    features = np.zeros((len(data), n_dim))
    indices = np.arange(2 ** n_dim, dtype=np.int32)
    for i, x in enumerate(data):
        bound_qc = circuit.assign_parameters(tuple(float(v) for v in x))
        probs = np.abs(Statevector(bound_qc).data) ** 2
        for q in range(n_dim):
            bits_q = (indices >> q) & 1  # 1 if qubit q is |1⟩
            features[i, q] = float(np.sum(probs * (1 - 2 * bits_q)))
    return features


def projected_kernel_matrix(features1, features2, gamma=1.0):
    """RBF kernel over projected quantum feature vectors.

    K(x, y) = exp(-gamma * ||f(x) - f(y)||^2)

    Args:
        features1: (N, n_dim) array of projected features.
        features2: (M, n_dim) array of projected features.
        gamma:     RBF bandwidth (default 1.0).

    Returns:
        K: (N, M) kernel matrix.
    """
    from sklearn.metrics.pairwise import rbf_kernel
    return rbf_kernel(features1, features2, gamma=gamma)