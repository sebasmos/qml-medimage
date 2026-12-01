"""
tests/test_zz_conventions.py: the two ZZ feature maps of the repository, one test per convention (14 Nov 2026).

  * legacy (qve.core.make_zz_featuremap until 14 Nov 2026, April 2026 GPU runs with --circuit zz):
    all pairs i < j, Rz gates, i.e. exp(-i/2 [sum_i x_i Z_i + sum_{i<j} (pi - x_i)(pi - x_j) Z_i Z_j]) H^n;
  * qiskit_linear (the paper, qml_exact.kernels.Sim.zz_featuremap): Qiskit's
    ZZFeatureMap(n, reps, entanglement="linear"), neighbouring pairs, P gates with twice those angles.

The two give different kernels.  Leaving `convention` out keeps the legacy map and warns.  CPU, no data.

Run:  python -m pytest tests/test_zz_conventions.py -q
"""
import os
import sys
import warnings

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

core = pytest.importorskip("qve.core", reason="qve.core needs qiskit importable")
from qiskit.quantum_info import Statevector  # noqa: E402


def _angles(n, rows=5, seed=0):
    return np.random.default_rng(seed).uniform(-1.0, 1.0, size=(rows, n))


def _states(qc, X):
    return np.array([Statevector(qc.assign_parameters([float(v) for v in x])).data for x in X])


def _kernel(psi):
    return np.abs(psi.conj() @ psi.T) ** 2


def _legacy_closed_form(X, reps=1):
    """exp(-i/2 [sum_i x_i z_i + sum_{i<j} (pi - x_i)(pi - x_j) z_i z_j]) on the uniform superposition,
    z_i = +1 / -1 for bit 0 / 1 of qubit i (Qiskit order: qubit i is bit i of the basis index)."""
    assert reps == 1
    S, n = X.shape
    idx = np.arange(2 ** n)
    z = 1.0 - 2.0 * ((idx[:, None] >> np.arange(n)[None, :]) & 1)          # (D, n)
    out = np.empty((S, 2 ** n), dtype=complex)
    for s, x in enumerate(X):
        phase = z @ x
        for i in range(n):
            for j in range(i + 1, n):
                phase = phase + (np.pi - x[i]) * (np.pi - x[j]) * z[:, i] * z[:, j]
        out[s] = np.exp(-0.5j * phase) / np.sqrt(2 ** n)
    return out


def _same_up_to_global_phase(a, b, atol=1e-12):
    ov = np.abs(np.sum(a.conj() * b, axis=1))
    return np.allclose(ov, 1.0, atol=atol)


def test_default_is_legacy_and_warns():
    with pytest.warns(FutureWarning, match="legacy map"):
        qc_default = core.make_zz_featuremap(3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        qc_legacy = core.make_zz_featuremap(3, convention="legacy")
        core.make_zz_featuremap(3, convention="qiskit_linear")
    X = _angles(3)
    np.testing.assert_array_equal(_states(qc_default, X), _states(qc_legacy, X))
    with pytest.raises(ValueError, match="convention"):
        core.make_zz_featuremap(3, convention="full")


@pytest.mark.parametrize("n", [2, 3, 4])
def test_legacy_convention_pinned(n):
    qc = core.make_zz_featuremap(n, convention="legacy")
    ops = qc.count_ops()
    assert ops.get("h", 0) == n
    assert ops.get("rz", 0) == n + n * (n - 1) // 2          # one per qubit, one per pair (all pairs)
    assert ops.get("cx", 0) == n * (n - 1)
    assert "p" not in ops
    X = _angles(n)
    assert _same_up_to_global_phase(_states(qc, X), _legacy_closed_form(X))


@pytest.mark.parametrize("n,reps", [(2, 1), (3, 1), (4, 1), (3, 2)])
def test_qiskit_linear_convention_pinned(n, reps):
    from qiskit.circuit.library import ZZFeatureMap
    qc = core.make_zz_featuremap(n, reps=reps, convention="qiskit_linear")
    ops = qc.count_ops()
    assert ops.get("h", 0) == reps * n
    assert ops.get("p", 0) == reps * (n + n - 1)             # one per qubit, one per neighbouring pair
    assert ops.get("cx", 0) == reps * 2 * (n - 1)
    assert "rz" not in ops
    X = _angles(n)
    ref = ZZFeatureMap(n, reps=reps, entanglement="linear")
    ref_states = np.array([Statevector(ref.assign_parameters([float(v) for v in x])).data for x in X])
    assert _same_up_to_global_phase(_states(qc, X), ref_states)
    np.testing.assert_allclose(_kernel(_states(qc, X)), _kernel(ref_states), atol=1e-12)


@pytest.mark.parametrize("n,reps", [(3, 1), (4, 1), (3, 2)])
def test_qiskit_linear_equals_the_exact_cpu_kernel_of_the_paper(n, reps):
    kernels = pytest.importorskip("qml_exact.kernels", reason="qml_exact needs its repository link")
    X = _angles(n, rows=6, seed=1)
    K_circuit = _kernel(_states(core.make_zz_featuremap(n, reps=reps, convention="qiskit_linear"), X))
    K_exact = _kernel(kernels.Sim(n).zz_featuremap(X, reps))
    np.testing.assert_allclose(K_circuit, K_exact, atol=1e-12)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_the_two_conventions_give_different_kernels(n):
    X = _angles(n, rows=6, seed=2)
    K_legacy = _kernel(_states(core.make_zz_featuremap(n, convention="legacy"), X))
    K_linear = _kernel(_states(core.make_zz_featuremap(n, convention="qiskit_linear"), X))
    np.testing.assert_allclose(np.diag(K_legacy), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.diag(K_linear), 1.0, atol=1e-12)
    assert np.max(np.abs(K_legacy - K_linear)) > 0.05
