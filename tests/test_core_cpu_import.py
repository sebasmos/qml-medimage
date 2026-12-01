"""
tests/test_core_cpu_import.py: qve.core on a machine without the GPU stack, and its angle caches (14 Nov 2026).

  * qve/core.py imports when cuquantum and cupy are absent; the kernel helpers and the circuit builders work;
    the functions that build GPU operands raise ImportError with a clear message when called;
  * `import os` appears once;
  * the angle caches return the right values, are hit on nearly every call inside one kernel (each row of the
    data enters about N pairs), and clear_angle_caches() empties them;
  * the GPU scripts with a per-seed function call clear_angle_caches() in it.

CPU, no data.  Run:  python -m pytest tests/test_core_cpu_import.py -q
"""
import ast
import importlib.util
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORE_PATH = os.path.join(REPO, "qve", "core.py")
sys.path.insert(0, REPO)

pytest.importorskip("qiskit")


def _load_core_without_gpu_stack(monkeypatch):
    """qve/core.py loaded under another name with cuquantum and cupy made unimportable."""
    monkeypatch.setitem(sys.modules, "cuquantum", None)      # `import cuquantum` now raises ImportError
    monkeypatch.setitem(sys.modules, "cupy", None)
    spec = importlib.util.spec_from_file_location("qve_core_no_gpu", CORE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_core_imports_and_cpu_helpers_work_without_gpu_stack(monkeypatch):
    core = _load_core_without_gpu_stack(monkeypatch)
    assert core.HAS_GPU_STACK is False
    assert core.cp is None
    K = np.array([[2.0, 0.5], [0.5, 2.0]])
    assert core.kernel_scale(K, "trace") == 4.0
    np.testing.assert_allclose(np.trace(core.normalize_kernel_trace(K)), 1.0)
    np.testing.assert_allclose(np.diag(core.normalize_kernel_cosine(K)), 1.0)
    assert core.get_hybrid_kernel_matrix(K, K, 0.5).shape == (2, 2)
    assert core.make_bsp(3).num_qubits == 3
    assert core.make_zz_featuremap(3, convention="qiskit_linear").num_parameters == 3
    assert core.data_partition(list(range(10)), size=2, rank=0) == list(range(5))


def test_gpu_functions_raise_a_clear_error_without_gpu_stack(monkeypatch):
    core = _load_core_without_gpu_stack(monkeypatch)
    with pytest.raises(ImportError, match="needs cuquantum and cupy"):
        core.renew_operand(2, [], (0.1, 0.2), (0.3, 0.4))
    with pytest.raises(ImportError, match="needs cuquantum and cupy"):
        core.renew_operand_reps(2, 2, [], (0.1, 0.2), (0.3, 0.4))
    with pytest.raises(ImportError, match="needs cuquantum and cupy"):
        core.renew_operand_3dof(2, [], (0.1,) * 6, (0.3,) * 6)
    with pytest.raises(ImportError, match="needs cuquantum and cupy"):
        core.compute_zz_kernel_entries(core.make_zz_featuremap(2, convention="legacy"), 2, [(1, 1)],
                                       np.zeros((1, 2)), np.zeros((1, 2)))


def test_import_os_appears_once():
    lines = [l.strip() for l in open(CORE_PATH, encoding="utf-8").read().split("\n")]
    assert lines.count("import os") == 1


def test_gpu_imports_are_guarded():
    tree = ast.parse(open(CORE_PATH, encoding="utf-8").read())
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = [a.name for n in top if isinstance(n, ast.Import) for a in n.names]
    names += [n.module for n in top if isinstance(n, ast.ImportFrom)]
    assert "cupy" not in names and "cuquantum" not in names          # only inside the try block


def test_angle_caches_values_hits_and_clear():
    from qve import core
    core.clear_angle_caches()
    s, c, z = core.get_from_d1(0.6)
    assert np.isclose(s, np.sin(0.3)) and np.isclose(c, np.cos(0.3))
    np.testing.assert_allclose(np.array(z), np.diag([np.exp(-0.3j), np.exp(0.3j)]))
    s2, c2, zd = core.get_from_d2(0.6)
    np.testing.assert_allclose(np.array(zd), np.diag([np.exp(0.3j), np.exp(-0.3j)]))
    core.get_from_d1(0.6)
    info = core.angle_cache_info()
    assert set(info) == {"sin_cos", "get_from_d1", "get_from_d2"}
    assert info["get_from_d1"].hits == 1 and info["get_from_d1"].misses == 1
    assert info["get_from_d1"].maxsize is None                      # unbounded inside one kernel, on purpose
    core.clear_angle_caches()
    assert all(v.currsize == 0 for v in core.angle_cache_info().values())


def test_angle_caches_are_hit_on_nearly_every_call_inside_one_kernel():
    """The access pattern of a training kernel: every pair (i1 <= i2) asks for the angles of both rows.
    Each angle value recurs about N times, so the hit rate is close to 1 - 2/N (not close to 0)."""
    from qve import core
    N, q = 60, 4
    X = np.random.default_rng(0).uniform(-1, 1, size=(N, q))
    core.clear_angle_caches()
    for i1 in range(N):
        for i2 in range(i1, N):
            for d1 in X[i1]:
                core.get_from_d1(d1)
            for d2 in X[i2][::-1]:
                core.get_from_d2(d2)
    for name in ("get_from_d1", "get_from_d2"):
        info = core.angle_cache_info()[name]
        assert info.currsize == N * q
        assert info.hits / (info.hits + info.misses) > 0.95
    core.clear_angle_caches()


@pytest.mark.parametrize("script", ["qsvm_cuda_embeddings_insurance.py", "qsvm_cuda_embeddings_insurance_single.py",
                                    "qsvm_hybrid_insurance.py", "qsvm_hybrid_gender.py"])
def test_per_seed_function_of_the_scripts_clears_the_angle_caches(script):
    content = open(os.path.join(REPO, "scripts", script), encoding="utf-8").read()
    tree = ast.parse(content)
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "run_qsvm_splits")
    calls = [n.func.id for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    assert "clear_angle_caches" in calls
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module in ("qve", "qve.core")
                for a in n.names}
    assert "clear_angle_caches" in imported
