"""
tests/test_kernel_normalisation.py: cosine and centred normalisation of rectangular kernels.

Until 14 Nov 2026 normalize_kernel_cosine and normalize_kernel_centered returned a rectangular (test or
validation) kernel unchanged, so a model fitted on the normalised training kernel was scored on a raw test
kernel.  They now take the training reference or raise.  Synthetic data only, CPU.

  * square training Gram: same numbers as before;
  * rectangular kernel without the reference: ValueError;
  * rectangular kernel with the reference: equal to the kernel of the normalised (centred) features, and to
    sklearn's KernelCenterer for centring;
  * rows of the training kernel passed as a "test" kernel come back as the rows of the normalised training
    kernel (train and test on one footing);
  * for kernels with unit self-similarity (fidelity quantum kernel, RBF) cosine normalisation is the identity,
    bit for bit: the numbers of the earlier cosine runs with the RBF kernel do not move;
  * the apply_hybrid_kernel functions of the three GPU scripts, run here on synthetic kernels, are consistent
    between train and validation for every classical kernel and every normalisation they offer.

Run:  python -m pytest tests/test_kernel_normalisation.py -q
"""
import ast
import inspect
import os
import sys
import warnings

import numpy as np
import pytest
from sklearn.metrics.pairwise import linear_kernel, polynomial_kernel, rbf_kernel
from sklearn.preprocessing import KernelCenterer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

core = pytest.importorskip("qve.core", reason="qve.core needs qiskit importable")


def _features(n_train=7, n_test=4, d=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n_train, d)) + 0.5, rng.normal(size=(n_test, d)) - 0.25


def _unit_rows(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


# ----------------------------------------------------------------------------- cosine
def test_cosine_square_same_numbers_as_before():
    A, _ = _features()
    K = A @ A.T
    d = np.diag(K).reshape(-1, 1)
    expected = K / np.sqrt(d @ d.T)                  # the formula of the function before 14 Nov 2026
    out = core.normalize_kernel_cosine(K)
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_allclose(np.diag(out), 1.0)


def test_cosine_rectangular_raises_without_self_similarities():
    A, B = _features()
    with pytest.raises(ValueError, match="self-similarities"):
        core.normalize_kernel_cosine(B @ A.T)


def test_cosine_rectangular_needs_both_vectors():
    A, B = _features()
    with pytest.raises(ValueError, match="both"):
        core.normalize_kernel_cosine(B @ A.T, row_diag=np.ones(len(B)))
    with pytest.raises(ValueError, match="entries"):
        core.normalize_kernel_cosine(B @ A.T, row_diag=np.ones(len(B) + 1), col_diag=np.ones(len(A)))


def test_cosine_rectangular_equals_kernel_of_unit_features():
    """Cosine-normalised linear kernel = linear kernel of the L2-normalised rows, for train and for test."""
    A, B = _features()
    K_train, K_test = A @ A.T, B @ A.T
    out_train = core.normalize_kernel_cosine(K_train)
    out_test = core.normalize_kernel_cosine(K_test, row_diag=np.einsum("ij,ij->i", B, B), col_diag=np.diag(K_train))
    np.testing.assert_allclose(out_train, _unit_rows(A) @ _unit_rows(A).T, atol=1e-12)
    np.testing.assert_allclose(out_test, _unit_rows(B) @ _unit_rows(A).T, atol=1e-12)
    assert np.max(np.abs(out_test)) <= 1.0 + 1e-12
    assert not np.allclose(out_test, K_test)         # the raw matrix (returned before the fix) is something else


def test_cosine_training_rows_as_test_reproduce_training_kernel():
    A, _ = _features()
    K = A @ A.T
    d = np.diag(K)
    out = core.normalize_kernel_cosine(K[:3], row_diag=d[:3], col_diag=d)
    np.testing.assert_allclose(out, core.normalize_kernel_cosine(K)[:3], atol=1e-14)


def test_cosine_is_identity_for_unit_self_similarity_bit_for_bit():
    """Documents the behaviour before the fix where it was right: fidelity and RBF kernels have k(x, x) = 1,
    so the rectangular kernel is unchanged by cosine normalisation and the old pass-through gave the same
    numbers."""
    A, B = _features()
    K_train, K_test = rbf_kernel(A, A), rbf_kernel(B, A)
    np.testing.assert_array_equal(np.diag(K_train), np.ones(len(A)))
    np.testing.assert_array_equal(core.normalize_kernel_cosine(K_train), K_train)
    out = core.normalize_kernel_cosine(K_test, row_diag=core.kernel_self_similarity(B, "rbf"),
                                       col_diag=np.diag(K_train))
    np.testing.assert_array_equal(out, K_test)


def test_kernel_self_similarity_matches_sklearn_diagonals():
    _, B = _features(d=5)
    np.testing.assert_allclose(core.kernel_self_similarity(B, "rbf"), np.diag(rbf_kernel(B, B)), atol=1e-15)
    np.testing.assert_allclose(core.kernel_self_similarity(B, "linear"), np.diag(linear_kernel(B, B)), rtol=1e-13)
    np.testing.assert_allclose(core.kernel_self_similarity(B, "poly"),
                               np.diag(polynomial_kernel(B, B, degree=3)), rtol=1e-13)
    with pytest.raises(ValueError):
        core.kernel_self_similarity(B, "sigmoid")


# ----------------------------------------------------------------------------- centred
def test_centered_square_same_numbers_as_before():
    A, _ = _features()
    K = A @ A.T
    n = len(K)
    H = np.eye(n) - np.ones((n, n)) / n
    np.testing.assert_array_equal(core.normalize_kernel_centered(K), H @ K @ H)


def test_centered_rectangular_raises_without_training_kernel():
    A, B = _features()
    with pytest.raises(ValueError, match="training kernel"):
        core.normalize_kernel_centered(B @ A.T)


def test_centered_shape_checks():
    A, B = _features()
    with pytest.raises(ValueError, match="square"):
        core.normalize_kernel_centered(B @ A.T, K_train=B @ A.T)
    with pytest.raises(ValueError, match="one column per training row"):
        core.normalize_kernel_centered((B @ A.T)[:, :-1], K_train=A @ A.T)


def test_centered_rectangular_matches_sklearn_and_centred_features():
    A, B = _features()
    K_train, K_test = A @ A.T, B @ A.T
    out = core.normalize_kernel_centered(K_test, K_train=K_train)
    np.testing.assert_allclose(out, KernelCenterer().fit(K_train).transform(K_test), atol=1e-12)
    mu = A.mean(axis=0)
    np.testing.assert_allclose(out, (B - mu) @ (A - mu).T, atol=1e-12)
    np.testing.assert_allclose(core.normalize_kernel_centered(K_train), (A - mu) @ (A - mu).T, atol=1e-12)
    assert not np.allclose(out, K_test)              # the raw matrix (returned before the fix) is something else


def test_centered_training_rows_as_test_reproduce_training_kernel():
    A, _ = _features()
    K = A @ A.T
    np.testing.assert_allclose(core.normalize_kernel_centered(K[:3], K_train=K),
                               core.normalize_kernel_centered(K)[:3], atol=1e-12)
    np.testing.assert_allclose(core.normalize_kernel_centered(K, K_train=K),
                               core.normalize_kernel_centered(K), atol=1e-12)


# ----------------------------------------------------------------------------- hybrid
def _pairs():
    A, B = _features(n_train=8, n_test=5, d=4, seed=1)
    Kc_tr, Kc_te = linear_kernel(A, A), linear_kernel(B, A)
    Kq_tr, Kq_te = rbf_kernel(A, A, gamma=0.7) ** 2, rbf_kernel(B, A, gamma=0.7) ** 2   # unit diagonal stand-in
    return A, B, Kc_tr, Kc_te, Kq_tr, Kq_te


@pytest.mark.parametrize("method", ["cosine", "centered"])
def test_hybrid_rectangular_raises_without_reference(method):
    _, _, _, Kc_te, _, Kq_te = _pairs()
    with pytest.raises(ValueError):
        core.get_hybrid_kernel_matrix(Kc_te, Kq_te, 0.5, method)


def test_hybrid_cosine_needs_train_and_row_diag_together():
    _, B, Kc_tr, Kc_te, Kq_tr, Kq_te = _pairs()
    with pytest.raises(ValueError, match="classical_train"):
        core.get_hybrid_kernel_matrix(Kc_te, Kq_te, 0.5, "cosine", classical_train=Kc_tr, quantum_train=Kq_tr,
                                      quantum_row_diag=np.ones(len(B)))


@pytest.mark.parametrize("method", ["cosine", "centered", "trace", "frobenius", "none"])
def test_hybrid_forwards_training_reference(method):
    A, B, Kc_tr, Kc_te, Kq_tr, Kq_te = _pairs()
    alpha = 0.3
    out = core.get_hybrid_kernel_matrix(Kc_te, Kq_te, alpha, method, classical_train=Kc_tr, quantum_train=Kq_tr,
                                        classical_row_diag=core.kernel_self_similarity(B, "linear"),
                                        quantum_row_diag=np.ones(len(B)))
    if method == "cosine":
        c = core.normalize_kernel_cosine(Kc_te, row_diag=np.einsum("ij,ij->i", B, B), col_diag=np.diag(Kc_tr))
        q = Kq_te
    elif method == "centered":
        c = KernelCenterer().fit(Kc_tr).transform(Kc_te)
        q = KernelCenterer().fit(Kq_tr).transform(Kq_te)
    elif method == "trace":
        c, q = Kc_te / np.trace(Kc_tr), Kq_te / np.trace(Kq_tr)
    elif method == "frobenius":
        c, q = Kc_te / np.linalg.norm(Kc_tr), Kq_te / np.linalg.norm(Kq_tr)
    else:
        c, q = Kc_te, Kq_te
    np.testing.assert_allclose(out, alpha * q + (1 - alpha) * c, atol=1e-12)


def test_hybrid_unknown_method_raises_and_removed_methods_warn():
    _, _, Kc_tr, _, Kq_tr, _ = _pairs()
    with pytest.raises(ValueError, match="unknown normalize_method"):
        core.get_hybrid_kernel_matrix(Kc_tr, Kq_tr, 0.5, "zscore")
    for name in ("minmax", "ideal"):
        with pytest.warns(UserWarning, match="removed on 1 Jan 2026"):
            out = core.get_hybrid_kernel_matrix(Kc_tr, Kq_tr, 0.5, name)
        np.testing.assert_array_equal(out, core.get_hybrid_kernel_matrix(Kc_tr, Kq_tr, 0.5, "none"))


def test_docstrings_carry_no_false_statement():
    src = inspect.getsource(core.normalize_kernel_cosine) + inspect.getsource(core.normalize_kernel_centered)
    assert "rbf_kernel does internally" not in src
    assert "reasonable approach" not in src
    assert "returns K unchanged" not in src.lower()


# ----------------------------------------------------------------------------- the scripts
SCRIPTS = ["qsvm_hybrid_insurance.py", "qsvm_hybrid_gender.py", "qsvm_cuda_embeddings_insurance.py"]


def _load_apply_hybrid_kernel(script):
    """apply_hybrid_kernel of a GPU script, taken from its source so that no GPU import is needed."""
    path = os.path.join(REPO, "scripts", script)
    content = open(path, encoding="utf-8").read()
    tree = ast.parse(content)
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "apply_hybrid_kernel")
    ns = {"np": np, "rbf_kernel": rbf_kernel, "polynomial_kernel": polynomial_kernel, "linear_kernel": linear_kernel,
          "print": lambda *a, **k: None}
    for name in ("get_hybrid_kernel_matrix", "kernel_scale", "kernel_self_similarity", "normalize_kernel_trace",
                 "normalize_kernel_frobenius", "normalize_kernel_cosine"):
        if hasattr(core, name):
            ns[name] = getattr(core, name)
    exec(compile(ast.get_source_segment(content, node), path, "exec"), ns)
    return ns["apply_hybrid_kernel"]


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize("classical", ["rbf", "poly", "linear"])
@pytest.mark.parametrize("method", ["cosine", "trace", "frobenius", "none"])
def test_script_hybrid_kernel_train_and_validation_on_one_footing(script, classical, method):
    """Validation rows that are training rows must get the corresponding rows of the training hybrid kernel."""
    fn = _load_apply_hybrid_kernel(script)
    A, _ = _features(n_train=9, d=4, seed=2)
    Kq = rbf_kernel(A, A, gamma=0.4) ** 2            # stand-in for the fidelity kernel: unit diagonal
    kw = dict(alpha=0.4, classical_kernel=classical, normalize_method=method)
    if "use_hybrid" in inspect.signature(fn).parameters:
        kw["use_hybrid"] = True
    K_train, K_valid = fn(Kq, Kq[:4], A, A[:4], **kw)
    np.testing.assert_allclose(K_valid, K_train[:4], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("method", ["cosine", "trace", "frobenius", "none"])
def test_script_pure_path_train_and_validation_on_one_footing(method):
    fn = _load_apply_hybrid_kernel("qsvm_cuda_embeddings_insurance.py")
    A, _ = _features(n_train=9, d=4, seed=3)
    Kq = rbf_kernel(A, A, gamma=0.4) ** 2
    K_train, K_valid = fn(Kq, Kq[:4], A, A[:4], use_hybrid=False, normalize_method=method)
    np.testing.assert_allclose(K_valid, K_train[:4], rtol=1e-12, atol=1e-12)
    if method in ("cosine", "none"):
        np.testing.assert_array_equal(K_valid, Kq[:4])   # unit diagonal: the numbers of before the fix


def test_script_hybrid_cosine_rbf_is_the_plain_mix_bit_for_bit():
    """The hybrid runs with cosine normalisation and the RBF kernel (the launch default) combined two kernels
    with unit self-similarity, so their numbers are those of the raw mix before and after 14 Nov 2026."""
    fn = _load_apply_hybrid_kernel("qsvm_hybrid_insurance.py")
    A, B = _features(n_train=9, n_test=5, d=4, seed=4)
    Kq_tr, Kq_te = rbf_kernel(A, A, gamma=0.4) ** 2, rbf_kernel(B, A, gamma=0.4) ** 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        K_train, K_valid = fn(Kq_tr, Kq_te, A, B, alpha=0.5, classical_kernel="rbf", normalize_method="cosine")
    np.testing.assert_array_equal(K_train, 0.5 * Kq_tr + 0.5 * rbf_kernel(A, A))
    np.testing.assert_array_equal(K_valid, 0.5 * Kq_te + 0.5 * rbf_kernel(B, A))
