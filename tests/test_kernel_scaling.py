"""
tests/test_kernel_scaling.py -- kernel scaling of the training and test blocks.

Synthetic checks (no data):
  * normalize_kernel_trace / normalize_kernel_frobenius on a square Gram behave as before;
  * on a rectangular kernel they RAISE without the training scale (they used to return the matrix
    raw, resp. divided by its own norm), and divide by the given training scale when it is passed;
  * get_hybrid_kernel_matrix forwards the scales.

Data check, MedSigLIP q = 4 seed 0 through qml_exact on CPU (skipped if the embeddings are absent):
  * K_test_norm.mean() / K_train_norm.mean() equals the raw ratio to 1e-12 (one common scale);
  * the raw-kernel balanced SVC F1 equals the A2 "raw balanced" value for that cell in
    results/2026-11_balanced_qsvm/scaling_check_all.csv (0.5477707006369427) to 1e-6.

Run on a login node (CPU):  OPENBLAS_NUM_THREADS=1 python -m pytest tests/test_kernel_scaling.py -q
Aggregates only; no per-row data is written.
"""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

core = pytest.importorskip("qve.core", reason="qve.core needs cuquantum/cupy importable")

A2_CSV = os.path.join(REPO, "results", "2026-11_balanced_qsvm", "scaling_check_all.csv")
A2_RAW_BALANCED_F1 = 0.5477707006369427      # medsiglip-448, q=4, seed=0, scaling=raw, variant=balanced


# ----------------------------------------------------------------------------- synthetic
def _square_and_rect(n_train=6, n_test=4, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.random((n_train, 3))
    B = rng.random((n_test, 3))
    K_train = A @ A.T + np.eye(n_train)
    K_test = B @ A.T
    return K_train, K_test


def test_trace_square_unchanged_behaviour():
    K_train, _ = _square_and_rect()
    Kn = core.normalize_kernel_trace(K_train)
    assert np.isclose(np.trace(Kn), 1.0)
    np.testing.assert_allclose(Kn, K_train / np.trace(K_train))


def test_trace_rectangular_raises_without_training_trace():
    _, K_test = _square_and_rect()
    with pytest.raises(ValueError, match="training trace"):
        core.normalize_kernel_trace(K_test)


def test_trace_rectangular_uses_training_trace():
    K_train, K_test = _square_and_rect()
    tr = np.trace(K_train)
    Ktr_n = core.normalize_kernel_trace(K_train, trace=tr)
    Kte_n = core.normalize_kernel_trace(K_test, trace=tr)
    np.testing.assert_allclose(Kte_n, K_test / tr)
    ratio_raw = K_test.mean() / K_train.mean()
    ratio_norm = Kte_n.mean() / Ktr_n.mean()
    assert abs(ratio_norm - ratio_raw) < 1e-12


def test_frobenius_rectangular_raises_and_uses_training_norm():
    K_train, K_test = _square_and_rect()
    with pytest.raises(ValueError, match="Frobenius"):
        core.normalize_kernel_frobenius(K_test)
    fro = np.linalg.norm(K_train, ord="fro")
    assert np.isclose(np.linalg.norm(core.normalize_kernel_frobenius(K_train), ord="fro"), 1.0)
    np.testing.assert_allclose(core.normalize_kernel_frobenius(K_test, norm=fro), K_test / fro)


def test_kernel_scale_helper():
    K_train, _ = _square_and_rect()
    assert core.kernel_scale(K_train, "trace") == np.trace(K_train)
    assert core.kernel_scale(K_train, "frobenius") == np.linalg.norm(K_train, ord="fro")
    assert core.kernel_scale(K_train, "none") is None
    assert core.kernel_scale(K_train, "cosine") is None


def test_hybrid_forwards_training_scales():
    Kc_tr, Kc_te = _square_and_rect(seed=1)
    Kq_tr, Kq_te = _square_and_rect(seed=2)
    alpha = 0.3
    # square call: unchanged behaviour
    H_tr = core.get_hybrid_kernel_matrix(Kc_tr, Kq_tr, alpha, normalize_method="trace")
    np.testing.assert_allclose(H_tr, alpha * Kq_tr / np.trace(Kq_tr) + (1 - alpha) * Kc_tr / np.trace(Kc_tr))
    # rectangular call without scales now raises
    with pytest.raises(ValueError):
        core.get_hybrid_kernel_matrix(Kc_te, Kq_te, alpha, normalize_method="trace")
    # with the training scales it matches the training scaling
    H_te = core.get_hybrid_kernel_matrix(Kc_te, Kq_te, alpha, normalize_method="trace",
                                         classical_scale=core.kernel_scale(Kc_tr, "trace"),
                                         quantum_scale=core.kernel_scale(Kq_tr, "trace"))
    np.testing.assert_allclose(H_te, alpha * Kq_te / np.trace(Kq_tr) + (1 - alpha) * Kc_te / np.trace(Kc_tr))
    # "none" ignores the scales
    np.testing.assert_allclose(core.get_hybrid_kernel_matrix(Kc_te, Kq_te, alpha, normalize_method="none"),
                               alpha * Kq_te + (1 - alpha) * Kc_te)


# ----------------------------------------------------------------------------- MedSigLIP q=4 seed 0
@pytest.fixture(scope="module")
def medsiglip_q4_seed0():
    from qml_exact import data, kernels
    base_dir, _ = data.MODELS["medsiglip-448"]
    if not os.path.isdir(base_dir):
        pytest.skip(f"embeddings not available: {base_dir}")
    X, y, classes = data.load_xy(data.model_path("medsiglip-448", 0))
    F_tr, F_te, y_tr, y_te = data.split_and_prepare(X, y, 4, 0)
    K_train, K_test = kernels.quantum_kernels(F_tr, F_te)
    assert K_train.shape == (len(y_tr), len(y_tr)) and K_test.shape == (len(y_te), len(y_tr))
    return K_train, K_test, y_tr, y_te


def test_data_common_scale_preserves_test_train_ratio(medsiglip_q4_seed0):
    K_train, K_test, _, _ = medsiglip_q4_seed0
    tr = np.trace(K_train)
    K_train_n = core.normalize_kernel_trace(K_train, trace=tr)
    K_test_n = core.normalize_kernel_trace(K_test, trace=tr)
    ratio_raw = K_test.mean() / K_train.mean()
    ratio_norm = K_test_n.mean() / K_train_n.mean()
    print(f"\n  n_train={K_train.shape[0]} n_test={K_test.shape[0]} trace(K_train)={tr:.1f}"
          f"\n  raw  ratio test/train mean = {ratio_raw:.12f}"
          f"\n  norm ratio test/train mean = {ratio_norm:.12f}  |diff| = {abs(ratio_norm - ratio_raw):.2e}")
    assert abs(ratio_norm - ratio_raw) < 1e-12
    with pytest.raises(ValueError, match="training trace"):
        core.normalize_kernel_trace(K_test)


def test_data_raw_balanced_f1_matches_a2(medsiglip_q4_seed0):
    from qml_exact import svm
    K_train, K_test, y_tr, y_te = medsiglip_q4_seed0
    expected = A2_RAW_BALANCED_F1
    if os.path.exists(A2_CSV):
        import pandas as pd
        df = pd.read_csv(A2_CSV)
        row = df[(df.model == "medsiglip-448") & (df.q == 4) & (df.seed == 0)
                 & (df.scaling == "raw") & (df.variant == "balanced")]
        assert len(row) >= 1, "A2 raw/balanced row for medsiglip-448 q4 seed0 missing"
        expected = float(row.test_f1.iloc[0])
        assert abs(expected - A2_RAW_BALANCED_F1) < 1e-9
    r = svm.fit_eval_proba(K_train, y_tr, K_test, y_te, 0, "balanced")
    print(f"\n  raw balanced SVC: f1={r['test_f1']:.10f} (A2: {expected:.10f}) acc={r['test_accuracy']:.4f}"
          f" n_pred_pos={r['n_pred_pos']} n_sv={r['n_sv']}")
    assert abs(r["test_f1"] - expected) < 1e-6
