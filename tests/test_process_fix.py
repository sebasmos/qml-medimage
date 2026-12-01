"""
tests/test_process_fix.py: the preprocessing of qve/process.py (StandardScaler, PCA, MinMaxScaler).

Two parts.

1. pytest tests on synthetic data (CPU, no data file), added 14 Nov 2026.  They pin what each argument does:
   * fix_leakage left out: the MinMaxScaler is fitted on train + test rows together (the behaviour of every
     run so far) and a warning says so; fix_leakage=False gives the same numbers bit for bit, silently;
     fix_leakage=True fits the scaler on the training rows only;
   * data_prepare_cv: PCA with svd_solver="full", random_state=0 by default (deterministic, as since
     1 Nov 2026), and the same numbers as the code before 14 Nov 2026;
   * data_prepare: svd_solver left out keeps the April 2026 PCA (svd_solver="auto", no seed) and warns;
     svd_solver="full", random_state=0 gives the numbers of data_prepare_cv.

2. The original script of April 2026 (python tests/test_process_fix.py): old against fixed preprocessing on
   one MedSigLIP seed, with a CPU proxy kernel.  It reads the embeddings in place and prints aggregates only.
   Its data path is the legacy MedSigLIP folder; it is kept as a record and is not a pytest test.
"""

import importlib.util
import inspect
import sys
import os
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from sklearn.model_selection import train_test_split

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_process():
    """qve/process.py loaded from its file, as qml_exact does (no import of the GPU package)."""
    spec = importlib.util.spec_from_file_location("qve_process_under_test", os.path.join(REPO, "qve", "process.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


process = _load_process()


def _synthetic(n_train=120, n_test=40, d=30, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n_train + n_test, d)) @ rng.normal(size=(d, d))
    return base[:n_train], base[n_train:] * 4.0 + 0.3      # test rows spread wider than the training rows


def _reference(n_dim, train, test, leak, pi_angles=False):
    """The code of data_prepare_cv as it stood on 1 Nov 2026 (full solver, seed 0), written out here."""
    std = StandardScaler().fit(train)
    tr, te = std.transform(train), std.transform(test)
    pca = PCA(n_components=n_dim, svd_solver="full", random_state=0).fit(tr)
    tr, te = pca.transform(tr), pca.transform(te)
    r = np.pi if pi_angles else 1
    mm = MinMaxScaler(feature_range=(-r, r)).fit(np.append(tr, te, axis=0) if leak else tr)
    return mm.transform(tr), mm.transform(te)


def test_default_keeps_the_joint_scaler_and_warns():
    X_tr, X_te = _synthetic()
    with pytest.warns(UserWarning, match="train and test rows together"):
        tr, te = process.data_prepare_cv(4, X_tr, X_te)
    ref_tr, ref_te = _reference(4, X_tr, X_te, leak=True)
    np.testing.assert_array_equal(tr, ref_tr)
    np.testing.assert_array_equal(te, ref_te)
    both = np.append(tr, te, axis=0)
    np.testing.assert_allclose(both.min(axis=0), -1.0, atol=1e-12)
    np.testing.assert_allclose(both.max(axis=0), 1.0, atol=1e-12)
    assert np.abs(tr).max(axis=0).min() < 1.0 - 1e-6       # the training rows alone do not span [-1, 1]


def test_explicit_false_is_silent_and_bit_identical_to_the_default():
    X_tr, X_te = _synthetic()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tr, te = process.data_prepare_cv(4, X_tr, X_te, fix_leakage=False, pi_angles=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tr0, te0 = process.data_prepare_cv(4, X_tr, X_te)
    np.testing.assert_array_equal(tr, tr0)
    np.testing.assert_array_equal(te, te0)


def test_fix_leakage_true_fits_the_scaler_on_training_rows_only():
    X_tr, X_te = _synthetic()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tr, te = process.data_prepare_cv(4, X_tr, X_te, fix_leakage=True)
    ref_tr, ref_te = _reference(4, X_tr, X_te, leak=False)
    np.testing.assert_array_equal(tr, ref_tr)
    np.testing.assert_array_equal(te, ref_te)
    np.testing.assert_allclose(tr.min(axis=0), -1.0, atol=1e-12)
    np.testing.assert_allclose(tr.max(axis=0), 1.0, atol=1e-12)
    assert np.abs(te).max() > 1.0                          # test rows may leave the training range
    # the training angles do not depend on the test rows
    tr_other, _ = process.data_prepare_cv(4, X_tr, X_te * 3.0 - 1.0, fix_leakage=True)
    np.testing.assert_array_equal(tr, tr_other)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tr_joint_a, _ = process.data_prepare_cv(4, X_tr, X_te, fix_leakage=False)
        tr_joint_b, _ = process.data_prepare_cv(4, X_tr, X_te * 3.0 - 1.0, fix_leakage=False)
    assert not np.allclose(tr_joint_a, tr_joint_b)         # with the joint scaler they do


def test_pi_angles_range():
    X_tr, X_te = _synthetic()
    tr, te = process.data_prepare_cv(3, X_tr, X_te, fix_leakage=True, pi_angles=True)
    np.testing.assert_allclose(tr.min(axis=0), -np.pi, atol=1e-12)
    np.testing.assert_allclose(tr.max(axis=0), np.pi, atol=1e-12)


def test_signature_defaults_are_pinned():
    cv = inspect.signature(process.data_prepare_cv).parameters
    assert cv["fix_leakage"].default is None and cv["pi_angles"].default is False
    assert cv["svd_solver"].default == "full" and cv["random_state"].default == 0
    dp = inspect.signature(process.data_prepare).parameters
    assert dp["fix_leakage"].default is None and dp["pi_angles"].default is False
    assert dp["svd_solver"].default is None and dp["random_state"].default is None


def test_data_prepare_cv_pca_is_deterministic_and_explicit():
    X_tr, X_te = _synthetic(n_train=600, n_test=100, d=700)       # large enough for sklearn's randomized solver
    a = process.data_prepare_cv(6, X_tr, X_te, fix_leakage=False)
    b = process.data_prepare_cv(6, X_tr, X_te, fix_leakage=False)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    c = process.data_prepare_cv(6, X_tr, X_te, fix_leakage=False, svd_solver="full", random_state=0)
    np.testing.assert_array_equal(a[0], c[0])


def test_data_prepare_default_keeps_the_april_pca_and_warns(monkeypatch):
    """Old behaviour, documented: data_prepare without svd_solver runs PCA(svd_solver="auto") with no seed."""
    X_tr, X_te = _synthetic()
    calls = []
    real_pca = process.PCA

    def recording_pca(*args, **kw):
        calls.append(dict(kw))
        return real_pca(*args, **kw)

    monkeypatch.setattr(process, "PCA", recording_pca)
    with pytest.warns(UserWarning) as rec:
        tr, te = process.data_prepare(4, X_tr, X_te, 50, 10)
    messages = " | ".join(str(w.message) for w in rec)
    assert "svd_solver='auto'" in messages and "train and test rows together" in messages
    assert calls == [{"n_components": 4, "svd_solver": "auto", "random_state": None}]
    assert tr.shape == (50, 4) and te.shape == (10, 4)       # nb1 and nb2 slice the rows returned


def test_data_prepare_with_explicit_solver_equals_data_prepare_cv():
    X_tr, X_te = _synthetic()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tr, te = process.data_prepare(4, X_tr, X_te, len(X_tr), len(X_te), fix_leakage=False,
                                      svd_solver="full", random_state=0)
        tr_cv, te_cv = process.data_prepare_cv(4, X_tr, X_te, fix_leakage=False)
    np.testing.assert_array_equal(tr, tr_cv)
    np.testing.assert_array_equal(te, te_cv)


# ── The script of April 2026 (not collected by pytest) ────────────────────────
DATA_FILE = (
    "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/"
    "medsiglip-448-embeddings/20-seeds/seed_0/data_type5_n1999.parquet"
)
N_DIM = 8   # qubits = 8 (as in best hybrid result)
SEED  = 42


# ── Preprocessing variants ────────────────────────────────────────────────────

def preprocess_old(n_dim, sample_train, sample_test):
    """Original code: scaler fit on train+test, range [-1, 1]"""
    std_scale = StandardScaler().fit(sample_train)
    sample_train = std_scale.transform(sample_train)
    sample_test  = std_scale.transform(sample_test)
    pca = PCA(n_components=n_dim, svd_solver="auto").fit(sample_train)
    sample_train = pca.transform(sample_train)
    sample_test  = pca.transform(sample_test)
    samples = np.append(sample_train, sample_test, axis=0)
    mm = MinMaxScaler(feature_range=(-1, 1)).fit(samples)       # leaky + compressed
    return mm.transform(sample_train), mm.transform(sample_test)


def preprocess_new(n_dim, sample_train, sample_test):
    """Fixed code: scaler fit on train only, range [-pi, pi]"""
    std_scale = StandardScaler().fit(sample_train)
    sample_train = std_scale.transform(sample_train)
    sample_test  = std_scale.transform(sample_test)
    pca = PCA(n_components=n_dim, svd_solver="auto").fit(sample_train)
    sample_train = pca.transform(sample_train)
    sample_test  = pca.transform(sample_test)
    mm = MinMaxScaler(feature_range=(-np.pi, np.pi)).fit(sample_train)  # fixed
    return mm.transform(sample_train), mm.transform(sample_test)


# ── Kernel concentration metric ───────────────────────────────────────────────

def cosine_kernel(X, Y=None):
    """Inner-product kernel as CPU stand-in for the quantum fidelity kernel."""
    if Y is None:
        Y = X
    # normalise rows → dot product is cosine similarity ∈ [0,1] after squaring
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    Yn = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12)
    return np.abs(Xn @ Yn.T) ** 2  # |<x|y>|^2 mimics fidelity kernel


def kernel_concentration(K):
    """
    Mean off-diagonal value of the kernel matrix.
    Higher → more concentrated (less discriminative).
    """
    n = K.shape[0]
    mask = ~np.eye(n, dtype=bool)
    return K[mask].mean(), K[mask].std()


# ── Main ──────────────────────────────────────────────────────────────────────

def load_and_split(path, seed):
    df = pd.read_parquet(path)
    for col in ["new_insurance_type", "insurance", "insurance_type"]:
        if col in df.columns:
            label_col = col
            break
    else:
        raise ValueError("No insurance label column found")

    X = np.stack(df["embedding"].values).astype(np.float32)
    y = (df[label_col] == df[label_col].unique()[0]).astype(int).values

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=seed, stratify=y_tmp)
    return X_tr, X_val, X_te, y_tr, y_val, y_te


def evaluate(name, X_tr, X_te, y_tr, y_te):
    # SVM with RBF (best classical proxy when quantum GPU not available)
    clf = SVC(kernel="rbf", probability=True, random_state=SEED)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    y_prob = clf.predict_proba(X_te)[:, 1]

    acc = accuracy_score(y_te, y_pred)
    auc = roc_auc_score(y_te, y_prob)
    f1  = f1_score(y_te, y_pred, zero_division=0)

    K = cosine_kernel(X_tr)
    conc_mean, conc_std = kernel_concentration(K)

    return {"name": name, "acc": acc, "auc": auc, "f1": f1,
            "kernel_conc_mean": conc_mean, "kernel_conc_std": conc_std}


def main():
    print(f"Loading: {DATA_FILE}")
    X_tr, X_val, X_te, y_tr, y_val, y_te = load_and_split(DATA_FILE, SEED)
    print(f"  Train={len(X_tr)}, Val={len(X_val)}, Test={len(X_te)}")
    print(f"  Class balance (train): {y_tr.mean():.2f}")
    print()

    # Preprocess both ways
    Xtr_old, Xte_old = preprocess_old(N_DIM, X_tr.copy(), X_te.copy())
    Xtr_new, Xte_new = preprocess_new(N_DIM, X_tr.copy(), X_te.copy())

    # Feature range check
    print(f"Feature range OLD train: [{Xtr_old.min():.4f}, {Xtr_old.max():.4f}]")
    print(f"Feature range NEW train: [{Xtr_new.min():.4f}, {Xtr_new.max():.4f}]")
    print(f"Feature range OLD test:  [{Xte_old.min():.4f}, {Xte_old.max():.4f}]")
    print(f"Feature range NEW test:  [{Xte_new.min():.4f}, {Xte_new.max():.4f}]")
    print()

    # Leakage check: test data range should stay within train min/max for new
    for dim in range(N_DIM):
        tr_min, tr_max = Xtr_new[:, dim].min(), Xtr_new[:, dim].max()
        te_min, te_max = Xte_new[:, dim].min(), Xte_new[:, dim].max()
        if te_min < tr_min - 0.01 or te_max > tr_max + 0.01:
            print(f"  [INFO] dim {dim}: test range [{te_min:.3f},{te_max:.3f}] "
                  f"slightly outside train [{tr_min:.3f},{tr_max:.3f}] (expected for fixed scaler)")

    print()

    # Evaluate
    r_old = evaluate("OLD (leaky, [-1,1])", Xtr_old, Xte_old, y_tr, y_te)
    r_new = evaluate("NEW (train-only, [-π,π])", Xtr_new, Xte_new, y_tr, y_te)

    results = [r_old, r_new]
    print(f"{'Variant':<30} {'Acc':>6} {'AUC':>6} {'F1':>6} {'KConc_mean':>12} {'KConc_std':>10}")
    print("-" * 75)
    for r in results:
        print(f"{r['name']:<30} {r['acc']:>6.4f} {r['auc']:>6.4f} {r['f1']:>6.4f} "
              f"{r['kernel_conc_mean']:>12.6f} {r['kernel_conc_std']:>10.6f}")

    print()
    delta_acc  = r_new["acc"]  - r_old["acc"]
    delta_auc  = r_new["auc"]  - r_old["auc"]
    delta_f1   = r_new["f1"]   - r_old["f1"]
    delta_conc = r_new["kernel_conc_mean"] - r_old["kernel_conc_mean"]

    print(f"Delta (new - old):  acc={delta_acc:+.4f}  auc={delta_auc:+.4f}  "
          f"f1={delta_f1:+.4f}  kernel_conc={delta_conc:+.6f}")

    if delta_conc < -0.01:
        print("  → Kernel LESS concentrated after fix (good, more discriminative signal)")
    elif delta_conc > 0.01:
        print("  → Kernel MORE concentrated after fix (unexpected, worth investigating)")
    else:
        print("  → Kernel concentration roughly unchanged (proxy kernel insensitive to angle range)")

    print()
    print("NOTE: This test uses a CPU cosine proxy for the quantum fidelity kernel.")
    print("      The actual cuQuantum kernel may show larger concentration differences.")
    print("      Run with --dry-run on SLURM to verify before full submission.")


if __name__ == "__main__":
    main()
