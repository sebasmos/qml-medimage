"""Run the ORIGINAL scripts/qsvm_cuda_embeddings_insurance.py unchanged, with SVC.fit /
SVC.predict / SVC.predict_proba monkeypatched to log aggregate statistics of the matrices
they receive. Nothing patient-level is logged: only means, shapes, rates.

Usage: python instrument_run.py <path/to/original_script.py> <jsonl_log> -- <script args...>
"""
import json
import runpy
import sys

import numpy as np
from sklearn.svm import SVC

script, log_path = sys.argv[1], sys.argv[2]
script_args = sys.argv[sys.argv.index("--") + 1:]
CALL = {"n": 0}


def _log(rec):
    rec["call"] = CALL["n"]
    CALL["n"] += 1
    with open(log_path, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def _mat_stats(K):
    K = np.asarray(K, dtype=float)
    out = {"shape": list(K.shape), "mean": float(K.mean()),
           "min": float(K.min()), "max": float(K.max())}
    if K.shape[0] == K.shape[1]:
        d = np.diag(K)
        n = K.shape[0]
        out["mean_diag"] = float(d.mean())
        out["mean_offdiag"] = float((K.sum() - d.sum()) / (n * n - n))
        out["trace"] = float(d.sum())
    return out


_orig_fit, _orig_predict, _orig_proba = SVC.fit, SVC.predict, SVC.predict_proba


def fit(self, X, y, sample_weight=None):
    res = _orig_fit(self, X, y, sample_weight=sample_weight)
    rec = {"op": "fit", "C": self.C, "class_weight": str(self.class_weight),
           "probability": self.probability, "y_pos_rate": float(np.mean(y)),
           "n_sv": int(self.support_.size),
           "frac_sv_at_bound": float(np.mean(np.isclose(np.abs(self.dual_coef_), self.C, rtol=1e-6))),
           "intercept": float(self.intercept_[0])}
    rec.update({"K_" + k: v for k, v in _mat_stats(X).items()})
    _log(rec)
    return res


def _dec_stats(self, X):
    dec = self.decision_function(X)
    return {"dec_mean": float(dec.mean()), "dec_std": float(dec.std()),
            "kernel_part_mean": float((dec - self.intercept_[0]).mean()),
            "intercept": float(self.intercept_[0])}


def predict(self, X):
    yp = _orig_predict(self, X)
    rec = {"op": "predict", "pred_pos_rate": float(np.mean(yp == self.classes_[1]))}
    rec.update({"K_" + k: v for k, v in _mat_stats(X).items()})
    rec.update(_dec_stats(self, X))
    # Counterfactual: what predict would give if the test kernel had the SAME scale
    # as the fit kernel (divide by the train trace logged at fit time).
    tr = getattr(self, "_fit_trace", None)
    if tr is not None and np.asarray(X).shape[0] != np.asarray(X).shape[1]:
        dec_s = self.decision_function(np.asarray(X) / tr)
        rec["pred_pos_rate_if_test_scaled_by_train_trace"] = float(np.mean(dec_s > 0))
    _log(rec)
    return yp


def predict_proba(self, X):
    return _orig_proba(self, X)


def fit_wrapped(self, X, y, sample_weight=None):
    res = fit(self, X, y, sample_weight)
    X = np.asarray(X)
    # remember the factor the train kernel was divided by: raw train diag is exactly 1,
    # so trace normalisation divided by n; diag mean = 1/n  =>  factor = 1/diag_mean
    if X.shape[0] == X.shape[1]:
        dm = float(np.diag(X).mean())
        self._fit_trace = (1.0 / dm) if dm < 0.5 else None
    return res


SVC.fit, SVC.predict, SVC.predict_proba = fit_wrapped, predict, predict_proba

sys.argv = [script] + script_args
runpy.run_path(script, run_name="__main__")
