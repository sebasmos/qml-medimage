"""
qml_exact -- shared, CPU-only (exact statevector / MPS) code behind the 2026-11 experiment folders
of QML-MedImage (results/2026-11_*).  `qve/` remains the historical cuTensorNet GPU pipeline and is
not modified; this package only *reads* qve/process.py (data_prepare_cv) from its file so that the
preprocessing stays byte-identical with the paper runs.

Every function records in its docstring the results folder (and SLURM job) in which it was
validated.  Numerical conventions kept everywhere:
  * kernels rounded to 8 dp, unit diagonal on the train Gram (qve/core.py::get_kernel_matrix)
  * stratified 80/10/10 split via two train_test_split calls, random_state = seed
  * StandardScaler and PCA fitted on train, MinMaxScaler [-1, 1] fitted on train + test
    (qve.process.data_prepare_cv, fix_leakage=False, pi_angles=False)
  * positive class = 1 = Private (LabelEncoder order), minority-class F1
  * trace normalisation (Tr K = N) only for Huang-type analysis quantities, never for the SVMs
    (the paper path, K_train / trace with K_test raw, is reproduced explicitly in svm.fit_eval_proba
    callers; see results/2026-11_balanced_qsvm, experiment A2).

Modules: data, kernels, geometry, svm, stats, slurm.

Version: 1.0-clean-2026-11 (clean since tag v1-clean-2026-11-01; results from tag v0-april-2026-submitted are not comparable).
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # clone root, from this file (was ~/orcd/pool/code/QML-MedImage, a link to it)
__version__ = "1.0-clean-2026-11"

from . import data, kernels, geometry, svm, stats, slurm  # noqa: E402,F401
