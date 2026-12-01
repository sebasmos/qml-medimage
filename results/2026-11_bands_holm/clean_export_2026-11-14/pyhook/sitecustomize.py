"""Path hook of the clean-export refit (results/2026-11_bands_holm/clean_export_2026-11-14/RUNBOOK.md).

qml_exact/__init__.py, data.py, kernels.py and slurm.py set REPO = os.path.expanduser('~/orcd/pool/code/QML-MedImage'),
and qml_exact/data.py executes qve/process.py from that path at import. On the cluster that path is a symlink to the
working clone, so an export would run a file of the clone. With QE9_EXPORT set, this hook (found through PYTHONPATH by
every interpreter, including joblib workers) makes that one path resolve to the export. No tracked file is edited.
Without QE9_EXPORT it does nothing.
"""
import os

_EXPORT = os.environ.get('QE9_EXPORT')
if _EXPORT:
    _orig = os.path.expanduser
    _KEY = '~/orcd/pool/code/QML-MedImage'

    def _expanduser(path):
        if isinstance(path, str) and (path == _KEY or path.startswith(_KEY + '/')):
            return _EXPORT + path[len(_KEY):]
        return _orig(path)

    os.path.expanduser = _expanduser
