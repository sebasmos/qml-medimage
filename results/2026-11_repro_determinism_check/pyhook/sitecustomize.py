"""Path hook for clean-export reproducibility and determinism checks.

Matches results/2026-11_bands_holm/clean_export_2026-11-14/pyhook/sitecustomize.py.
Redirects ~/orcd/pool/code/QML-MedImage to RD_EXPORT whenever RD_EXPORT is set so
that qml_exact and all worker subprocesses resolve strictly inside the clean git
archive export and never touch the working clone. Without RD_EXPORT, does nothing.
"""
import os

_EXPORT = os.environ.get("RD_EXPORT")
if _EXPORT:
    _orig = os.path.expanduser
    _KEY = "~/orcd/pool/code/QML-MedImage"

    def _expanduser(path):
        if isinstance(path, str) and (path == _KEY or path.startswith(_KEY + "/")):
            return _EXPORT + path[len(_KEY):]
        return _orig(path)

    os.path.expanduser = _expanduser
