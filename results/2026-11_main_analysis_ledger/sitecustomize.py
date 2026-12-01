"""Zero-edit path redirector for fresh-download Hugging Face dataset verification.

When QML_HF_ROOT is set and results/2026-11_main_analysis_ledger is on PYTHONPATH,
redirects hardcoded cluster dataset paths (/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings,
/orcd/pool/006/lceli_shared/jepa-embeddings-mimiciv-echo/mimic-iv-echo-jepa-embeddings,
~/orcd/pool/s5_scale, ~/orcd/pool/s7_scale, ~/orcd/pool/n5_larger_n,
/orcd/pool/005/sebasmos/{r2_datasets,r4_chexpert,r5_datasets,s5_scale,s7_scale,n5_larger_n})
directly into QML_HF_ROOT without modifying qml_exact or any stored experiment script.
Also keeps RD_EXPORT support for 2026-11_repro_determinism_check.
When QML_HF_ROOT is unset, does nothing.
"""
import builtins
import glob
import io
import os

_EXPORT = os.environ.get("RD_EXPORT")
if _EXPORT:
    _orig_exp = os.path.expanduser
    _KEY = "~/orcd/pool/code/QML-MedImage"

    def _expanduser_rd(path):
        if isinstance(path, str) and (path == _KEY or path.startswith(_KEY + "/")):
            return _EXPORT + path[len(_KEY):]
        return _orig_exp(path)

    os.path.expanduser = _expanduser_rd

_HF_ROOT = os.environ.get("QML_HF_ROOT", "").strip()
if _HF_ROOT and os.path.isdir(_HF_ROOT):
    _HF_ROOT = os.path.abspath(_HF_ROOT)
    os.environ.setdefault("QML_DATA_BASE", _HF_ROOT)
    os.environ.setdefault("QML_POOL_DIR", os.path.join(_HF_ROOT, "pool-42837"))
    os.environ.setdefault("FDP_POOL_DIR", os.path.join(_HF_ROOT, "pool-42837"))
    os.environ.setdefault("DC_ROOT", _HF_ROOT)

    _HOME = os.path.expanduser("~")
    _CW = "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work"
    _PREFIX_MAP = [
        (_CW + "/elixr_maps/ref_clip_biomed/clip-biomed-embeddings", os.path.join(_HF_ROOT, "clip-biomed-embeddings")),
        (_CW + "/elixr_maps/ref_clip_biomed/coreset-ids", os.path.join(_HF_ROOT, "coreset-ids")),
        (_CW + "/005/sebasmos/r4_chexpert/embeddings", os.path.join(_HF_ROOT, "chexpert", "embeddings")),
        (_CW + "/s5_scale", os.path.join(_HF_ROOT, "pool-42837")),
        (_CW + "/s7_scale", os.path.join(_HF_ROOT, "mimic-iv-echo")),
        (_CW + "/n5_larger_n", os.path.join(_HF_ROOT, "n5-larger-n")),
        (_CW + "/r2_datasets", os.path.join(_HF_ROOT, "public-benchmarks", "openml-tabular")),
        (_CW + "/r5_datasets", os.path.join(_HF_ROOT, "public-benchmarks", "mnist-fmnist")),
        (_CW + "/provenance_inputs/coreset-ids", os.path.join(_HF_ROOT, "coreset-ids")),
        (_CW + "/provenance_inputs/disjoint_groups_18_seed20261125", os.path.join(_HF_ROOT, "disjoint-groups-18-seed20261125")),
        (_CW + "/provenance_inputs/notebooks", os.path.join(_HF_ROOT, "provenance", "notebooks")),
        (_CW + "/drive_copy_2026-11-25/Quantum-Echos/mimic-cxs_data/coreset_paper/sibjid_gender_insurance_has_pathology.csv",
         os.path.join(_HF_ROOT, "coreset-selection-inputs", "sibjid_gender_insurance_has_pathology.csv")),
        ("/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings", _HF_ROOT),
        ("/orcd/pool/006/lceli_shared/jepa-embeddings-mimiciv-echo/mimic-iv-echo-jepa-embeddings", os.path.join(_HF_ROOT, "mimic-iv-echo")),
        ("/orcd/pool/005/sebasmos/r4_chexpert/embeddings", os.path.join(_HF_ROOT, "chexpert", "embeddings")),
        (_HOME + "/orcd/pool/005/sebasmos/r4_chexpert/embeddings", os.path.join(_HF_ROOT, "chexpert", "embeddings")),
        ("/orcd/pool/005/sebasmos/s5_scale", os.path.join(_HF_ROOT, "pool-42837")),
        (_HOME + "/orcd/pool/s5_scale", os.path.join(_HF_ROOT, "pool-42837")),
        ("/orcd/pool/005/sebasmos/s7_scale", os.path.join(_HF_ROOT, "mimic-iv-echo")),
        (_HOME + "/orcd/pool/s7_scale", os.path.join(_HF_ROOT, "mimic-iv-echo")),
        ("/orcd/pool/005/sebasmos/n5_larger_n", os.path.join(_HF_ROOT, "n5-larger-n")),
        (_HOME + "/orcd/pool/n5_larger_n", os.path.join(_HF_ROOT, "n5-larger-n")),
        ("/orcd/pool/005/sebasmos/r2_datasets", os.path.join(_HF_ROOT, "public-benchmarks", "openml-tabular")),
        (_HOME + "/orcd/pool/r2_datasets", os.path.join(_HF_ROOT, "public-benchmarks", "openml-tabular")),
        ("/orcd/pool/005/sebasmos/r5_datasets", os.path.join(_HF_ROOT, "public-benchmarks", "mnist-fmnist")),
        (_HOME + "/orcd/pool/r5_datasets", os.path.join(_HF_ROOT, "public-benchmarks", "mnist-fmnist")),
    ]

    _TRACE_LOG = os.environ.get("QML_HF_TRACE_LOG", "").strip()
    _orig_open = builtins.open

    def _remap(p):
        if isinstance(p, os.PathLike):
            p = os.fspath(p)
        if not isinstance(p, str):
            return p
        out = p
        for old_p, new_p in _PREFIX_MAP:
            if p == old_p:
                out = new_p
                break
            if p.startswith(old_p + "/"):
                out = new_p + p[len(old_p):]
                break
        if _TRACE_LOG and isinstance(out, str) and out.startswith(_HF_ROOT + "/"):
            try:
                with _orig_open(_TRACE_LOG, "a", encoding="utf-8") as tf:
                    tf.write(out + "\n")
            except Exception:
                pass
        return out

    _orig_io_open = io.open
    _orig_glob = glob.glob
    _orig_iglob = glob.iglob
    _orig_listdir = os.listdir
    _orig_scandir = os.scandir
    _orig_walk = os.walk
    _orig_stat = os.stat
    _orig_lstat = os.lstat
    _orig_exists = os.path.exists
    _orig_isfile = os.path.isfile
    _orig_isdir = os.path.isdir
    _orig_getsize = os.path.getsize
    _orig_realpath = os.path.realpath

    builtins.open = lambda file, *a, **kw: _orig_open(_remap(file), *a, **kw)
    io.open = lambda file, *a, **kw: _orig_io_open(_remap(file), *a, **kw)
    glob.glob = lambda pat, *a, **kw: _orig_glob(_remap(pat), *a, **kw)
    glob.iglob = lambda pat, *a, **kw: _orig_iglob(_remap(pat), *a, **kw)
    os.listdir = lambda p=".": _orig_listdir(_remap(p))
    os.scandir = lambda p=".": _orig_scandir(_remap(p))
    os.walk = lambda top, *a, **kw: _orig_walk(_remap(top), *a, **kw)
    os.stat = lambda p, *a, **kw: _orig_stat(_remap(p), *a, **kw)
    os.lstat = lambda p, *a, **kw: _orig_lstat(_remap(p), *a, **kw)
    os.path.exists = lambda p: _orig_exists(_remap(p))
    os.path.isfile = lambda p: _orig_isfile(_remap(p))
    os.path.isdir = lambda p: _orig_isdir(_remap(p))
    os.path.getsize = lambda p: _orig_getsize(_remap(p))
    os.path.realpath = lambda p, *a, **kw: _orig_realpath(_remap(p), *a, **kw)

    try:
        import numpy as _np
        _orig_np_load = _np.load
        _np.load = lambda file, *a, **kw: _orig_np_load(_remap(file), *a, **kw)
    except Exception:
        pass

    try:
        import pandas as _pd
        _orig_rp = _pd.read_parquet
        _orig_rc = _pd.read_csv
        _orig_rk = _pd.read_pickle
        _pd.read_parquet = lambda path, *a, **kw: _orig_rp(_remap(path), *a, **kw)
        _pd.read_csv = lambda fp, *a, **kw: _orig_rc(_remap(fp), *a, **kw)
        _pd.read_pickle = lambda fp, *a, **kw: _orig_rk(_remap(fp), *a, **kw)
    except Exception:
        pass

    try:
        import pyarrow.parquet as _pq
        _orig_pq_rt = _pq.read_table
        _orig_pq_pf = _pq.ParquetFile
        _pq.read_table = lambda source, *a, **kw: _orig_pq_rt(_remap(source), *a, **kw)
        _pq.ParquetFile = lambda source, *a, **kw: _orig_pq_pf(_remap(source), *a, **kw)
    except Exception:
        pass
