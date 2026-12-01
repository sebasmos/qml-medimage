"""
tests/test_embedding_defaults.py -- the default embedding key must not resolve to the old mixed folder.

Checks (CPU, a few seconds; the data checks are skipped if the embeddings are absent):
  * 'medsiglip-448' resolves to medsiglip-448-embeddings-v2 and its seed 0 and seed 3 arrays equal
    the v2 parquet files read directly;
  * for seed 3 the legacy mixed folder holds different numbers (generic SigLIP), so the default is
    not the legacy folder;
  * the legacy key resolves only with a LegacyEmbeddingsWarning and is not in MODEL_LIST;
  * the removed 'vit-patch16-cls' key and unknown keys raise KeyError with a clear message.

Run:  OPENBLAS_NUM_THREADS=1 python -m pytest tests/test_embedding_defaults.py -q
Aggregates only; nothing is written.
"""
import os
import sys
import warnings

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from qml_exact import data  # noqa: E402

V2_ROOT = os.path.join(data.BASE, 'medsiglip-448-embeddings-v2', '20-seeds')
LEGACY_ROOT = os.path.join(data.BASE, 'medsiglip-448-embeddings', '20-seeds')
have_data = os.path.isdir(V2_ROOT) and os.path.isdir(LEGACY_ROOT)


def _direct(root, seed):
    """Read the type-9 parquet of a seed straight from a folder, bypassing qml_exact's key map."""
    path = data.find_input_file(os.path.join(root, f'seed_{seed}'), 'data_type9')
    X, _, _ = data.load_xy(path)
    return X


def test_default_key_maps_to_v2_folder():
    base_dir, filt = data.MODELS['medsiglip-448']
    assert base_dir == V2_ROOT
    assert 'medsiglip-448-embeddings/' not in base_dir
    assert filt == 'data_type9'
    assert 'medsiglip-448-legacy-mixed' not in data.MODEL_LIST


def test_legacy_key_warns_and_points_to_old_folder():
    with pytest.warns(data.LegacyEmbeddingsWarning, match='OLD mixed folder'):
        base_dir, _ = data.resolve_model('medsiglip-448-legacy-mixed')
    assert base_dir == LEGACY_ROOT
    with warnings.catch_warnings():
        warnings.simplefilter('error')          # the default key must NOT warn
        data.resolve_model('medsiglip-448')


def test_removed_and_unknown_keys_raise():
    with pytest.raises(KeyError, match='does not exist on the cluster'):
        data.resolve_model('vit-patch16-cls')
    with pytest.raises(KeyError, match='unknown embedding key'):
        data.resolve_model('no-such-model')
    assert 'vit-patch16-cls' not in data.MODEL_LIST


def test_all_mapped_dirs_exist():
    if not os.path.isdir(data.BASE):
        pytest.skip('embeddings not mounted')
    for key, (base_dir, filt) in data.MODELS.items():
        assert os.path.isdir(os.path.join(base_dir, 'seed_0')), (key, base_dir)
        data.find_input_file(os.path.join(base_dir, 'seed_0'), filt)   # exactly one match


@pytest.mark.skipif(not have_data, reason='MedSigLIP embeddings absent')
@pytest.mark.parametrize('seed', [0, 3])
def test_default_loads_v2_arrays(seed):
    X, _, _, fname = data.load_xy_model('medsiglip-448', seed)
    Xv2 = _direct(V2_ROOT, seed)
    assert fname.startswith('data_type9')
    assert X.shape == Xv2.shape
    assert np.array_equal(X, Xv2)


@pytest.mark.skipif(not have_data, reason='MedSigLIP embeddings absent')
def test_seed3_default_differs_from_legacy_mixed():
    X, _, _, _ = data.load_xy_model('medsiglip-448', 3)
    with pytest.warns(data.LegacyEmbeddingsWarning):
        Xl, _, _, _ = data.load_xy_model('medsiglip-448-legacy-mixed', 3)
    # seed 3 of the legacy folder is generic SigLIP: not the same numbers as MedSigLIP v2
    assert X.shape != Xl.shape or not np.allclose(X, Xl, atol=1e-4)
