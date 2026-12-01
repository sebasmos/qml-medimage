#!/usr/bin/env python
"""vit_extract.py: Tier 1a ViT-B/32 CLS extraction and stored-seed equality check.

Reuses ROOT, IMG, and MODEL constants via Python ast from stored
results/2026-11_audit/H_reextract_embeddings/scripts/extract_timm_vit32.py
without modifying any stored file.

Modes:
  --smoke : 500-row equality check vs stored ViT-B/32 seed parquets + in-memory
            subset k=0 extraction passed to dp_run (q in {4,8} + full -> smoke/).
            Zero .npz or per-row data written to results/.
  --full  : resumable 10-shard extraction of all 42,837 pool rows -> atomic
            work/s5_scale/pool_vit-patch32-cls.npz (untracked) + aggregate
            full-overlap equality check in parts/full_pool_vit_equality_check.json.
  --shard <s> --n-shards 10 / --assemble : optional parallel shard mode.
"""
import argparse
import ast
import glob
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import sys
import time

N_THREADS = int(os.environ.get('SLURM_CPUS_PER_TASK', '8'))
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
REPO = os.path.dirname(RESULTS)
POOL_DIR = os.path.join(REPO, 'work', 's5_scale')
META_CSV = '/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-metadata.csv.gz'
STORED_SCRIPT = os.path.join(RESULTS, '2026-11_audit', 'H_reextract_embeddings', 'scripts', 'extract_timm_vit32.py')
OUT_NPZ = os.path.join(POOL_DIR, 'pool_vit-patch32-cls.npz')
SHARD_DIR = os.path.join(POOL_DIR, '_vit_shards')

N_POOL = 42837
EMB_DIM = 768
EQUALITY_SEED = 20261126
N_EQ_CHECK = 500


def load_stored_vit_spec():
    with open(STORED_SCRIPT, 'rb') as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()
    tree = ast.parse(raw.decode('utf-8'), filename=STORED_SCRIPT)
    ns = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ('ROOT', 'IMG', 'MODEL'):
                code = compile(ast.Module(body=[node], type_ignores=[]), STORED_SCRIPT, 'exec')
                exec(code, {}, ns)
    assert ns.get('MODEL') == 'vit_base_patch32_224.augreg_in21k_ft_in1k', f'unexpected MODEL: {ns}'
    return ns['ROOT'], ns['IMG'], ns['MODEL'], sha


def atomic_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f'.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def resolve_pool(img_root):
    p_ms = np.load(os.path.join(POOL_DIR, 'pool_medsiglip.npz'))
    p_rd = np.load(os.path.join(POOL_DIR, 'pool_rad-dino.npz'))
    assert len(p_ms['dicom_id']) == N_POOL and len(p_rd['dicom_id']) == N_POOL
    assert np.array_equal(p_ms['dicom_id'], p_rd['dicom_id'])
    assert np.array_equal(p_ms['y'], p_rd['y'])
    dids = p_ms['dicom_id']
    dids_str = dids.astype(str)
    y = p_ms['y'].astype(np.int64)

    meta = pd.read_csv(META_CSV, usecols=['dicom_id', 'subject_id', 'study_id']).drop_duplicates('dicom_id').set_index('dicom_id')
    sub = meta.loc[dids_str, 'subject_id'].to_numpy(np.int64)
    sty = meta.loc[dids_str, 'study_id'].to_numpy(np.int64)
    paths = [f'{img_root}/p{str(s)[:2]}/p{s}/s{st}/{d}.jpg' for s, st, d in zip(sub, sty, dids_str)]
    return paths, y, dids


class TfDataset(torch.utils.data.Dataset):
    def __init__(self, paths, tf):
        self.paths = list(paths)
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert('RGB'))


def build_vit_model(model_name):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev == 'cuda' and torch.cuda.get_device_capability(0)[0] >= 10:
        print('Blackwell GPU unsupported by torch 2.6.0+cu124 -> aborting with code 3', flush=True)
        raise SystemExit(3)
    n_cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', '6'))
    torch.set_num_threads(max(1, n_cpus) if dev == 'cpu' else 1)

    t0 = time.time()
    m = timm.create_model(model_name, pretrained=True, num_classes=0).eval().to(dev)
    cfg = timm.data.resolve_data_config({}, model=m)
    tf = timm.data.create_transform(**cfg)
    load_sec = time.time() - t0

    try:
        from huggingface_hub import snapshot_download
        rev = os.path.basename(snapshot_download(f'timm/{model_name}', local_files_only=True))
    except Exception:
        rev = 'unknown'

    info = {
        'checkpoint': f'timm/{model_name}',
        'revision': rev,
        'timm_version': timm.__version__,
        'torch_version': torch.__version__,
        'device': dev,
        'gpu_name': torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu',
        'host': platform.node(),
        'slurm_job_id': os.environ.get('SLURM_JOB_ID', ''),
        'data_config': {k: str(cfg[k]) for k in ('input_size', 'interpolation', 'mean', 'std', 'crop_pct', 'crop_mode')},
        'load_sec': round(load_sec, 2),
    }
    return m, tf, dev, info


def extract_paths(m, tf, dev, sel_paths, batch_size=64):
    n_cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', '6'))
    n_workers = min(4, max(0, n_cpus - 1)) if dev == 'cuda' else 2
    kw = {'prefetch_factor': 2} if n_workers > 0 else {}
    dl = torch.utils.data.DataLoader(
        TfDataset(sel_paths, tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=n_workers,
        **kw,
    )
    chunks = []
    t0 = time.time()
    with torch.no_grad():
        for b, x in enumerate(dl):
            f = m.forward_features(x.to(dev))
            chunks.append(f[:, 0].float().cpu().numpy())
            if b % 15 == 0:
                print(f'  [vit32] batch {b}/{len(dl)} elapsed={time.time() - t0:.1f}s', flush=True)
    ext_sec = time.time() - t0
    E = np.concatenate(chunks, axis=0).astype(np.float32)
    assert E.shape == (len(sel_paths), EMB_DIM) and np.isfinite(E).all()
    return E, round(ext_sec, 2)


def compare_arrays(E_new, E_stored):
    A = E_new.astype(np.float64)
    B = E_stored.astype(np.float64)
    diff = np.abs(A - B)
    l2 = np.linalg.norm(A - B, axis=1)
    nn = np.linalg.norm(A, axis=1)
    ns = np.linalg.norm(B, axis=1)
    rel_l2 = l2 / np.maximum(ns, 1e-12)
    cos = (A * B).sum(axis=1) / np.maximum(nn * ns, 1e-12)
    return {
        'n_checked': int(len(A)),
        'dim': int(A.shape[1]),
        'max_abs_diff': float(diff.max()),
        'p99_abs_diff': float(np.percentile(diff, 99)),
        'mean_abs_diff': float(diff.mean()),
        'max_l2_diff': float(l2.max()),
        'mean_l2_diff': float(l2.mean()),
        'max_rel_l2_diff': float(rel_l2.max()),
        'mean_rel_l2_diff': float(rel_l2.mean()),
        'norm_new_mean': float(nn.mean()),
        'norm_stored_mean': float(ns.mean()),
        'min_cosine': float(cos.min()),
        'p01_cosine': float(np.percentile(cos, 1)),
        'median_cosine': float(np.median(cos)),
        'mean_cosine': float(cos.mean()),
        'n_cos_below_0_9999': int((cos < 0.9999).sum()),
        'n_cos_below_0_999': int((cos < 0.999).sum()),
        'n_cos_below_0_99': int((cos < 0.99).sum()),
    }


def load_stored_vit_overlap(vit_root, pool_did_to_idx, pattern='data_type9_*_cls_embedding.parquet'):
    seen = {}
    embs = []
    pool_indices = []
    for f in sorted(glob.glob(f'{vit_root}/seed_*/{pattern}')):
        df = pd.read_parquet(f, columns=['dicom_id', 'embedding']).dropna()
        for did, emb in zip(df['dicom_id'].astype(str).values, df['embedding'].values):
            if did in pool_did_to_idx and did not in seen:
                seen[did] = len(embs)
                pool_indices.append(pool_did_to_idx[did])
                embs.append(np.asarray(emb, dtype=np.float32))
    return np.array(pool_indices, dtype=np.int64), np.stack(embs, axis=0)


def run_smoke(batch_size):
    vit_root, img_root, model_name, script_sha = load_stored_vit_spec()
    paths, y_pool, dids = resolve_pool(img_root)
    did_to_idx = {str(d): i for i, d in enumerate(dids)}

    ov_idx, ov_stored = load_stored_vit_overlap(vit_root, did_to_idx, 'data_type9_*_cls_embedding.parquet')
    assert len(ov_idx) >= N_EQ_CHECK, f'insufficient overlap rows: {len(ov_idx)}'
    rng = np.random.RandomState(EQUALITY_SEED)
    pick = np.sort(rng.choice(len(ov_idx), size=N_EQ_CHECK, replace=False))
    eq_pool_idx = ov_idx[pick]
    eq_stored = ov_stored[pick]
    eq_paths = [paths[i] for i in eq_pool_idx]
    assert all(os.path.exists(p) for p in eq_paths), 'missing JPG in 500-row ViT equality sample'

    m, tf, dev, info = build_vit_model(model_name)
    E_eq, ext_sec = extract_paths(m, tf, dev, eq_paths, batch_size=batch_size)
    stats = compare_arrays(E_eq, eq_stored)

    gate_pass = (
        stats['mean_cosine'] >= 0.9999
        and stats['min_cosine'] >= 0.999
        and stats['n_cos_below_0_999'] == 0
        and stats['max_rel_l2_diff'] <= 0.045
        and stats['max_abs_diff'] <= 0.25
    )
    assert gate_pass, f'ViT-B/32 equality check failed gate: {stats}'

    smoke_dir = os.path.join(HERE, 'smoke')
    eq_rec = {
        'status': 'PASS',
        'equality_seed': EQUALITY_SEED,
        'n_total_type9_pool_overlap': int(len(ov_idx)),
        'extract_timm_vit32_sha256': script_sha,
        'extract_sec': ext_sec,
        **info,
        **stats,
    }
    atomic_json(eq_rec, os.path.join(smoke_dir, 'vit_equality_check.json'))
    print(
        f"ViT equality check PASS: n={stats['n_checked']} min_cos={stats['min_cosine']:.6f} "
        f"mean_cos={stats['mean_cosine']:.7f} max_abs={stats['max_abs_diff']:.6f} "
        f"mean_abs={stats['mean_abs_diff']:.6f} max_rel_l2={stats['max_rel_l2_diff']:.6f}",
        flush=True,
    )

    # Also verify vit_bands_run pipeline on subset k=0, q in {4, 8} + full IN MEMORY (zero .npz written!)
    spec_dp = importlib.util.spec_from_file_location(
        'dp_run', os.path.join(RESULTS, '2026-11_bands_disjoint_pool', 'dp_run.py')
    )
    dp_run = importlib.util.module_from_spec(spec_dp)
    spec_dp.loader.exec_module(dp_run)

    subsets = dp_run.make_subsets(N_POOL)
    sub0_idx = subsets[0]
    sub0_paths = [paths[i] for i in sub0_idx]
    E_sub0, sub0_sec = extract_paths(m, tf, dev, sub0_paths, batch_size=batch_size)
    print(f'extracted smoke subset k=0 ({len(sub0_idx)} rows) in {sub0_sec}s', flush=True)

    X_mock = np.zeros((N_POOL, EMB_DIM), dtype=np.float64)
    X_mock[sub0_idx] = E_sub0.astype(np.float64)
    orig_load_pool = dp_run.load_pool
    dp_run.load_pool = lambda mod_name: (X_mock, y_pool) if mod_name == 'vit-patch32-cls' else orig_load_pool(mod_name)

    n_jobs = min(8, int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    dp_run.run_cell('vit-patch32-cls', [4, 8], [0], dp_run.PREPS, n_jobs, smoke_dir)
    dp_run.run_full('vit-patch32-cls', [0], n_jobs, smoke_dir)
    print('vit_extract --smoke + vit_bands_run smoke finished cleanly', flush=True)


def extract_shard(shard, n_shards, batch_size):
    _, img_root, model_name, _ = load_stored_vit_spec()
    paths, _, _ = resolve_pool(img_root)
    os.makedirs(SHARD_DIR, exist_ok=True)
    fn = os.path.join(SHARD_DIR, f'shard_{shard:02d}_of_{n_shards:02d}.npy')
    if os.path.exists(fn):
        arr = np.load(fn, mmap_mode='r')
        edges = np.linspace(0, N_POOL, n_shards + 1, dtype=int)
        if arr.shape == (edges[shard + 1] - edges[shard], EMB_DIM):
            print(f'shard {shard}/{n_shards} already complete, skipping', flush=True)
            return
    edges = np.linspace(0, N_POOL, n_shards + 1, dtype=int)
    sel_paths = paths[edges[shard]:edges[shard + 1]]
    assert all(os.path.exists(p) for p in sel_paths), f'missing JPG in shard {shard}'
    m, tf, dev, info = build_vit_model(model_name)
    E, ext_sec = extract_paths(m, tf, dev, sel_paths, batch_size=batch_size)
    tmp = fn + f'.tmp{os.getpid()}.npy'
    np.save(tmp, E)
    os.replace(tmp, fn)
    atomic_json({'shard': shard, 'n': int(len(E)), 'extract_sec': ext_sec, **info}, fn + '.json')
    print(f'saved shard {shard}/{n_shards} shape={E.shape} in {ext_sec}s', flush=True)


def assemble_full(n_shards):
    vit_root, img_root, _, script_sha = load_stored_vit_spec()
    _, y_pool, dids = resolve_pool(img_root)
    edges = np.linspace(0, N_POOL, n_shards + 1, dtype=int)
    parts = []
    shard_infos = []
    for s in range(n_shards):
        fn = os.path.join(SHARD_DIR, f'shard_{s:02d}_of_{n_shards:02d}.npy')
        assert os.path.exists(fn), f'missing shard {fn}'
        arr = np.load(fn)
        assert arr.shape == (edges[s + 1] - edges[s], EMB_DIM)
        parts.append(arr)
        jf = fn + '.json'
        if os.path.exists(jf):
            with open(jf) as f:
                shard_infos.append(json.load(f))

    X = np.concatenate(parts, axis=0).astype(np.float32)
    assert X.shape == (N_POOL, EMB_DIM), f'bad shape {X.shape}'
    assert np.isfinite(X).all(), 'NaN/Inf in assembled ViT pool'

    p_ms = np.load(os.path.join(POOL_DIR, 'pool_medsiglip.npz'))
    assert np.array_equal(y_pool, p_ms['y']) and np.array_equal(dids, p_ms['dicom_id'])

    tmp_npz = OUT_NPZ + f'.tmp{os.getpid()}.npz'
    np.savez(tmp_npz, X=X, y=y_pool, dicom_id=dids)
    os.replace(tmp_npz, OUT_NPZ)

    # Full-overlap equality check against all 60 stored ViT-B/32 parquets (types 5, 9, 11)
    did_to_idx = {str(d): i for i, d in enumerate(dids)}
    ov_idx, ov_stored = load_stored_vit_overlap(vit_root, did_to_idx, 'data_type*_*_cls_embedding.parquet')
    stats_all = compare_arrays(X[ov_idx], ov_stored)
    parts_dir = os.path.join(HERE, 'parts')
    atomic_json(
        {
            'pool_file': 'work/s5_scale/pool_vit-patch32-cls.npz',
            'pool_shape': [int(X.shape[0]), int(X.shape[1])],
            'n_nonfinite': 0,
            'dicom_id_matches_medsiglip': True,
            'y_matches_medsiglip': True,
            'extract_timm_vit32_sha256': script_sha,
            'n_shards': n_shards,
            'total_extract_sec': round(sum(si.get('extract_sec', 0.0) for si in shard_infos), 2),
            'devices_used': sorted({si.get('gpu_name', '') for si in shard_infos}),
            'full_overlap_equality': stats_all,
        },
        os.path.join(parts_dir, 'full_pool_vit_equality_check.json'),
    )
    shutil.rmtree(SHARD_DIR, ignore_errors=True)
    print(
        f"assembled pool_vit-patch32-cls.npz shape={X.shape} | overlap n={stats_all['n_checked']} "
        f"min_cos={stats_all['min_cosine']:.6f} mean_cos={stats_all['mean_cosine']:.7f} "
        f"max_abs={stats_all['max_abs_diff']:.6f}",
        flush=True,
    )


def run_full_single_job(n_shards, batch_size):
    if os.path.exists(OUT_NPZ) and os.path.exists(os.path.join(HERE, 'parts', 'full_pool_vit_equality_check.json')):
        p = np.load(OUT_NPZ)
        if p['X'].shape == (N_POOL, EMB_DIM) and np.isfinite(p['X']).all():
            print('pool_vit-patch32-cls.npz already complete and verified, skipping', flush=True)
            return
    _, img_root, model_name, _ = load_stored_vit_spec()
    paths, _, _ = resolve_pool(img_root)
    os.makedirs(SHARD_DIR, exist_ok=True)
    edges = np.linspace(0, N_POOL, n_shards + 1, dtype=int)
    m, tf, dev, info = None, None, None, None
    for s in range(n_shards):
        fn = os.path.join(SHARD_DIR, f'shard_{s:02d}_of_{n_shards:02d}.npy')
        if os.path.exists(fn):
            arr = np.load(fn, mmap_mode='r')
            if arr.shape == (edges[s + 1] - edges[s], EMB_DIM):
                print(f'shard {s}/{n_shards} exists, skipping', flush=True)
                continue
        if m is None:
            m, tf, dev, info = build_vit_model(model_name)
        sh_paths = paths[edges[s]:edges[s + 1]]
        assert all(os.path.exists(p) for p in sh_paths), f'missing JPG in shard {s}'
        E, ext_sec = extract_paths(m, tf, dev, sh_paths, batch_size=batch_size)
        tmp = fn + f'.tmp{os.getpid()}.npy'
        np.save(tmp, E)
        os.replace(tmp, fn)
        atomic_json({'shard': s, 'n': int(len(E)), 'extract_sec': ext_sec, **info}, fn + '.json')
        print(f'finished shard {s + 1}/{n_shards} ({ext_sec}s)', flush=True)
    assemble_full(n_shards)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--shard', type=int, default=-1)
    ap.add_argument('--n-shards', type=int, default=10)
    ap.add_argument('--assemble', action='store_true')
    ap.add_argument('--batch', type=int, default=64)
    a = ap.parse_args()

    if a.smoke:
        run_smoke(a.batch)
    elif a.full:
        run_full_single_job(a.n_shards, a.batch)
    elif a.assemble:
        assemble_full(a.n_shards)
    elif a.shard >= 0:
        extract_shard(a.shard, a.n_shards, a.batch)
    else:
        sys.exit('specify --smoke, --full, --shard <s>, or --assemble')


if __name__ == '__main__':
    main()
