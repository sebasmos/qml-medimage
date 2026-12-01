#!/usr/bin/env python
"""pp_run.py: Step 0 provenance check for work/s5_scale/ pool embeddings.

Reuses pinned checkpoint IDs, revisions, and image root from
results/2026-11_method_larger_n/extract_n5.py via Python ast without modifying
any stored file. Writes aggregate summary statistics ONLY to parts/ (or smoke/
when --smoke). Zero patient IDs, dicom_ids, paths, labels, or embeddings are
printed or written to tracked/part files.
"""
import argparse
import ast
import fcntl
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
REPO = os.path.dirname(RESULTS)
POOL_DIR = os.path.join(REPO, 'work', 's5_scale')
META_CSV = '/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-metadata.csv.gz'
EXTRACT_N5_PATH = os.path.join(RESULTS, '2026-11_method_larger_n', 'extract_n5.py')

N_POOL = 42837
SAMPLE_SEED = 20261126
N_SAMPLE = 500
SMOKE_SEED = 1
N_SMOKE = 8
R_BOOT = 2000

POOL_MAP = {
    'medsiglip-v2': ('medsiglip', 'pool_medsiglip.npz', 1152),
    'rad-dino': ('rad-dino', 'pool_rad-dino.npz', 768),
}


def load_stored_extract_spec():
    """Parse IMG and ENC constants directly from stored extract_n5.py via ast."""
    with open(EXTRACT_N5_PATH, 'rb') as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()
    tree = ast.parse(raw.decode('utf-8'), filename=EXTRACT_N5_PATH)
    ns = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ('IMG', 'STORE', 'ENC'):
                code = compile(ast.Module(body=[node], type_ignores=[]), EXTRACT_N5_PATH, 'exec')
                exec(code, {'dict': dict}, ns)
    assert 'IMG' in ns and 'ENC' in ns, 'failed to parse IMG/ENC from extract_n5.py'
    return ns['IMG'], ns['ENC'], sha


def atomic_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f'.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def atomic_csv(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f'.tmp{os.getpid()}'
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def resolve_pool_paths(img_root):
    """Verify pool dicom_id/y alignment and resolve JPG paths in memory (zero IDs printed)."""
    p_ms = np.load(os.path.join(POOL_DIR, 'pool_medsiglip.npz'))
    p_rd = np.load(os.path.join(POOL_DIR, 'pool_rad-dino.npz'))
    lab = np.load(os.path.join(POOL_DIR, 'labels.npz'))
    assert len(p_ms['dicom_id']) == N_POOL and len(p_rd['dicom_id']) == N_POOL
    assert np.array_equal(p_ms['dicom_id'], p_rd['dicom_id']), 'dicom_id mismatch between pool files'
    assert np.array_equal(p_ms['y'], p_rd['y']), 'y mismatch between pool files'

    dids = p_ms['dicom_id'].astype(str)
    meta = pd.read_csv(META_CSV, usecols=['dicom_id', 'subject_id', 'study_id']).drop_duplicates('dicom_id').set_index('dicom_id')
    sub = meta.loc[dids, 'subject_id']
    sty = meta.loc[dids, 'study_id']
    assert int(sub.isna().sum()) == 0 and int(sty.isna().sum()) == 0, 'missing metadata rows for pool dicom_id'
    sub_arr = sub.to_numpy(np.int64)
    sty_arr = sty.to_numpy(np.int64)
    assert int(len(np.unique(sub_arr))) == N_POOL, 'expected 42837 unique patients in pool'
    assert np.array_equal(sty_arr, lab['study_id'].astype(np.int64)), 'study_id mismatch vs labels.npz'

    paths = [
        f'{img_root}/p{str(s)[:2]}/p{s}/s{st}/{d}.jpg'
        for s, st, d in zip(sub_arr, sty_arr, dids)
    ]
    return paths, p_ms['y'].astype(np.int64), dids


def check_pool_images(paths, out_dir):
    out_path = os.path.join(out_dir, 'pool_image_check.json')
    if os.path.exists(out_path):
        with open(out_path) as f:
            return json.load(f)
    t0 = time.time()
    exists = np.array([os.path.exists(p) for p in paths], dtype=bool)
    res = {
        'n_pool_total': int(len(paths)),
        'n_pool_images_found': int(exists.sum()),
        'n_pool_images_missing': int((~exists).sum()),
        'share_found': round(float(exists.mean()), 8),
        'check_sec': round(time.time() - t0, 2),
    }
    atomic_json(res, out_path)
    print(
        f"pool_image_check: found={res['n_pool_images_found']}/{res['n_pool_total']} "
        f"missing={res['n_pool_images_missing']} ({res['check_sec']}s)",
        flush=True,
    )
    return res


class ImgDataset(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return Image.open(self.paths[i]).convert('RGB')


def extract_subset(enc_key, spec, sel_paths, batch_size, use_fast_override=None):
    import transformers
    from transformers import AutoImageProcessor, AutoModel, SiglipImageProcessor, SiglipVisionModel

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev == 'cuda' and torch.cuda.get_device_capability(0)[0] >= 10:
        print('Blackwell GPU unsupported by torch 2.6.0+cu124 -> aborting with code 3', flush=True)
        raise SystemExit(3)

    n_cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))
    if dev == 'cpu':
        torch.set_num_threads(max(1, n_cpus))
    else:
        torch.set_num_threads(1)

    t_load0 = time.time()
    mid, rev = spec['mid'], spec['rev']
    if enc_key == 'rad-dino':
        kw = {} if use_fast_override is None else {'use_fast': use_fast_override}
        proc = AutoImageProcessor.from_pretrained(mid, revision=rev, **kw)
        model = AutoModel.from_pretrained(mid, revision=rev, dtype=torch.float32).to(dev).eval()
    else:
        proc = SiglipImageProcessor.from_pretrained(mid, revision=rev)
        model = SiglipVisionModel.from_pretrained(mid, revision=rev, dtype=torch.float32).to(dev).eval()
    load_sec = time.time() - t_load0

    pdict = {
        k: str(v)
        for k, v in (proc.image_processor.to_dict() if hasattr(proc, 'image_processor') else proc.to_dict()).items()
        if k in ('size', 'crop_size', 'do_center_crop', 'do_resize', 'resample', 'image_mean', 'image_std', 'do_normalize', 'do_rescale', 'rescale_factor')
    }

    def collate(ims):
        return proc(images=ims, return_tensors='pt')['pixel_values']

    n_workers = min(4, max(0, n_cpus - 1)) if dev == 'cuda' else 2
    dl_kw = {' prefetch_factor': 2} if n_workers > 0 else {}
    dl = torch.utils.data.DataLoader(
        ImgDataset(sel_paths),
        batch_size=batch_size,
        shuffle=False,
        num_workers=n_workers,
        collate_fn=collate,
        **({k.strip(): v for k, v in dl_kw.items()}),
    )

    chunks = []
    t0 = time.time()
    with torch.no_grad():
        for b, px in enumerate(dl):
            out = model(pixel_values=px.to(dev))
            chunks.append(out.pooler_output.float().cpu().numpy())
            if b % 5 == 0:
                print(f'  [{enc_key}] batch {b}/{len(dl)} elapsed={time.time() - t0:.1f}s', flush=True)
    ext_sec = time.time() - t0
    E = np.concatenate(chunks, axis=0).astype(np.float32)
    assert np.isfinite(E).all(), f'non-finite values in extracted {enc_key}'

    meta_info = {
        'checkpoint': mid,
        'revision': rev,
        'transformers_version': transformers.__version__,
        'torch_version': torch.__version__,
        'device': dev,
        'gpu_name': torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu',
        'host': platform.node(),
        'slurm_job_id': os.environ.get('SLURM_JOB_ID', ''),
        'processor': pdict,
        'load_sec': round(load_sec, 2),
        'extract_sec': round(ext_sec, 2),
        'img_per_sec': round(len(E) / max(ext_sec, 1e-6), 2),
    }
    return E, meta_info


def compare_embeddings(E_new, E_stored):
    A = E_new.astype(np.float64)
    B = E_stored.astype(np.float64)
    assert A.shape == B.shape
    diff = np.abs(A - B)
    row_mean_abs = diff.mean(axis=1)
    l2_diff = np.linalg.norm(A - B, axis=1)
    norm_new = np.linalg.norm(A, axis=1)
    norm_stored = np.linalg.norm(B, axis=1)
    rel_l2 = l2_diff / np.maximum(norm_stored, 1e-12)
    cos = (A * B).sum(axis=1) / np.maximum(norm_new * norm_stored, 1e-12)

    rng = np.random.RandomState(0)
    n = len(cos)
    G = rng.randint(0, n, size=(R_BOOT, n))
    cos_boot = cos[G].mean(axis=1)
    abs_boot = row_mean_abs[G].mean(axis=1)

    return {
        'dim': int(A.shape[1]),
        'max_abs_diff': float(diff.max()),
        'p99_abs_diff': float(np.percentile(diff, 99)),
        'mean_abs_diff': float(diff.mean()),
        'mean_abs_diff_boot_lo90': float(np.percentile(abs_boot, 5)),
        'mean_abs_diff_boot_hi90': float(np.percentile(abs_boot, 95)),
        'max_l2_diff': float(l2_diff.max()),
        'mean_l2_diff': float(l2_diff.mean()),
        'max_rel_l2_diff': float(rel_l2.max()),
        'mean_rel_l2_diff': float(rel_l2.mean()),
        'norm_new_mean': float(norm_new.mean()),
        'norm_stored_mean': float(norm_stored.mean()),
        'min_cosine': float(cos.min()),
        'p01_cosine': float(np.percentile(cos, 1)),
        'median_cosine': float(np.median(cos)),
        'mean_cosine': float(cos.mean()),
        'mean_cosine_boot_lo90': float(np.percentile(cos_boot, 5)),
        'mean_cosine_boot_hi90': float(np.percentile(cos_boot, 95)),
        'n_cos_below_0_9999': int((cos < 0.9999).sum()),
        'n_cos_below_0_999': int((cos < 0.999).sum()),
        'n_cos_below_0_99': int((cos < 0.99).sum()),
    }


def verdict_for(n_sampled, n_found, stats):
    if n_found == 0:
        return 'BLOCKED'
    ok = (
        n_found == n_sampled
        and stats['mean_cosine'] >= 0.9999
        and stats['min_cosine'] >= 0.999
        and stats['n_cos_below_0_999'] == 0
        and stats['max_abs_diff'] <= 0.05
        and stats['mean_abs_diff'] <= 0.002
    )
    return 'CERTIFIED' if ok else 'MISMATCH'


def run_one_encoder(model_name, paths, out_dir, sample_seed, n_sample, batch_size, is_smoke=False):
    img_root, enc_specs, script_sha = load_stored_extract_spec()
    n5_key, npz_name, expected_dim = POOL_MAP[model_name]
    out_json = os.path.join(out_dir, f'prov_{model_name}.json')
    if not is_smoke and os.path.exists(out_json):
        print(f'{model_name}: {out_json} exists, skipping', flush=True)
        return

    rng = np.random.RandomState(sample_seed)
    sample_idx = np.sort(rng.choice(N_POOL, size=n_sample, replace=False))
    sel_paths = [paths[i] for i in sample_idx]
    exists = np.array([os.path.exists(p) for p in sel_paths], dtype=bool)
    n_found = int(exists.sum())
    n_missing = int((~exists).sum())

    if n_found == 0:
        rec = {
            'encoder': model_name,
            'sample_seed': sample_seed,
            'n_sampled': n_sample,
            'n_sample_images_found': 0,
            'n_sample_images_missing': n_missing,
            'verdict': 'BLOCKED',
            'extract_n5_sha256': script_sha,
        }
        atomic_json(rec, out_json)
        print(f'{model_name}: BLOCKED (0 images found)', flush=True)
        return

    p_npz = np.load(os.path.join(POOL_DIR, npz_name))
    assert p_npz['X'].shape == (N_POOL, expected_dim)
    found_idx = sample_idx[exists]
    found_paths = [paths[i] for i in found_idx]
    E_stored = p_npz['X'][found_idx]

    E_new, meta_info = extract_subset(n5_key, enc_specs[n5_key], found_paths, batch_size)
    stats = compare_embeddings(E_new, E_stored)
    verd = verdict_for(n_sample, n_found, stats)

    rec = {
        'encoder': model_name,
        'role': 'smoke' if is_smoke else 'primary',
        'sample_seed': int(sample_seed),
        'n_sampled': int(n_sample),
        'n_sample_images_found': n_found,
        'n_sample_images_missing': n_missing,
        'verdict': verd,
        'extract_n5_sha256': script_sha,
        **meta_info,
        **stats,
    }

    # Auxiliary slow-processor check for rad-dino (reported without a decision rule)
    if model_name == 'rad-dino':
        E_slow, meta_slow = extract_subset(n5_key, enc_specs[n5_key], found_paths, batch_size, use_fast_override=False)
        stats_slow = compare_embeddings(E_slow, E_stored)
        rec['slow_processor_diagnostic'] = {
            'max_abs_diff': stats_slow['max_abs_diff'],
            'mean_abs_diff': stats_slow['mean_abs_diff'],
            'min_cosine': stats_slow['min_cosine'],
            'mean_cosine': stats_slow['mean_cosine'],
            'extract_sec': meta_slow['extract_sec'],
        }

    atomic_json(rec, out_json)
    if not is_smoke:
        flat = {k: v for k, v in rec.items() if not isinstance(v, dict)}
        atomic_csv(pd.DataFrame([flat]), os.path.join(out_dir, f'prov_{model_name}.csv'))
    print(
        f"{model_name} [{rec['role']}]: verdict={verd} n={n_found}/{n_sample} "
        f"min_cos={stats['min_cosine']:.6f} mean_cos={stats['mean_cosine']:.7f} "
        f"max_abs={stats['max_abs_diff']:.6f} mean_abs={stats['mean_abs_diff']:.6f} "
        f"device={meta_info['device']} ({meta_info['extract_sec']}s)",
        flush=True,
    )


def reextract_full_pool(model_name, paths, y_pool, dids, shard, n_shards, batch_size, assemble=False):
    """Contingency full-pool re-extraction if MISMATCH occurs (leaves stored .npz untouched)."""
    img_root, enc_specs, _ = load_stored_extract_spec()
    n5_key, _, expected_dim = POOL_MAP[model_name]
    tmp_dir = os.path.join(POOL_DIR, '_reextract_tmp', model_name)
    os.makedirs(tmp_dir, exist_ok=True)

    if assemble:
        parts = []
        for s in range(n_shards):
            fn = os.path.join(tmp_dir, f'shard_{s:02d}.npy')
            assert os.path.exists(fn), f'missing shard {fn}'
            parts.append(np.load(fn))
        X = np.concatenate(parts, axis=0).astype(np.float32)
        assert X.shape == (N_POOL, expected_dim) and np.isfinite(X).all()
        out_npz = os.path.join(POOL_DIR, f'pool_{n5_key}_reextracted.npz')
        tmp_npz = out_npz + f'.tmp{os.getpid()}.npz'
        np.savez(tmp_npz, X=X, y=y_pool, dicom_id=dids)
        os.replace(tmp_npz, out_npz)
        print(f'assembled {os.path.basename(out_npz)} shape={X.shape}', flush=True)
        return

    assert 0 <= shard < n_shards
    fn = os.path.join(tmp_dir, f'shard_{shard:02d}.npy')
    if os.path.exists(fn):
        print(f'shard {shard} exists, skipping', flush=True)
        return
    edges = np.linspace(0, N_POOL, n_shards + 1, dtype=int)
    sel_paths = paths[edges[shard]:edges[shard + 1]]
    assert all(os.path.exists(p) for p in sel_paths), f'missing JPG in shard {shard}'
    E, _ = extract_subset(n5_key, enc_specs[n5_key], sel_paths, batch_size)
    tmp_fn = fn + f'.tmp{os.getpid()}.npy'
    np.save(tmp_fn, E)
    os.replace(tmp_fn, fn)
    print(f'saved shard {shard}/{n_shards} shape={E.shape}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--encoder', choices=['medsiglip-v2', 'rad-dino', 'all'], default='all')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--reextract-full', choices=['medsiglip-v2', 'rad-dino'])
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--n-shards', type=int, default=10)
    ap.add_argument('--assemble', action='store_true')
    a = ap.parse_args()

    img_root, _, _ = load_stored_extract_spec()
    paths, y_pool, dids = resolve_pool_paths(img_root)

    if a.reextract_full:
        reextract_full_pool(a.reextract_full, paths, y_pool, dids, a.shard, a.n_shards, a.batch, a.assemble)
        return

    if a.smoke:
        smoke_dir = os.path.join(HERE, 'smoke')
        pchk = check_pool_images(paths, smoke_dir)
        for enc in ('medsiglip-v2', 'rad-dino'):
            run_one_encoder(enc, paths, smoke_dir, SMOKE_SEED, N_SMOKE, a.batch, is_smoke=True)
        atomic_json({'status': 'SMOKE_OK', 'pool_image_check': pchk}, os.path.join(smoke_dir, 'smoke_summary.json'))
        print('pp_run smoke finished', flush=True)
        return

    parts_dir = os.path.join(HERE, 'parts')
    os.makedirs(parts_dir, exist_ok=True)
    with open(os.path.join(parts_dir, '.img_check.lock'), 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        check_pool_images(paths, parts_dir)
    encs = ['medsiglip-v2', 'rad-dino'] if a.encoder == 'all' else [a.encoder]
    for enc in encs:
        run_one_encoder(enc, paths, parts_dir, SAMPLE_SEED, N_SAMPLE, a.batch, is_smoke=False)
    print('pp_run production finished', flush=True)


if __name__ == '__main__':
    main()
