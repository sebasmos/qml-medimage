#!/usr/bin/env python
"""pool_rebuild.py: Addendum G clean rebuild of all 3 pool embeddings from PhysioNet files.

Rebuilds work/s5_scale/ (or any --pool-dir on a fresh clone) directly from:
  1. Read-only PhysioNet MIMIC-CXR metadata & CheXpert labels on ORCD + the S5 pool
     cohort definition (s5_lib.py::build_pool intersection of unique dicom_ids),
  2. Read-only MIMIC-CXR-JPG 2.0.0 chest radiographs on ORCD, and
  3. Pinned public checkpoints in the offline Hugging Face / timm cache:
     - medsiglip-v2    : google/medsiglip-448 @ 9cea28a1a1195f665105faa6e8544c112fd960a4 -> pool_medsiglip.npz
     - rad-dino        : microsoft/rad-dino   @ 110cbc18d5133582e320b43d53bf5c44e410c936 -> pool_rad-dino.npz
     - vit-patch32-cls : timm/vit_base_patch32_224.augreg_in21k_ft_in1k @ ddee2f845b54149823c7195f11246d3ab33f5285 -> pool_vit-patch32-cls.npz

Zero patient IDs, dicom_ids, paths, labels, or embeddings are printed to logs.
"""
import argparse
import glob
import json
import os
import shutil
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
DEFAULT_POOL_DIR = os.path.join(REPO, 'work', 's5_scale')

EMB_BASE = '/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings'
META_CSV = '/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-metadata.csv.gz'
CHEX_CSV = '/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-chexpert.csv.gz'
IMG_ROOT = '/orcd/pool/006/lceli_shared/data/mimic-cxr-images/files/mimic-cxr-jpg/2.0.0/files'

N_POOL = 42837
TEST_N, TEST_SEED = 6000, 2026

PINNED = {
    'medsiglip-v2': {
        'npz': 'pool_medsiglip.npz',
        'kind': 'hf_siglip',
        'mid': 'google/medsiglip-448',
        'rev': '9cea28a1a1195f665105faa6e8544c112fd960a4',
        'dim': 1152,
    },
    'rad-dino': {
        'npz': 'pool_rad-dino.npz',
        'kind': 'hf_auto',
        'mid': 'microsoft/rad-dino',
        'rev': '110cbc18d5133582e320b43d53bf5c44e410c936',
        'dim': 768,
    },
    'vit-patch32-cls': {
        'npz': 'pool_vit-patch32-cls.npz',
        'kind': 'timm_vit',
        'mid': 'vit_base_patch32_224.augreg_in21k_ft_in1k',
        'rev': 'ddee2f845b54149823c7195f11246d3ab33f5285',
        'dim': 768,
    },
}


def reconstruct_cohort_from_metadata():
    """Reconstruct exact 42,837-patient cohort (dicom_id, y, study_id, paths) from s5_lib.py rule without reading stored vectors."""
    enc_dirs = {'rad-dino': 'rad-dino-embeddings', 'medsiglip': 'medsiglip-448-embeddings-v2'}
    got = {}
    for enc, d in enc_dirs.items():
        seen = {}
        for f in sorted(glob.glob(f'{EMB_BASE}/{d}/20-seeds/seed_*/data_type*.parquet')):
            df = pd.read_parquet(f, columns=['dicom_id', 'study_id', 'new_insurance_type']).dropna()
            for did, sid, lab in zip(df.dicom_id.astype(str).values, df.study_id.values, df.new_insurance_type.values):
                if did not in seen:
                    seen[did] = (int(lab == 'Private'), int(sid))
        got[enc] = seen

    common = sorted(set(got['rad-dino']) & set(got['medsiglip']))
    assert len(common) == N_POOL, f'expected {N_POOL} common dicom_ids, got {len(common)}'
    y = np.array([got['rad-dino'][k][0] for k in common], dtype=np.int64)
    y_ms = np.array([got['medsiglip'][k][0] for k in common], dtype=np.int64)
    assert np.array_equal(y, y_ms)
    sid = np.array([got['rad-dino'][k][1] for k in common], dtype=np.int64)
    dids = np.array(common)

    meta = pd.read_csv(META_CSV, usecols=['dicom_id', 'subject_id', 'study_id']).drop_duplicates('dicom_id').set_index('dicom_id')
    sub = meta.loc[common, 'subject_id'].to_numpy(np.int64)
    assert len(np.unique(sub)) == N_POOL
    paths = [f'{IMG_ROOT}/p{str(s)[:2]}/p{s}/s{st}/{d}.jpg' for s, st, d in zip(sub, sid, common)]
    return dids, y, sid, paths


def write_labels_and_split(pool_dir, y, sid):
    os.makedirs(pool_dir, exist_ok=True)
    lab_path = os.path.join(pool_dir, 'labels.npz')
    spl_path = os.path.join(pool_dir, 'split.npz')
    if not os.path.exists(lab_path):
        ch = pd.read_csv(CHEX_CSV).drop_duplicates('study_id').set_index('study_id')
        lab = {}
        for key, col in (('pe', 'Pleural Effusion'), ('sd', 'Support Devices')):
            v = ch[col].reindex(sid).values
            lab[key] = np.where(np.isnan(v), 0, v).astype(int)
            lab[key][~np.isin(sid, ch.index.values)] = -1
        pcols = [
            'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
            'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion', 'Lung Opacity',
            'Pleural Effusion', 'Pleural Other', 'Pneumonia', 'Pneumothorax',
        ]
        path = (ch[pcols].reindex(sid).fillna(0).values == 1).any(axis=1).astype(int)
        tmp = lab_path + f'.tmp{os.getpid()}.npz'
        np.savez(tmp, ins=y, pe=lab['pe'], sd=lab['sd'], path=path, study_id=sid)
        os.replace(tmp, lab_path)
    if not os.path.exists(spl_path):
        rs = np.random.RandomState(TEST_SEED)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        nt_pos = int(round(TEST_N * y.mean()))
        te = np.concatenate([rs.choice(pos, nt_pos, replace=False), rs.choice(neg, TEST_N - nt_pos, replace=False)])
        te.sort()
        tr = np.setdiff1d(np.arange(len(y)), te)
        tmp = spl_path + f'.tmp{os.getpid()}.npz'
        np.savez(tmp, test=te, train_pool=tr)
        os.replace(tmp, spl_path)


def extract_encoder_paths(enc_name, sel_paths, batch_size):
    spec = PINNED[enc_name]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev == 'cuda' and torch.cuda.get_device_capability(0)[0] >= 10:
        raise SystemExit(3)
    n_cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', '8'))
    torch.set_num_threads(max(1, n_cpus) if dev == 'cpu' else 1)

    if spec['kind'] == 'timm_vit':
        import timm
        from huggingface_hub import snapshot_download
        rev_got = os.path.basename(snapshot_download(f"timm/{spec['mid']}", local_files_only=True))
        assert rev_got == spec['rev'], f"revision mismatch: {rev_got} vs {spec['rev']}"
        m = timm.create_model(spec['mid'], pretrained=True, num_classes=0).eval().to(dev)
        cfg = timm.data.resolve_data_config({}, model=m)
        tf = timm.data.create_transform(**cfg)

        class DS(torch.utils.data.Dataset):
            def __len__(self): return len(sel_paths)
            def __getitem__(self, i): return tf(Image.open(sel_paths[i]).convert('RGB'))

        dl = torch.utils.data.DataLoader(DS(), batch_size=batch_size, shuffle=False, num_workers=min(4, max(0, n_cpus - 1)))
        chunks = []
        with torch.no_grad():
            for x in dl:
                chunks.append(m.forward_features(x.to(dev))[:, 0].float().cpu().numpy())
        E = np.concatenate(chunks, axis=0).astype(np.float32)
    else:
        from transformers import AutoImageProcessor, AutoModel, SiglipImageProcessor, SiglipVisionModel
        if spec['kind'] == 'hf_siglip':
            proc = SiglipImageProcessor.from_pretrained(spec['mid'], revision=spec['rev'])
            model = SiglipVisionModel.from_pretrained(spec['mid'], revision=spec['rev'], dtype=torch.float32).to(dev).eval()
        else:
            proc = AutoImageProcessor.from_pretrained(spec['mid'], revision=spec['rev'])
            model = AutoModel.from_pretrained(spec['mid'], revision=spec['rev'], dtype=torch.float32).to(dev).eval()

        class DS(torch.utils.data.Dataset):
            def __len__(self): return len(sel_paths)
            def __getitem__(self, i): return Image.open(sel_paths[i]).convert('RGB')

        def collate(ims): return proc(images=ims, return_tensors='pt')['pixel_values']
        dl = torch.utils.data.DataLoader(DS(), batch_size=batch_size, shuffle=False, num_workers=min(4, max(0, n_cpus - 1)), collate_fn=collate)
        chunks = []
        with torch.no_grad():
            for px in dl:
                chunks.append(model(pixel_values=px.to(dev)).pooler_output.float().cpu().numpy())
        E = np.concatenate(chunks, axis=0).astype(np.float32)

    assert E.shape == (len(sel_paths), spec['dim']) and np.isfinite(E).all()
    return E


def rebuild_encoder(pool_dir, enc_name, dids, y, paths, n_shards, shard, assemble, batch_size):
    spec = PINNED[enc_name]
    out_npz = os.path.join(pool_dir, spec['npz'])
    sdir = os.path.join(pool_dir, f'_rebuild_shards_{enc_name}')
    os.makedirs(sdir, exist_ok=True)
    edges = np.linspace(0, N_POOL, n_shards + 1, dtype=int)

    if shard >= 0:
        fn = os.path.join(sdir, f'shard_{shard:02d}.npy')
        if os.path.exists(fn) and np.load(fn, mmap_mode='r').shape == (edges[shard + 1] - edges[shard], spec['dim']):
            print(f'{enc_name} shard {shard}/{n_shards} exists, skipping', flush=True)
            return
        t0 = time.time()
        E = extract_encoder_paths(enc_name, paths[edges[shard]:edges[shard + 1]], batch_size)
        tmp = fn + f'.tmp{os.getpid()}.npy'
        np.save(tmp, E)
        os.replace(tmp, fn)
        print(f'{enc_name} shard {shard}/{n_shards} saved shape={E.shape} ({time.time() - t0:.1f}s)', flush=True)
        if not assemble:
            return

    if not assemble and shard < 0:
        if os.path.exists(out_npz):
            p = np.load(out_npz)
            if p['X'].shape == (N_POOL, spec['dim']) and np.isfinite(p['X']).all():
                print(f'{out_npz} already built, skipping', flush=True)
                return
        for s in range(n_shards):
            rebuild_encoder(pool_dir, enc_name, dids, y, paths, n_shards, s, False, batch_size)

    parts = [np.load(os.path.join(sdir, f'shard_{s:02d}.npy')) for s in range(n_shards)]
    X = np.concatenate(parts, axis=0).astype(np.float32)
    assert X.shape == (N_POOL, spec['dim']) and np.isfinite(X).all()
    tmp_npz = out_npz + f'.tmp{os.getpid()}.npz'
    np.savez(tmp_npz, X=X, y=y, dicom_id=dids)
    os.replace(tmp_npz, out_npz)
    shutil.rmtree(sdir, ignore_errors=True)
    print(f'rebuilt {spec["npz"]} shape={X.shape}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool-dir', default=DEFAULT_POOL_DIR)
    ap.add_argument('--encoder', choices=['medsiglip-v2', 'rad-dino', 'vit-patch32-cls', 'all'], default='all')
    ap.add_argument('--n-shards', type=int, default=10)
    ap.add_argument('--shard', type=int, default=-1)
    ap.add_argument('--assemble', action='store_true')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--smoke', action='store_true', help='Verify 42837 cohort reconstruction + 2-image extraction per encoder in memory')
    a = ap.parse_args()

    dids, y, sid, paths = reconstruct_cohort_from_metadata()
    if a.smoke:
        p_ms = np.load(os.path.join(DEFAULT_POOL_DIR, 'pool_medsiglip.npz'))
        assert np.array_equal(dids, p_ms['dicom_id']) and np.array_equal(y, p_ms['y'])
        for enc in ('medsiglip-v2', 'rad-dino', 'vit-patch32-cls'):
            E2 = extract_encoder_paths(enc, paths[:2], batch_size=2)
            assert E2.shape == (2, PINNED[enc]['dim']) and np.isfinite(E2).all()
            print(f'pool_rebuild smoke {enc}: shape={E2.shape} OK', flush=True)
        print('pool_rebuild --smoke PASS (42,837 cohort matched + all 3 encoders extracted cleanly)', flush=True)
        return

    write_labels_and_split(a.pool_dir, y, sid)
    encs = ['medsiglip-v2', 'rad-dino', 'vit-patch32-cls'] if a.encoder == 'all' else [a.encoder]
    for enc in encs:
        rebuild_encoder(a.pool_dir, enc, dids, y, paths, a.n_shards, a.shard, a.assemble, a.batch)


if __name__ == '__main__':
    main()
