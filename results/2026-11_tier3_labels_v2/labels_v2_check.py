#!/usr/bin/env python
"""
labels_v2_check.py: step 0 of results/2026-11_tier3_labels_v2 (aggregate counts only).

For every seed 0 to 19 of the clean MedSigLIP folder (key medsiglip-448 = medsiglip-448-embeddings-v2)
and of RAD-DINO: does the type-9 parquet carry the five label columns, how many rows, how many missing
values per label column, the positive share per label, the embedding width, and (per seed) whether the
two encoders hold the same images with the same label values. Reads metadata columns only (plus one
embedding row for the width). Prints and writes counts; no identifier or row value is written.

  python -I labels_v2_check.py [--out label_columns_check.json]
"""
import argparse
import json
import os
import sys

import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data  # noqa: E402

NEED = ['gender', 'age_at_study', 'race', 'hospital_expire_flag', 'ViewPosition']
MODELS = ['medsiglip-448', 'rad-dino']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, 'label_columns_check.json'))
    ap.add_argument('--seeds', default='0-19')
    a = ap.parse_args()
    seeds = data.parse_seeds(a.seeds)
    out = {'folders': {m: data.resolve_model(m)[0] for m in MODELS}, 'need_columns': NEED, 'per_seed': []}
    for seed in seeds:
        rec = {'seed': seed}
        frames = {}
        for m in MODELS:
            path = data.model_path(m, seed)
            pf = pq.ParquetFile(path)
            cols = pf.schema_arrow.names
            have = [c for c in NEED if c in cols]
            meta = pd.read_parquet(path, columns=['dicom_id'] + have)
            width = len(pf.read_row_group(0, columns=['embedding']).column('embedding')[0].as_py())
            r = {'file': os.path.basename(path), 'n_columns': len(cols), 'n_rows': int(len(meta)),
                 'missing_label_columns': [c for c in NEED if c not in cols],
                 'n_missing_values': {c: int(meta[c].isna().sum()) for c in have},
                 'embedding_width': int(width), 'dicom_id_unique': bool(meta.dicom_id.is_unique)}
            pos = {}
            for lab in data.LABEL_LIST:
                if data.LABELS[lab][0] in meta.columns:
                    y, ok = data.make_label(meta, lab)
                    pos[lab] = {'n': int(ok.sum()), 'n_pos': int(y[ok].sum()), 'share': round(float(y[ok].mean()), 4)}
            r['label_balance'] = pos
            rec[m] = r
            frames[m] = meta
        a_, b_ = frames['medsiglip-448'], frames['rad-dino']
        mg = a_.merge(b_, on='dicom_id', how='inner', suffixes=('', '_ref'))
        agree = {}
        for c in NEED:
            if c in a_.columns and c in b_.columns:
                agree[c] = int((mg[c].astype(str) == mg[c + '_ref'].astype(str)).sum())
        rec['cross_encoder'] = {'n_medsiglip': int(len(a_)), 'n_rad_dino': int(len(b_)), 'n_shared_images': int(len(mg)),
                                'label_values_agree_on_shared': agree}
        out['per_seed'].append(rec)
        print(f"seed {seed:2d} | medsiglip-448 rows={rec['medsiglip-448']['n_rows']} cols={rec['medsiglip-448']['n_columns']} "
              f"width={rec['medsiglip-448']['embedding_width']} missing_cols={rec['medsiglip-448']['missing_label_columns']} "
              f"na={sum(rec['medsiglip-448']['n_missing_values'].values())} | rad-dino rows={rec['rad-dino']['n_rows']} "
              f"cols={rec['rad-dino']['n_columns']} width={rec['rad-dino']['embedding_width']} "
              f"missing_cols={rec['rad-dino']['missing_label_columns']} na={sum(rec['rad-dino']['n_missing_values'].values())} "
              f"| shared={len(mg)} agree={agree}", flush=True)
    ok_all = all(not r[m]['missing_label_columns'] for r in out['per_seed'] for m in MODELS)
    out['all_seeds_carry_all_label_columns'] = bool(ok_all)
    with open(a.out, 'w') as f:
        json.dump(out, f, indent=1)
    print('all seeds carry all label columns:', ok_all, '->', a.out)


if __name__ == '__main__':
    main()
