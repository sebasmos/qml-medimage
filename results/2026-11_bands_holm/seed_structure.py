#!/usr/bin/env python
"""seed_structure.py: aggregate counts describing the 20 stored seed files (RUNBOOK section 1).
Prints and writes counts only. No identifier, label or embedding value is printed or written.
  python seed_structure.py            -> seed_structure.csv, seed_structure_cross.csv (this folder)
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data  # noqa: E402

data.MODELS['medsiglip-v2'] = (f'{data.BASE}/medsiglip-448-embeddings-v2/20-seeds', 'data_type9')
data.MODELS['vit-b32-timm'] = (f'{data.BASE}/vit-base-patch32-224-embeddings/20-seeds', 'data_type9+cls_embedding')
MODELS = ['medsiglip-v2', 'rad-dino', 'vit-b32-timm']
GROUPS = {'seeds_0_9': range(0, 10), 'seeds_10_19': range(10, 20), 'seeds_0_19': range(0, 20)}


def load(model, seed):
    """Rows as qml_exact.data.load_xy keeps them, with the paper split marked. Identifiers stay in memory."""
    path = data.model_path(model, seed)
    cols = pq.read_schema(path).names
    col = next(c for c in data.INSURANCE_COLS if c in cols)
    df = pd.read_parquet(path, columns=[col, 'subject_id', 'dicom_id'])
    emb_null = pq.read_table(path, columns=['embedding']).column(0).is_null().to_numpy(zero_copy_only=False)
    n_file = len(df)
    df = df[df[col].notna().to_numpy() & ~emb_null].reset_index(drop=True)
    y = LabelEncoder().fit_transform(df[col].astype(str).values)
    idx = np.arange(len(df))
    _, tmp, _, ytmp = train_test_split(idx, y, test_size=0.2, stratify=y, random_state=seed)
    _, te, _, _ = train_test_split(tmp, ytmp, test_size=0.5, stratify=ytmp, random_state=seed)
    part = np.zeros(len(df), dtype=bool)
    part[te] = True
    return dict(n_file=n_file, n=len(df), img=df.dicom_id.astype(str).to_numpy(), sub=df.subject_id.to_numpy(),
                test=part, pos=int(y.sum()), y=y)


def main():
    rows, cross = [], []
    S = {(m, s): load(m, s) for m in MODELS for s in range(20)}
    for m in MODELS:
        for gname, seeds in GROUPS.items():
            D = [S[(m, s)] for s in seeds]
            imgs = [set(d['img']) for d in D]
            subs = [set(d['sub']) for d in D]
            tsub = [set(d['sub'][d['test']]) for d in D]
            ov = [len(a & b) for a, b in itertools.combinations(imgs, 2)]
            ovs = [len(a & b) for a, b in itertools.combinations(subs, 2)]
            all_t = pd.Series(np.concatenate([d['sub'][d['test']] for d in D]))
            vc = all_t.value_counts()
            # test patients that also appear (any split) in another seed file of the group
            reuse = [len(tsub[i] & set().union(*[subs[j] for j in range(len(D)) if j != i])) for i in range(len(D))]
            rows.append(dict(
                encoder=m, group=gname, n_seed_files=len(D),
                rows_min=min(d['n'] for d in D), rows_max=max(d['n'] for d in D), rows_total=sum(d['n'] for d in D),
                rows_dropped_missing=sum(d['n_file'] - d['n'] for d in D),
                distinct_images=len(set().union(*imgs)), distinct_patients=len(set().union(*subs)),
                max_repeated_patients_within_seed=max(d['n'] - len(set(d['sub'])) for d in D),
                max_repeated_images_within_seed=max(d['n'] - len(set(d['img'])) for d in D),
                pair_image_overlap_min=min(ov), pair_image_overlap_mean=round(float(np.mean(ov)), 1), pair_image_overlap_max=max(ov),
                pair_image_overlap_pct_mean=round(100 * float(np.mean(ov)) / np.mean([d['n'] for d in D]), 2),
                pair_patient_overlap_mean=round(float(np.mean(ovs)), 1),
                positives_min=min(d['pos'] for d in D), positives_max=max(d['pos'] for d in D),
                positive_share_mean=round(float(np.mean([d['pos'] / d['n'] for d in D])), 4),
                test_rows_min=min(int(d['test'].sum()) for d in D), test_rows_max=max(int(d['test'].sum()) for d in D),
                test_rows_total=int(sum(d['test'].sum() for d in D)), distinct_test_patients=int(vc.size),
                test_patients_in_test_of_2plus_seeds=int((vc > 1).sum()),
                test_rows_whose_patient_is_in_another_seed_file=int(sum(reuse)),
                test_rows_whose_patient_is_in_another_seed_file_pct=round(100 * sum(reuse) / float(sum(d['test'].sum() for d in D)), 2)))
        A = [S[(m, s)] for s in range(10)]
        B = [S[(m, s)] for s in range(10, 20)]
        ia, ib = set().union(*[set(d['img']) for d in A]), set().union(*[set(d['img']) for d in B])
        sa, sb = set().union(*[set(d['sub']) for d in A]), set().union(*[set(d['sub']) for d in B])
        tb = np.concatenate([d['sub'][d['test']] for d in B])
        ta = set(np.concatenate([d['sub'][d['test']] for d in A]))
        cross.append(dict(
            encoder=m, images_in_both_groups=len(ia & ib), patients_in_both_groups=len(sa & sb),
            images_only_10_19=len(ib - ia), share_of_10_19_images_not_in_0_9_pct=round(100 * len(ib - ia) / len(ib), 2),
            holdout_test_rows=len(tb), holdout_test_rows_patient_anywhere_in_0_9=int(np.isin(tb, list(sa)).sum()),
            holdout_test_rows_patient_in_a_0_9_test_set=int(np.isin(tb, list(ta)).sum()),
            max_symdiff_images_vs_rad_dino_per_seed=max(len(set(S[(m, s)]['img']) ^ set(S[('rad-dino', s)]['img'])) for s in range(20)),
            seeds_with_label_mismatch_vs_rad_dino=sum(
                int(not pd.Series(S[(m, s)]['y'], index=S[(m, s)]['img']).reindex(S[('rad-dino', s)]['img']).fillna(-1).astype(int)
                    .eq(pd.Series(S[('rad-dino', s)]['y'], index=S[('rad-dino', s)]['img'])).all()) for s in range(20))))
    R, X = pd.DataFrame(rows), pd.DataFrame(cross)
    R.to_csv(os.path.join(HERE, 'seed_structure.csv'), index=False)
    X.to_csv(os.path.join(HERE, 'seed_structure_cross.csv'), index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 50)
    print(R.T.to_string())
    print(X.T.to_string())


if __name__ == '__main__':
    main()
