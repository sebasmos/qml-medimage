#!/usr/bin/env python
"""
fp_draws.py -- results/2026-11_favourable_regime_fresh_patients: step 0, run BEFORE the runbook is fixed.  It
verifies how many patients of the 36,837-row training pool and of the fixed 6,000-row test set are in none of
the 20 stored subsets, how many patient-disjoint draws of the stored sizes fit, and writes the draws.

  python fp_draws.py --out_counts fresh_pool_counts.json --out_draws /orcd/pool/005/sebasmos/qfx_controls/fresh_patients/draws.npz

Pool: pool_<encoder>.npz and split.npz of /orcd/pool/005/sebasmos/s5_scale (the pool of results/2026-11_bands_pool:
one row per patient).  Stored subsets: the 20 seed files of each encoder that the stored analysis reads
(qml_exact/data.py::model_path), all of their rows (training, validation and test).
Patient identifiers are read inside the job; only counts are written to the results folder.  The draws (row
numbers of the pool) are per-row data and go outside git.

Draws (fixed rule): the pool rows of the training pool whose patient is in no stored subset are put in a seeded
random order (numpy RandomState 20261120) and cut into consecutive blocks of N_TRAIN rows; the test rows whose
patient is in no stored subset likewise (RandomState 20261121) into blocks of N_TEST rows.  Draw d takes block d of
each.  The number of draws is the number of complete blocks that both give, at most ten.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data  # noqa: E402

S5W = '/orcd/pool/005/sebasmos/s5_scale'
META = '/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-metadata.csv.gz'
ENC = {'medsiglip-448': 'medsiglip', 'rad-dino': 'rad-dino'}     # key of qml_exact/data.py -> pool file of S5
N_TRAIN, N_TEST, MAX_DRAWS = 1896, 237, 10
SEED_TRAIN, SEED_TEST = 20261120, 20261121


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_counts', required=True)
    ap.add_argument('--out_draws', required=True)
    a = ap.parse_args()
    split = np.load(f'{S5W}/split.npz')
    trp, te = split['train_pool'], split['test']
    pools = {m: np.load(f'{S5W}/pool_{e}.npz', allow_pickle=True) for m, e in ENC.items()}
    dic = np.asarray(pools['rad-dino']['dicom_id']).astype(str)
    assert (np.asarray(pools['medsiglip-448']['dicom_id']).astype(str) == dic).all(), 'the two pool files do not list the same images in the same order'
    meta = pd.read_csv(META, usecols=['dicom_id', 'subject_id']).drop_duplicates('dicom_id').set_index('dicom_id')
    sub = meta['subject_id'].reindex(dic).to_numpy()
    assert not pd.isna(sub).any()
    sub = sub.astype(np.int64)
    out = {'pool_rows': int(len(dic)), 'pool_patients': int(len(np.unique(sub))), 'training_pool_rows': int(len(trp)),
           'training_pool_patients': int(len(np.unique(sub[trp]))), 'test_rows': int(len(te)), 'test_patients': int(len(np.unique(sub[te]))),
           'patients_in_both_training_pool_and_test': int(len(np.intersect1d(sub[trp], sub[te])))}
    # ---- the 20 stored subsets of each encoder: every row of every seed file
    stored_sub, sizes, check = {}, {}, {}
    for m in ENC:
        s_all, n_tr, n_te = set(), [], []
        for seed in range(20):
            df = pd.read_parquet(data.model_path(m, seed), columns=['dicom_id', 'subject_id'])
            s_all.update(int(x) for x in df.subject_id.values)
            X, y, _, _ = data.load_xy_model(m, seed)
            X_tr, _, _, _, X_te, _ = data.split_like_qsvm(X, y, seed)
            n_tr.append(len(X_tr))
            n_te.append(len(X_te))
            if seed == 0:                                   # the pool holds the same embedding as the seed file for a shared image
                d0 = pd.read_parquet(data.model_path(m, seed), columns=['dicom_id', 'embedding'])
                pos = pd.Series(np.arange(len(dic)), index=dic).reindex(d0.dicom_id.astype(str).values)
                ok = pos.notna().to_numpy()
                E = np.stack([np.asarray(e, dtype=np.float32) for e in d0.embedding.values[ok]]).reshape(int(ok.sum()), -1)
                P = np.asarray(pools[m]['X'])[pos.to_numpy()[ok].astype(int)].astype(np.float32)
                check[m] = {'rows_of_seed_0': int(len(d0)), 'of_them_in_the_pool': int(ok.sum()), 'embedding_dimension': int(P.shape[1]),
                            'largest_abs_difference_pool_minus_seed_file': float(np.abs(P - E).max())}
        stored_sub[m] = s_all
        sizes[m] = {'training_rows_min': int(min(n_tr)), 'training_rows_max': int(max(n_tr)), 'test_rows_min': int(min(n_te)), 'test_rows_max': int(max(n_te))}
        out[f'stored_patients_{m}'] = int(len(s_all))
    union = stored_sub['medsiglip-448'] | stored_sub['rad-dino']
    out['stored_patients_union_of_both_encoders'] = int(len(union))
    out['stored_subset_sizes'] = sizes
    out['pool_embedding_equals_seed_file'] = check
    stored = np.fromiter(union, dtype=np.int64)
    fresh_tr = trp[~np.isin(sub[trp], stored)]
    fresh_te = te[~np.isin(sub[te], stored)]
    y = np.asarray(pools['rad-dino']['y']).astype(int)
    out.update({'training_pool_rows_in_a_stored_subset': int(len(trp) - len(fresh_tr)), 'training_pool_patients_outside_all_stored_subsets': int(len(np.unique(sub[fresh_tr]))),
                'training_pool_rows_outside_all_stored_subsets': int(len(fresh_tr)), 'test_patients_in_a_stored_subset': int(len(te) - len(fresh_te)),
                'test_patients_outside_all_stored_subsets': int(len(np.unique(sub[fresh_te]))), 'test_rows_outside_all_stored_subsets': int(len(fresh_te)),
                'insurance_label_share_of_class_1_outside_training': float(y[fresh_tr].mean()), 'insurance_label_share_of_class_1_outside_test': float(y[fresh_te].mean()),
                'audit_figures': {'training': 13437, 'test': 2224, 'draws': 7}})
    n_fit_tr, n_fit_te = len(fresh_tr) // N_TRAIN, len(fresh_te) // N_TEST
    n_any = (len(fresh_tr) + len(fresh_te)) // (N_TRAIN + N_TEST)
    n_draws = min(n_fit_tr, n_fit_te, MAX_DRAWS)
    out.update({'draw_training_rows': N_TRAIN, 'draw_test_rows': N_TEST, 'disjoint_training_draws_that_fit': int(n_fit_tr), 'disjoint_test_draws_that_fit': int(n_fit_te),
                'disjoint_draws_that_fit_if_the_partition_of_the_pool_is_ignored': int(n_any), 'draws_used': int(n_draws),
                'training_rows_left_over': int(len(fresh_tr) - n_draws * N_TRAIN), 'test_rows_left_over': int(len(fresh_te) - n_draws * N_TEST)})
    ptr = np.random.RandomState(SEED_TRAIN).permutation(fresh_tr)
    pte = np.random.RandomState(SEED_TEST).permutation(fresh_te)
    tr = np.stack([ptr[d * N_TRAIN:(d + 1) * N_TRAIN] for d in range(n_draws)])
    tes = np.stack([pte[d * N_TEST:(d + 1) * N_TEST] for d in range(n_draws)])
    # ---- checks of disjointness, on patients
    allrows = np.concatenate([tr.ravel(), tes.ravel()])
    pats = sub[allrows]
    out['checks'] = {'patients_in_the_draws': int(len(pats)), 'distinct_patients_in_the_draws': int(len(np.unique(pats))),
                     'patients_of_the_draws_in_a_stored_subset': int(np.isin(pats, stored).sum()),
                     'largest_number_of_patients_shared_by_two_draws': int(max(len(np.intersect1d(sub[np.concatenate([tr[i], tes[i]])], sub[np.concatenate([tr[j], tes[j]])]))
                                                                                for i in range(n_draws) for j in range(i + 1, n_draws))),
                     'patients_shared_by_training_and_test_rows_of_a_draw': int(max(len(np.intersect1d(sub[tr[d]], sub[tes[d]])) for d in range(n_draws)))}
    os.makedirs(os.path.dirname(os.path.abspath(a.out_draws)), exist_ok=True)
    np.savez(a.out_draws, train=tr, test=tes, seed_train=SEED_TRAIN, seed_test=SEED_TEST)
    with open(a.out_counts, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
