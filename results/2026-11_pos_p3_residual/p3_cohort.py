#!/usr/bin/env python
"""p3_cohort.py -- confounder-matched case and control cohorts for results/2026-11_pos_p3_residual (RUNBOOK.md).

Reads the training pool of the larger-cohort round (36,837 rows; the 6,000 fixed test rows are never read here),
joins age, sex and view from the stored seed files and the CheXpert finding labels, keeps one image per patient,
and matches each case to one control with the same sex, the same view (AP or PA) and the same age in whole years.
Writes per-row index files to PRIV (cluster only) and cohort_counts.csv (counts and aggregate AUCs only) here.
Nothing per row is printed."""
import glob
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from p3_lib import BASE, CHEX, FINDINGS, HERE, N_PAIRS_TRAIN, N_PAIRS_VAL, PRIV, S5W, SEED, slug

COLS = ['dicom_id', 'subject_id', 'study_id', 'ViewPosition', 'gender', 'age_at_study']


def main():
    os.makedirs(PRIV, exist_ok=True)
    notes = {}
    pool = np.load(f'{S5W}/pool_rad-dino.npz')
    dic = pool['dicom_id'].astype(str)
    dic2 = np.load(f'{S5W}/pool_medsiglip.npz')['dicom_id'].astype(str)
    assert (dic == dic2).all(), 'row order of the two encoder pools differs'
    lab = np.load(f'{S5W}/labels.npz')
    trp = np.load(f'{S5W}/split.npz')['train_pool']
    frames, skipped = [], 0
    for f in sorted(glob.glob(f'{BASE}/rad-dino-embeddings/20-seeds/seed_*/*.parquet')):
        names = pq.ParquetFile(f).schema_arrow.names
        if not all(c in names for c in COLS):
            skipped += 1
            continue
        frames.append(pd.read_parquet(f, columns=COLS))
    meta = pd.concat(frames, ignore_index=True)
    meta['dicom_id'] = meta['dicom_id'].astype(str)
    meta = meta.drop_duplicates('dicom_id').set_index('dicom_id')
    notes['seed_files_read'], notes['seed_files_skipped'] = len(frames), skipped
    key = pd.Series(dic)
    if not key.isin(meta.index).mean() > 0.5:            # the pool may store the id with a path or an extension
        key = key.str.split('/').str[-1].str.replace('.dcm', '', regex=False).str.replace('.jpg', '', regex=False)
    m = meta.reindex(key.to_numpy()).reset_index(drop=True)
    have = m['subject_id'].notna().to_numpy()
    notes['pool_rows'], notes['pool_rows_with_metadata'] = len(dic), int(have.sum())
    sid_ok = (m['study_id'].to_numpy()[have].astype(np.int64) == lab['study_id'][have])
    notes['study_id_agreement_share'] = float(sid_ok.mean())
    assert sid_ok.mean() > 0.999
    in_train = np.zeros(len(dic), bool)
    in_train[trp] = True
    age = np.floor(pd.to_numeric(m['age_at_study'], errors='coerce').to_numpy())
    view = m['ViewPosition'].astype(str).to_numpy()
    sex = m['gender'].astype(str).to_numpy()
    ok = in_train & have & np.isfinite(age) & np.isin(view, ['AP', 'PA']) & np.isin(sex, ['F', 'M'])
    notes['train_pool_rows'] = int(in_train.sum())
    notes['train_pool_rows_complete_AP_or_PA'] = int(ok.sum())
    rng = np.random.RandomState(SEED)
    cand = rng.permutation(np.flatnonzero(ok))
    subj = m['subject_id'].to_numpy()
    _, first = np.unique(subj[cand].astype(np.int64), return_index=True)
    rows = np.sort(cand[first])                           # one image per patient
    notes['patients_one_image_each'] = int(len(rows))
    ch = pd.read_csv(CHEX).set_index('study_id')
    pos = ch.index.get_indexer(lab['study_id'][rows])
    notes['patients_with_chexpert_row'] = int((pos >= 0).sum())
    a, s, v = age[rows], (sex[rows] == 'F').astype(int), (view[rows] == 'PA').astype(int)
    strata = a.astype(np.int64) * 4 + s * 2 + v
    out = []
    for k, f in enumerate(FINDINGS):
        val = np.full(len(rows), np.nan)
        val[pos >= 0] = ch[f].to_numpy()[pos[pos >= 0]]
        keep = (pos >= 0) & ~(val == -1.0)
        y = (val == 1.0).astype(int)
        r = {'finding': f, 'n_patients': int(keep.sum()), 'n_uncertain_dropped': int(((pos >= 0) & (val == -1.0)).sum()),
             'n_cases': int(y[keep].sum()), 'n_controls': int(keep.sum() - y[keep].sum())}
        Z = np.c_[a, s, v][keep]
        if min(r['n_cases'], r['n_controls']) >= 30:
            p = cross_val_predict(HistGradientBoostingClassifier(max_iter=100, random_state=SEED), Z, y[keep],
                                  cv=StratifiedKFold(3, shuffle=True, random_state=SEED), method='predict_proba')[:, 1]
            r['auc_age_sex_view_before_matching'] = float(roc_auc_score(y[keep], p))
        rf = np.random.RandomState(SEED + 1 + k)
        ca, co = [], []
        for st in np.unique(strata[keep]):
            i1 = np.flatnonzero(keep & (strata == st) & (y == 1))
            i0 = np.flatnonzero(keep & (strata == st) & (y == 0))
            n = min(len(i1), len(i0))
            if n:
                ca.append(rf.permutation(i1)[:n])
                co.append(rf.permutation(i0)[:n])
        ca, co = (np.concatenate(ca), np.concatenate(co)) if ca else (np.array([], int), np.array([], int))
        perm = rf.permutation(len(ca))
        ca, co = ca[perm], co[perm]
        r['n_matched_pairs'] = int(len(ca))
        need = N_PAIRS_TRAIN + N_PAIRS_VAL
        r['included'] = int(len(ca) >= need)
        r['n_pairs_train'], r['n_pairs_val'] = (N_PAIRS_TRAIN, N_PAIRS_VAL) if r['included'] else (0, 0)
        r['n_pairs_reserve_unread'] = int(max(len(ca) - need, 0))
        if r['included']:
            tr = np.r_[ca[:N_PAIRS_TRAIN], co[:N_PAIRS_TRAIN]]                 # cases first, then their controls, same order
            va = np.r_[ca[N_PAIRS_TRAIN:need], co[N_PAIRS_TRAIN:need]]
            fold = np.tile(np.arange(N_PAIRS_TRAIN) % 3, 2)                    # pinned inner folds, pairs kept together
            ytr = np.r_[np.ones(N_PAIRS_TRAIN, int), np.zeros(N_PAIRS_TRAIN, int)]
            yva = np.r_[np.ones(N_PAIRS_VAL, int), np.zeros(N_PAIRS_VAL, int)]
            assert len(np.intersect1d(subj[rows[tr]], subj[rows[va]])) == 0
            assert (a[tr[:N_PAIRS_TRAIN]] == a[tr[N_PAIRS_TRAIN:]]).all() and (s[tr[:N_PAIRS_TRAIN]] == s[tr[N_PAIRS_TRAIN:]]).all()
            assert (v[va[:N_PAIRS_VAL]] == v[va[N_PAIRS_VAL:]]).all()
            np.savez(f'{PRIV}/cohort_{slug(f)}.npz', tr=rows[tr], va=rows[va], ytr=ytr, yva=yva, fold=fold,
                     ztr=np.c_[a, s, v][tr], zva=np.c_[a, s, v][va])
            both = np.r_[tr, va]
            r.update({'matched_mean_age': float(a[both].mean()), 'matched_share_female': float(s[both].mean()),
                      'matched_share_PA': float(v[both].mean())})
        out.append(r)
        print(f"{f}: patients {r['n_patients']} cases {r['n_cases']} matched pairs {r['n_matched_pairs']} included {r['included']}", flush=True)
    df = pd.DataFrame(out)
    for k2, v2 in notes.items():
        df[k2] = v2
    df.to_csv(os.path.join(HERE, 'cohort_counts.csv'), index=False)
    print(notes, flush=True)
    print('cohort done', flush=True)


if __name__ == '__main__':
    main()
