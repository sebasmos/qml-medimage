#!/usr/bin/env python
"""p5_cohort.py -- cohorts of results/2026-11_pos_p5_density (RUNBOOK.md).

Reads the training pool of the larger-cohort round (36,837 rows, one image per patient; the 6,000 fixed test rows are
never read here), joins age and view from the stored seed files and the CheXpert finding labels.  Writes per-row index
files to PRIV (cluster only) and cohort_counts.csv (counts and shares only) here.  Nothing per row is printed."""
import glob
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from p5_lib import (AGE_HI, AGE_LO, AGE_OLD, BASE, CHEX, FINDINGS, HERE, N_SHIFT_IN, N_SHIFT_OOD, N_SHIFT_TRAIN, N_TRAIN,
                    N_VAL, PRIV, S5W, SEED, slug)

COLS = ['dicom_id', 'subject_id', 'study_id', 'ViewPosition', 'gender', 'age_at_study']


def main():
    os.makedirs(PRIV, exist_ok=True)
    dic = np.load(f'{S5W}/pool_rad-dino.npz')['dicom_id'].astype(str)
    dic2 = np.load(f'{S5W}/pool_medsiglip.npz')['dicom_id'].astype(str)
    assert (dic == dic2).all(), 'row order of the two encoder pools differs'
    lab = np.load(f'{S5W}/labels.npz')
    trp = np.load(f'{S5W}/split.npz')['train_pool']
    frames = []
    for f in sorted(glob.glob(f'{BASE}/rad-dino-embeddings/20-seeds/seed_*/*.parquet')):
        names = pq.ParquetFile(f).schema_arrow.names
        if all(c in names for c in COLS):
            frames.append(pd.read_parquet(f, columns=COLS))
    meta = pd.concat(frames, ignore_index=True)
    meta['dicom_id'] = meta['dicom_id'].astype(str)
    meta = meta.drop_duplicates('dicom_id').set_index('dicom_id')
    m = meta.reindex(dic).reset_index(drop=True)
    have = m['subject_id'].notna().to_numpy()
    assert (m['study_id'].to_numpy()[have].astype(np.int64) == lab['study_id'][have]).mean() > 0.999
    in_train = np.zeros(len(dic), bool)
    in_train[trp] = True
    age = np.floor(pd.to_numeric(m['age_at_study'], errors='coerce').to_numpy())
    view = m['ViewPosition'].astype(str).to_numpy()
    subj = m['subject_id'].to_numpy()
    ok = in_train & have & np.isfinite(age) & np.isin(view, ['AP', 'PA'])
    assert len(np.unique(subj[ok])) == ok.sum(), 'more than one image per patient'
    base = {'train_pool_rows': int(in_train.sum()), 'rows_with_age_and_AP_or_PA': int(ok.sum()),
            'patients': int(len(np.unique(subj[ok])))}
    ch = pd.read_csv(CHEX).set_index('study_id')
    pos = ch.index.get_indexer(lab['study_id'])
    out = []

    def desc(rows):
        return {'mean_age': float(age[rows].mean()), 'share_PA': float((view[rows] == 'PA').mean())}

    for k, f in enumerate(FINDINGS):
        val = np.full(len(dic), np.nan)
        val[pos >= 0] = ch[f].to_numpy()[pos[pos >= 0]]
        keep = ok & (pos >= 0) & ~(val == -1.0)
        y = (val == 1.0).astype(int)
        rng = np.random.RandomState(SEED + 1 + k)
        perm = rng.permutation(np.flatnonzero(keep))
        tr, va = perm[:N_TRAIN], perm[N_TRAIN:N_TRAIN + N_VAL]
        ytr, yva = y[tr], y[va]
        fold = np.empty(N_TRAIN, int)                       # pinned inner folds, stratified: i mod 3 inside each class
        for c in (0, 1):
            i = np.flatnonzero(ytr == c)
            fold[i] = np.arange(len(i)) % 3
        assert len(np.intersect1d(subj[tr], subj[va])) == 0
        np.savez(f'{PRIV}/cohort_clf_{slug(f)}.npz', tr=tr, va=va, ytr=ytr, yva=yva, fold=fold)
        r = {'cell': f'clf_{slug(f)}', 'eligible_rows': int(keep.sum()), 'uncertain_dropped': int((ok & (val == -1.0)).sum()),
             'n_train': len(tr), 'n_val': len(va), 'prevalence_train': float(ytr.mean()), 'prevalence_val': float(yva.mean()),
             'n_reserve_unread': int(keep.sum() - N_TRAIN - N_VAL)}
        r.update({f'train_{a}': b for a, b in desc(tr).items()})
        r.update({f'val_{a}': b for a, b in desc(va).items()})
        out.append(r)
    band = ok & (age >= AGE_LO) & (age <= AGE_HI)
    # view shift: training and in-distribution rows PA, shifted rows AP, all inside the same age band
    rng = np.random.RandomState(SEED + 11)
    pa = rng.permutation(np.flatnonzero(band & (view == 'PA')))
    ap = rng.permutation(np.flatnonzero(band & (view == 'AP')))
    spec = {'view_pa_to_ap': (pa, ap)}
    # age shift: all rows AP; training and in-distribution rows aged AGE_LO..AGE_HI, shifted rows aged AGE_OLD or more
    rng = np.random.RandomState(SEED + 12)
    ad = rng.permutation(np.flatnonzero(band & (view == 'AP')))
    old = rng.permutation(np.flatnonzero(ok & (age >= AGE_OLD) & (view == 'AP')))
    spec['age_adult_to_85plus'] = (ad, old)
    for name, (a, b) in spec.items():
        assert len(a) >= N_SHIFT_TRAIN + N_SHIFT_IN and len(b) >= N_SHIFT_OOD, (name, len(a), len(b))
        tr, vin, vood = a[:N_SHIFT_TRAIN], a[N_SHIFT_TRAIN:N_SHIFT_TRAIN + N_SHIFT_IN], b[:N_SHIFT_OOD]
        np.savez(f'{PRIV}/cohort_shift_{name}.npz', tr=tr, vin=vin, vood=vood)
        r = {'cell': f'shift_{name}', 'eligible_rows': int(len(a)), 'eligible_shifted_rows': int(len(b)), 'n_train': len(tr),
             'n_val_in_distribution': len(vin), 'n_val_shifted': len(vood)}
        r.update({f'train_{k2}': v2 for k2, v2 in desc(tr).items()})
        r.update({f'val_{k2}': v2 for k2, v2 in desc(vin).items()})
        r.update({f'shifted_{k2}': v2 for k2, v2 in desc(vood).items()})
        out.append(r)
    df = pd.DataFrame(out)
    for k2, v2 in base.items():
        df[k2] = v2
    df.to_csv(os.path.join(HERE, 'cohort_counts.csv'), index=False)
    print(df[['cell', 'n_train']].to_string(index=False), flush=True)
    print(base, flush=True)
    print('cohort done', flush=True)


if __name__ == '__main__':
    main()
