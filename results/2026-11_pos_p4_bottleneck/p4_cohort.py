#!/usr/bin/env python
"""p4_cohort.py -- few-shot cohorts for results/2026-11_pos_p4_bottleneck (RUNBOOK.md).

Reads the training pool of the larger-cohort round (36,837 rows; the 6,000 fixed test rows are never read here), joins the
CheXpert finding labels, keeps one image per patient and, per finding, fixes a balanced validation set and N_DRAWS balanced
training draws.  Per-row index files go to PRIV (cluster only); cohort_counts.csv holds counts only.  Nothing per row is printed."""
import os

import numpy as np
import pandas as pd

from p4_lib import CHEX, FINDINGS, HERE, MIN_CASES, N_DRAWS, N_VAL, NS, PRIV, S5W, SEED, slug


def main():
    os.makedirs(PRIV, exist_ok=True)
    dic = np.load(f'{S5W}/pool_rad-dino.npz')['dicom_id'].astype(str)
    dic2 = np.load(f'{S5W}/pool_medsiglip.npz')['dicom_id'].astype(str)
    assert (dic == dic2).all(), 'row order of the two encoder pools differs'
    study = np.load(f'{S5W}/labels.npz')['study_id']
    sp = np.load(f'{S5W}/split.npz')
    trp, te = sp['train_pool'], sp['test']
    ch = pd.read_csv(CHEX).drop_duplicates('study_id').set_index('study_id')
    pos = ch.index.get_indexer(study)
    subj = np.full(len(study), -1, dtype=np.int64)
    subj[pos >= 0] = ch['subject_id'].to_numpy()[pos[pos >= 0]]
    notes = {'pool_rows': len(study), 'pool_rows_with_chexpert_row': int((pos >= 0).sum()), 'train_pool_rows': len(trp)}
    te_subj = set(subj[te][subj[te] >= 0].tolist())
    in_train = np.zeros(len(study), bool)
    in_train[trp] = True
    ok = in_train & (pos >= 0)
    notes['train_pool_patients_also_in_test_rows'] = int(len(set(subj[ok].tolist()) & te_subj))
    ok &= ~np.isin(subj, list(te_subj))                    # no patient of the fixed test rows, whatever the stored split says
    rng = np.random.RandomState(SEED)
    cand = rng.permutation(np.flatnonzero(ok))
    _, first = np.unique(subj[cand], return_index=True)
    rows = np.sort(cand[first])                            # one image per patient
    notes['patients_one_image_each'] = int(len(rows))
    half = max(NS) // 2
    out = []
    for k, f in enumerate(FINDINGS):
        val = ch[f].to_numpy()[pos[rows]]
        keep = ~(val == -1.0)
        y = (val == 1.0).astype(int)
        r = {'finding': f, 'n_patients': int(keep.sum()), 'n_uncertain_dropped': int((~keep).sum()),
             'n_cases': int(y[keep].sum()), 'n_controls': int(keep.sum() - y[keep].sum())}
        r['included'] = int(r['n_cases'] >= MIN_CASES)
        if r['included']:
            rf = np.random.RandomState(SEED + 1 + k)
            ca = rf.permutation(rows[keep & (y == 1)])
            co = rf.permutation(rows[keep & (y == 0)])
            va = np.r_[ca[:N_VAL], co[:N_VAL]]
            yva = np.r_[np.ones(N_VAL, int), np.zeros(N_VAL, int)]
            ca, co = ca[N_VAL:], co[N_VAL:]
            tr = np.stack([np.r_[rf.permutation(ca)[:half], rf.permutation(co)[:half]] for _ in range(N_DRAWS)])
            assert len(np.intersect1d(subj[va], subj[tr.ravel()])) == 0
            assert len(np.unique(subj[va])) == len(va)
            np.savez(f'{PRIV}/cohort_{slug(f)}.npz', va=va, yva=yva, tr=tr, half=half)
            r.update({'n_val_cases': N_VAL, 'n_val_controls': N_VAL, 'n_train_candidates_cases': int(len(ca)),
                      'n_train_candidates_controls': int(len(co)), 'n_draws': N_DRAWS, 'train_rows_per_draw': '|'.join(map(str, NS)),
                      'mean_share_of_cases_shared_by_two_draws': float(np.mean([len(np.intersect1d(tr[a, :half], tr[b, :half])) / half
                                                                                for a in range(N_DRAWS) for b in range(a)]))})
        out.append(r)
        print(f"{f}: patients {r['n_patients']} cases {r['n_cases']} included {r['included']}", flush=True)
    df = pd.DataFrame(out)
    for k2, v2 in notes.items():
        df[k2] = v2
    df.to_csv(os.path.join(HERE, 'cohort_counts.csv'), index=False)
    print(notes, flush=True)
    print('cohort done', flush=True)


if __name__ == '__main__':
    main()
