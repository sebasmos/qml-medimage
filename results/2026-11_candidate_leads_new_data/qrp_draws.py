#!/usr/bin/env python
"""
qrp_draws.py -- results/2026-11_candidate_leads_new_data: step 0, run BEFORE the preregistration is fixed.  No fit is made.

It applies the rule of results/2026-11_favourable_regime_fresh_patients/fp_draws.py (same pool, same definition of the
stored subsets, same two seeds, same block sizes; the constants are read from that file) and
  * counts the patients of the pool that are in none of the 20 stored subsets and the patient-disjoint draws that fit
    (at most 20 are taken);
  * compares the draws with the file that fp_draws.py stored (they must be the same rows);
  * builds the two other draw sets of the preregistration: A20 (20 patient-disjoint draws of 237 test patients and a training
    block of 546, the largest block that fits 20 times) and C20 (the same 20 test sets with training sets of 1,896 drawn
    from the new patients outside all test sets, which overlap), and checks them on patients;
  * checks the draws against every type-9 seed file of every encoder folder (the files all stored analyses read), on
    patients, and counts for information how many of the patients are in files of the two other types;
  * checks that the pool gives, for an image that is also in a seed file, the insurance label and the study of the
    seed file (the finding labels are looked up by study), over all 20 seed files of both encoders;
  * counts, per draw and label, the rows with a known label and the positives (aggregates only).

  python qrp_draws.py --out_counts qrp_pool_counts.json

The draws (row numbers of the pool) and the study and patient of every pool row are per-row data: they go to
work/qrp_candidates (outside git).  Only counts are written to the results folder.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import qrp_common as Q

LABELS = ['Lung Opacity', 'Support Devices', 'Cardiomegaly', 'No Finding']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_counts', required=True)
    a = ap.parse_args()
    fp = Q._load('fp_draws_stored', os.path.join(Q.FP, 'fp_draws.py'))
    assert fp.S5W == Q.S5W and fp.META == Q.META
    N_TRAIN, N_TEST, SEED_TRAIN, SEED_TEST = fp.N_TRAIN, fp.N_TEST, fp.SEED_TRAIN, fp.SEED_TEST
    m = Q.source('b')
    data, g2 = m['data'], m['RB'].g2()
    split = np.load(f'{Q.S5W}/split.npz')
    trp, te = split['train_pool'], split['test']
    pools = {k: np.load(os.path.join(Q.S5W, f), allow_pickle=True) for k, f in Q.POOL_FILE.items()}
    dic = np.asarray(pools['rad-dino']['dicom_id']).astype(str)
    assert (np.asarray(pools['medsiglip-448-v2']['dicom_id']).astype(str) == dic).all()
    y_ins = np.asarray(pools['rad-dino']['y']).astype(int)
    assert (np.asarray(pools['medsiglip-448-v2']['y']).astype(int) == y_ins).all()
    meta = pd.read_csv(Q.META, usecols=['dicom_id', 'subject_id', 'study_id']).drop_duplicates('dicom_id').set_index('dicom_id')
    sub = meta['subject_id'].reindex(dic).to_numpy()
    study = meta['study_id'].reindex(dic).to_numpy()
    assert not pd.isna(sub).any() and not pd.isna(study).any()
    sub, study = sub.astype(np.int64), study.astype(np.int64)
    out = {'rule': 'results/2026-11_favourable_regime_fresh_patients/fp_draws.py', 'draw_training_rows': int(N_TRAIN), 'draw_test_rows': int(N_TEST),
           'seed_train': int(SEED_TRAIN), 'seed_test': int(SEED_TEST), 'pool_rows': int(len(dic)), 'pool_patients': int(len(np.unique(sub))),
           'training_pool_rows': int(len(trp)), 'test_rows': int(len(te)),
           'patients_in_both_training_pool_and_test': int(len(np.intersect1d(sub[trp], sub[te])))}
    lab_npz = np.load(f'{Q.S5W}/labels.npz')
    out['study_of_pool_rows_equals_labels_npz'] = bool((lab_npz['study_id'].astype(np.int64) == study).all())
    out['insurance_of_pool_rows_equals_labels_npz'] = bool((lab_npz['ins'].astype(int) == y_ins).all())
    # ---- the stored subsets: every row of the 20 type-9 seed files of the two encoders (the files the 16 cells read)
    pos_of = pd.Series(np.arange(len(dic)), index=dic)
    stored, chk = set(), {}
    for model in Q.POOL_FILE:
        n_rows = n_in_pool = n_ins_diff = n_study_diff = n_sub_diff = 0
        for seed in range(20):
            path = data.model_path(model, seed)
            df = pd.read_parquet(path, columns=[c for c in pq.read_schema(path).names if c != 'embedding'])
            stored.update(int(x) for x in df.subject_id.values)
            col = next(c for c in data.INSURANCE_COLS if c in df.columns)
            pos = pos_of.reindex(df.dicom_id.astype(str).values).to_numpy()
            ok = ~np.isnan(pos)
            p = pos[ok].astype(int)
            n_rows += len(df)
            n_in_pool += int(ok.sum())
            has = df[col].notna().to_numpy()[ok]
            n_ins_diff += int(((df[col].astype(str).to_numpy()[ok] == 'Private').astype(int)[has] != y_ins[p][has]).sum())
            n_study_diff += int((df.study_id.to_numpy()[ok].astype(np.int64) != study[p]).sum())
            n_sub_diff += int((df.subject_id.to_numpy()[ok].astype(np.int64) != sub[p]).sum())
        chk[model] = {'rows_of_the_20_seed_files': n_rows, 'of_them_in_the_pool': n_in_pool, 'insurance_label_differs': n_ins_diff,
                      'study_differs': n_study_diff, 'patient_differs': n_sub_diff}
    out['pool_against_seed_files'] = chk
    out['stored_patients_union_of_both_encoders'] = int(len(stored))
    st = np.fromiter(stored, dtype=np.int64)
    fresh_tr = trp[~np.isin(sub[trp], st)]
    fresh_te = te[~np.isin(sub[te], st)]
    n_fit_tr, n_fit_te = len(fresh_tr) // N_TRAIN, len(fresh_te) // N_TEST
    n_draws = min(n_fit_tr, n_fit_te, Q.MAX_DRAWS)
    out.update({'training_pool_patients_outside_all_stored_subsets': int(len(np.unique(sub[fresh_tr]))), 'test_patients_outside_all_stored_subsets': int(len(np.unique(sub[fresh_te]))),
                'disjoint_training_draws_that_fit': int(n_fit_tr), 'disjoint_test_draws_that_fit': int(n_fit_te),
                'disjoint_draws_that_fit_if_the_partition_of_the_pool_is_ignored': int((len(fresh_tr) + len(fresh_te)) // (N_TRAIN + N_TEST)),
                'draws_used': int(n_draws), 'training_rows_left_over': int(len(fresh_tr) - n_draws * N_TRAIN), 'test_rows_left_over': int(len(fresh_te) - n_draws * N_TEST)})
    ptr = np.random.RandomState(SEED_TRAIN).permutation(fresh_tr)
    pte = np.random.RandomState(SEED_TEST).permutation(fresh_te)
    tr = np.stack([ptr[d * N_TRAIN:(d + 1) * N_TRAIN] for d in range(n_draws)])
    tes = np.stack([pte[d * N_TEST:(d + 1) * N_TEST] for d in range(n_draws)])
    z = np.load(Q.FP_DRAWS)
    out['same_rows_as_the_draws_of_fp_draws'] = bool(z['train'].shape == tr.shape and (z['train'] == tr).all() and z['test'].shape == tes.shape and (z['test'] == tes).all())
    # ---- the 20 draws of family A and of the approximate reading C (rule fixed here, seeds in qrp_common.py)
    fresh_all = np.sort(np.concatenate([fresh_tr, fresh_te]))                 # the split of the pool into its two parts is ignored for these draws
    n_small = Q.N_SMALL
    block = len(fresh_all) // n_small - N_TEST                                # largest training block that fits n_small patient-disjoint draws
    perm = np.random.RandomState(Q.SEED_SMALL).permutation(fresh_all)
    a_te = np.stack([perm[d * N_TEST:(d + 1) * N_TEST] for d in range(n_small)])
    rest = perm[n_small * N_TEST:]
    a_tr = np.stack([rest[d * block:(d + 1) * block] for d in range(n_small)])
    rest_sorted = np.sort(rest)
    c_tr = np.stack([np.random.RandomState(Q.SEED_C + d).choice(rest_sorted, N_TRAIN, replace=False) for d in range(n_small)])
    sets = {'B7': (tr, tes), 'A20': (a_tr, a_te), 'C20': (c_tr, a_te)}
    out['draw_sets'] = {'B7': {'draws': int(n_draws), 'training_rows': int(N_TRAIN), 'test_rows': int(N_TEST), 'rule': 'fp_draws.py: blocks of the training pool and of the test part'},
                        'A20': {'draws': int(n_small), 'training_rows': int(block), 'test_rows': int(N_TEST), 'seed': int(Q.SEED_SMALL), 'new_patients': int(len(fresh_all)),
                                'new_patients_left_over': int(len(fresh_all) - n_small * (block + N_TEST)),
                                'rule': 'seeded random order of all new patients; the first 20 x 237 are the test sets, the following 20 blocks are the training blocks'},
                        'C20': {'draws': int(n_small), 'training_rows': int(N_TRAIN), 'test_rows': int(N_TEST), 'seed': int(Q.SEED_C), 'new_patients_outside_all_test_sets': int(len(rest)),
                                'expected_patients_shared_by_two_training_sets': float(N_TRAIN * N_TRAIN / len(rest)),
                                'rule': 'the test sets of A20; per draw 1,896 training patients drawn without replacement from the new patients outside all 20 test sets'}}
    chk_sets = {}
    for name, (a_, b_) in sets.items():
        k = len(a_)
        pa = [sub[a_[d]] for d in range(k)]
        pb = [sub[b_[d]] for d in range(k)]
        tr_over = [len(np.intersect1d(pa[i], pa[j])) for i in range(k) for j in range(i + 1, k)]
        te_all = np.concatenate(pb)
        chk_sets[name] = {
            'draws': int(k), 'rows_in_the_draws': int(sum(len(x) for x in pa) + len(te_all)), 'distinct_patients_in_the_draws': int(len(np.unique(np.concatenate(pa + pb)))),
            'patients_of_the_draws_in_a_stored_subset': int(np.isin(np.concatenate(pa + pb), st).sum()),
            'distinct_test_patients': int(len(np.unique(te_all))), 'test_patients': int(len(te_all)),
            'largest_number_of_patients_shared_by_two_test_sets': int(max(len(np.intersect1d(pb[i], pb[j])) for i in range(k) for j in range(i + 1, k))),
            'training_patients_that_are_in_any_test_set_of_the_set': int(sum(np.isin(x, te_all).sum() for x in pa)),
            'patients_shared_by_training_and_test_rows_of_a_draw': int(max(len(np.intersect1d(pa[d], pb[d])) for d in range(k))),
            'patients_shared_by_two_training_sets_mean': float(np.mean(tr_over)), 'patients_shared_by_two_training_sets_min': int(min(tr_over)), 'patients_shared_by_two_training_sets_max': int(max(tr_over)),
            'duplicate_patients_inside_a_training_set': int(max(len(x) - len(np.unique(x)) for x in pa))}
    out['checks_by_draw_set'] = chk_sets
    b7 = sub[np.concatenate([tr.ravel(), tes.ravel()])]
    a20 = sub[np.concatenate([a_tr.ravel(), a_te.ravel()])]
    c20 = np.unique(sub[np.concatenate([c_tr.ravel(), a_te.ravel()])])
    out['patients_shared_between_draw_sets'] = {'A20_patients_that_are_in_B7': int(np.isin(a20, b7).sum()), 'A20_patients': int(len(a20)),
                                                'C20_patients_that_are_in_B7': int(np.isin(c20, b7).sum()), 'C20_distinct_patients': int(len(c20))}
    allrows = np.unique(np.concatenate([x.ravel() for pair in sets.values() for x in pair]))
    pats = sub[allrows]
    out['checks'] = {'patients_in_the_draws': int(len(sub[np.concatenate([tr.ravel(), tes.ravel()])])), 'distinct_patients_in_the_draws': int(len(np.unique(b7))),
                     'patients_of_the_draws_in_a_stored_subset': int(np.isin(b7, st).sum()),
                     'largest_number_of_patients_shared_by_two_draws': int(max(len(np.intersect1d(sub[np.concatenate([tr[i], tes[i]])], sub[np.concatenate([tr[j], tes[j]])]))
                                                                                for i in range(n_draws) for j in range(i + 1, n_draws))),
                     'patients_shared_by_training_and_test_rows_of_a_draw': int(max(len(np.intersect1d(sub[tr[d]], sub[tes[d]])) for d in range(n_draws))),
                     'distinct_patients_in_all_three_draw_sets': int(len(pats)), 'of_them_in_a_stored_subset': int(np.isin(pats, st).sum())}
    # ---- every type-9 seed file of every encoder folder, and the two other file types (information)
    by = {}
    files = sorted(glob.glob(os.path.join(data.BASE, '*', '*', 'seed_*', '*.parquet')))
    upat = np.unique(pats)
    for f in files:
        enc = os.path.relpath(f, data.BASE).split(os.sep)[0]
        typ = next((t for t in ('data_type9', 'data_type5', 'data_type11') if t in os.path.basename(f)), 'other')
        r = by.setdefault(f'{enc}|{typ}', {'files': 0, 'files_not_read': 0, 'patients_of_the_draws_in_them': set()})
        try:
            s = pd.read_parquet(f, columns=['subject_id']).subject_id.to_numpy().astype(np.int64)
            r['files'] += 1
            r['patients_of_the_draws_in_them'].update(int(x) for x in upat[np.isin(upat, s)])
        except Exception:
            r['files_not_read'] += 1
    out['draw_patients_in_seed_files_by_folder_and_type'] = {k: {'files': v['files'], 'files_not_read': v['files_not_read'], 'patients_of_the_draws_in_them': len(v['patients_of_the_draws_in_them'])}
                                                             for k, v in sorted(by.items())}
    out['patients_of_the_draws_in_any_type9_seed_file_of_any_encoder'] = int(len(set().union(*[v['patients_of_the_draws_in_them'] for k, v in by.items() if k.endswith('|data_type9')])))
    # ---- outside git: the draws and the identifiers of the pool rows
    os.makedirs(Q.WORK, exist_ok=True)
    np.savez(os.path.join(Q.WORK, 'draws.npz'), **{f'{k}_{part}': v[i] for k, v in sets.items() for i, part in enumerate(('train', 'test'))},
             seed_train=SEED_TRAIN, seed_test=SEED_TEST, seed_small=Q.SEED_SMALL, seed_c=Q.SEED_C)
    np.savez(os.path.join(Q.WORK, 'pool_ids.npz'), study_id=study, subject_id=sub)
    # ---- per draw and label: rows with a known label and positives (the source reader of the finding labels)
    per = []
    for name, (a_, b_) in sets.items():
        labs = [] if name == 'A20' else LABELS                                  # family A is on the insurance label only
        for d in range(len(a_)):
            blocks = [{'X': np.zeros((len(r), 1), dtype=np.float32), 'y': y_ins[r], 'study_id': study[r], 'subject_id': sub[r]} for r in (a_[d], b_[d])]
            per.append({'draw_set': name, 'draw': d, 'label': 'insurance', 'training_rows': int(len(a_[d])), 'training_positives': int(y_ins[a_[d]].sum()), 'test_rows': int(len(b_[d])),
                        'test_positives': int(y_ins[b_[d]].sum()), 'rows_dropped_uncertain': 0, 'rows_dropped_no_match': 0})
            for lab in labs:
                (_, ya, ia), (_, yb, ib) = Q.finding_blocks(g2, blocks, lab)
                per.append({'draw_set': name, 'draw': d, 'label': lab, 'training_rows': int(len(ya)), 'training_positives': int(ya.sum()), 'test_rows': int(len(yb)), 'test_positives': int(yb.sum()),
                            'rows_dropped_uncertain': int(ia['n_uncertain'] + ib['n_uncertain']), 'rows_dropped_no_match': int(ia['n_nomatch'] + ib['n_nomatch'])})
    # ---- class shares of all new patients (rows with a known label), per label
    blk = [{'X': np.zeros((len(fresh_all), 1), dtype=np.float32), 'y': y_ins[fresh_all], 'study_id': study[fresh_all], 'subject_id': sub[fresh_all]}]
    shares = [{'label': 'insurance', 'new_patients_with_a_known_label': int(len(fresh_all)), 'share_of_class_1': float(y_ins[fresh_all].mean())}]
    for lab in LABELS:
        (_, ya, ia), = Q.finding_blocks(g2, blk, lab)
        shares.append({'label': lab, 'new_patients_with_a_known_label': int(len(ya)), 'share_of_class_1': float(ya.mean())})
    out['class_shares_of_all_new_patients'] = shares
    out['per_draw_and_label'] = per
    # ---- the same counts on the stored seed files (seed 0 to 19, source loaders), for the comparison of sizes and class shares
    ref = []
    for model in Q.POOL_FILE:
        acc = {lab: ([], [], [], []) for lab in ['insurance'] + LABELS}
        for seed in range(20):
            for lab in ['insurance'] + LABELS:
                X, y = m['RB'].load_xy(model, seed, lab)
                _, y_tr, _, _, _, y_te = data.split_like_qsvm(np.zeros((len(y), 1)), y, seed)
                for lst, v in zip(acc[lab], (len(y_tr), len(y_te), int(np.sum(y_tr)), int(np.sum(y_te)))):
                    lst.append(v)
                del X
        for lab, (ntr, nte, ptr_, pte_) in acc.items():
            ref.append({'encoder': model, 'label': lab, 'training_rows_min': int(min(ntr)), 'training_rows_max': int(max(ntr)), 'test_rows_min': int(min(nte)), 'test_rows_max': int(max(nte)),
                        'training_share_of_class_1_mean': float(np.sum(ptr_) / np.sum(ntr)), 'test_share_of_class_1_mean': float(np.sum(pte_) / np.sum(nte))})
    out['stored_seed_files_sizes_and_class_shares'] = ref
    with open(a.out_counts, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
