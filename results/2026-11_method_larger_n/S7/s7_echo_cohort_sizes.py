#!/usr/bin/env python3
"""Size of the echocardiography cohort of S7, S9 and F4 (infrastructure amendment, 14 Nov 2026).

Counts studies and patients in the two cohort files written by s7_echo_cohort.py (one per video encoder) and
writes echo_cohort_sizes.csv. The counts were stated in the README and the runbook only; no result file is
changed. Counts only: no identifier and no row is printed or written.

    /home/sebasmos/.conda/envs/qml-medimage/bin/python results/2026-11_method_larger_n/S7/s7_echo_cohort_sizes.py

The cohort files are PhysioNet data and stay on the cluster (s7_lib.WORK7).
"""
import csv, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK7 = os.path.expanduser('~/orcd/pool/s7_scale')
MODELS = ['vjepa2-vitl', 'vjepa2.1-vitl-mimic-pt-100']

rows, ref = [], None
for m in MODELS:
    z = np.load(f'{WORK7}/echo_{m}.npz')
    sub, study, ins, gender, inside = z['subject'], z['study'], z['ins'], z['gender'], z['inside']
    assert len(np.unique(study)) == len(study), 'a study occurs twice'
    pats, cnt = np.unique(sub, return_counts=True)
    key = (sub.tolist(), study.tolist(), ins.tolist())
    if ref is None:
        ref = key
    assert key == ref, 'the two encoder files do not hold the same studies in the same order'
    rows.append(dict(encoder=m, n_studies=len(study), n_patients=len(pats), studies_per_patient=f'{len(study) / len(pats):.4f}',
                     max_studies_per_patient=int(cnt.max()), n_patients_one_study=int((cnt == 1).sum()),
                     n_private=int((ins == 1).sum()), share_private=f'{(ins == 1).mean():.4f}',
                     n_gender_1=int((gender == 1).sum()), n_study_inside_admission=int((inside == 1).sum()),
                     embedding_dim=int(z['X'].shape[1])))
with open(os.path.join(HERE, 'echo_cohort_sizes.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r)
