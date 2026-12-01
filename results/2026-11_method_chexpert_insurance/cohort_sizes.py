#!/usr/bin/env python3
"""Size of the second chest radiograph set (infrastructure amendment, 14 Nov 2026).

Counts images, patients and the positive class in the metadata file written by extract.py and writes
cohort_sizes.csv. The counts were stated in the README (from inspect_output.txt) only; no result file is changed.
Counts only: no identifier and no row is printed or written.

    /home/sebasmos/.conda/envs/qml-medimage/bin/python results/2026-11_method_chexpert_insurance/cohort_sizes.py
"""
import csv, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EMB = os.path.expanduser('~/orcd/pool/005/sebasmos/r4_chexpert/embeddings')     # as in run.py

m = np.load(f'{EMB}/meta.npz')
y, pid = m['y'].astype(int), m['patient'].astype(int)
pats, cnt = np.unique(pid, return_counts=True)
const = all(len(set(y[pid == p])) == 1 for p in pats)
ypat = np.array([y[pid == p][0] for p in pats])
rows = [
    ('n_images', len(y), 'records of the test part of the re-split, all used'),
    ('n_patients', len(pats), 'distinct patients'),
    ('n_images_positive', int(y.sum()), 'Private insurance'),
    ('n_images_negative', int((y == 0).sum()), 'Medicare or Medicaid'),
    ('share_images_positive', f'{y.mean():.4f}', 'positive images over all images'),
    ('n_patients_positive', int(ypat.sum()), 'patients with Private insurance'),
    ('share_patients_positive', f'{ypat.mean():.4f}', 'positive patients over all patients'),
    ('n_patients_1_image', int((cnt == 1).sum()), ''),
    ('n_patients_2_images', int((cnt == 2).sum()), ''),
    ('n_patients_3_images', int((cnt == 3).sum()), ''),
    ('n_patients_4_or_more_images', int((cnt >= 4).sum()), ''),
    ('max_images_per_patient', int(cnt.max()), ''),
    ('label_constant_within_patient', int(const), '1 = yes'),
]
with open(os.path.join(HERE, 'cohort_sizes.csv'), 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow(['quantity', 'value', 'definition'])
    w.writerows(rows)
for r in rows:
    print(f'{r[0]:32s} {r[1]}')
