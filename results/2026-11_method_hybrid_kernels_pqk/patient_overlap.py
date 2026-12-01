#!/usr/bin/env python
"""
patient_overlap.py -- how many patients, studies and images do the 20 seed files of an encoder share? (the README says the seed-level tests treat the 20 splits as exchangeable and that the splits
are close to but not exactly independent; this script gives the figure that sentence rests on.)

For every ordered pair of seed files (s, t), s != t: the share of the patients (subject_id), studies (study_id) and images (dicom_id) of file s that also occur in file t. Reported: the mean,
minimum and maximum over the 380 ordered pairs, per encoder, and the number of distinct patients per file. Counts and shares only; no identifier is printed or stored (PhysioNet DUA).

  python patient_overlap.py            # writes patient_overlap.txt next to the script
"""
import os
import sys

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as s1  # noqa: E402,F401  (registers the model names of the experiments)
from qml_exact import data  # noqa: E402

COLS = ('subject_id', 'study_id', 'dicom_id')
OUT = []
REPEATED = {'files': 0, 'repeated': 0}


def say(s=''):
    print(s, flush=True)
    OUT.append(s)


say('Patient, study and image overlap between the 20 seed files (data type 9) of each encoder.')
say('Share of the identifiers of seed file s that also occur in seed file t, over the 380 ordered pairs s != t (aggregates only).')
say()
say('| encoder | identifier | rows per file | distinct per file (mean) | shared share, mean | min | max |')
say('|---|---|---|---|---|---|---|')
for model in ('rad-dino', 'medsiglip-448-v2'):
    ids = {c: {} for c in COLS}
    rows = []
    for seed in range(20):
        path = data.model_path(model, seed)
        names = pq.ParquetFile(path).schema.names
        t = pq.read_table(path, columns=[c for c in COLS if c in names]).to_pandas()
        rows.append(len(t))
        REPEATED['files'] += 1
        REPEATED['repeated'] += int(t['subject_id'].nunique() < len(t)) if 'subject_id' in t.columns else 0
        for c in t.columns:
            ids[c][seed] = set(t[c].astype(str))
    for c in COLS:
        if not ids[c]:
            continue
        sh = np.array([len(ids[c][s] & ids[c][t]) / len(ids[c][s]) for s in range(20) for t in range(20) if s != t])
        say(f'| {model} | {c} | {int(np.mean(rows))} | {np.mean([len(ids[c][s]) for s in range(20)]):.0f} | {100 * sh.mean():.1f}% | {100 * sh.min():.1f}% | {100 * sh.max():.1f}% |')
say()
say(f"Seed files in which one patient (subject_id) occurs in more than one row, so that the same patient could sit in the training and the test rows of one split: {REPEATED['repeated']} of {REPEATED['files']}.")
say()
say('A share of a few percent means that two seeds draw mostly different patients: the 20 splits are close to independent but not exactly so, which is how the seed-level tests treat them.')
open(os.path.join(HERE, 'patient_overlap.txt'), 'w').write('\n'.join(OUT) + '\n')
