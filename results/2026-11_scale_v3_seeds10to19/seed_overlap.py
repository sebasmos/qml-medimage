#!/usr/bin/env python
"""
seed_overlap.py: results/2026-11_scale_v3_seeds10to19, descriptive count (RUNBOOK.md, "Not an
independent replication").  Not a gate.

For each encoder and each of the 20 seed files (the files run.py reads), the image identifiers
(dicom_id) and patient identifiers (subject_id) are read inside the job and only shares are written:
  mean share of rows shared by a pair of seeds, inside seeds 0-9, inside seeds 10-19, across the halves
  (shared identifiers divided by the mean size of the two seeds);
  mean share of the rows of a seed of 10-19 that occur in at least one seed of 0-9;
  number of distinct identifiers over seeds 0-9, 10-19 and 0-19.
No identifier is printed or written.

  python seed_overlap.py --out seed_overlap.csv
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data  # noqa: E402

MODELS = ['medsiglip-448', 'rad-dino', 'vit-patch32-cls']
FIRST, SECOND = list(range(10)), list(range(10, 20))


def pair_share(sets, pairs):
    v = [len(sets[a] & sets[b]) / (0.5 * (len(sets[a]) + len(sets[b]))) for a, b in pairs]
    return float(np.mean(v)), float(np.min(v)), float(np.max(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = []
    for model in MODELS:
        ids = {'dicom_id': {}, 'subject_id': {}}
        n_rows = {}
        for seed in FIRST + SECOND:
            df = pd.read_parquet(data.model_path(model, seed), columns=['dicom_id', 'subject_id'])
            n_rows[seed] = len(df)
            for col in ids:
                ids[col][seed] = set(df[col].astype(str))
        for col, sets in ids.items():
            in_first = set().union(*[sets[s] for s in FIRST])
            in_second = set().union(*[sets[s] for s in SECOND])
            w = pair_share(sets, list(itertools.combinations(FIRST, 2)))
            x = pair_share(sets, list(itertools.combinations(SECOND, 2)))
            c = pair_share(sets, list(itertools.product(FIRST, SECOND)))
            seen = [len(sets[s] & in_first) / len(sets[s]) for s in SECOND]
            rows.append({'model': model, 'identifier': col,
                         'rows_per_seed_min': min(n_rows.values()), 'rows_per_seed_max': max(n_rows.values()),
                         'distinct_per_seed_min': min(len(sets[s]) for s in sets),
                         'distinct_per_seed_max': max(len(sets[s]) for s in sets),
                         'pair_share_inside_0to9_mean': w[0], 'pair_share_inside_0to9_min': w[1], 'pair_share_inside_0to9_max': w[2],
                         'pair_share_inside_10to19_mean': x[0], 'pair_share_inside_10to19_min': x[1], 'pair_share_inside_10to19_max': x[2],
                         'pair_share_across_halves_mean': c[0], 'pair_share_across_halves_min': c[1], 'pair_share_across_halves_max': c[2],
                         'share_of_10to19_rows_in_any_of_0to9_mean': float(np.mean(seen)),
                         'share_of_10to19_rows_in_any_of_0to9_min': float(np.min(seen)),
                         'share_of_10to19_rows_in_any_of_0to9_max': float(np.max(seen)),
                         'distinct_0to9': len(in_first), 'distinct_10to19': len(in_second),
                         'distinct_0to19': len(in_first | in_second)})
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    for _, r in out.iterrows():
        print(f'{r.model} {r.identifier}: rows per seed {r.rows_per_seed_min} to {r.rows_per_seed_max}, distinct per seed '
              f'{r.distinct_per_seed_min} to {r.distinct_per_seed_max}; pair share inside 0-9 {r.pair_share_inside_0to9_mean:.4f}, '
              f'inside 10-19 {r.pair_share_inside_10to19_mean:.4f}, across halves {r.pair_share_across_halves_mean:.4f}; '
              f'share of 10-19 rows in any of 0-9 {r.share_of_10to19_rows_in_any_of_0to9_mean:.4f}; '
              f'distinct 0-9 {r.distinct_0to9}, 10-19 {r.distinct_10to19}, 0-19 {r.distinct_0to19}')


if __name__ == '__main__':
    main()
