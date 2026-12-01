#!/usr/bin/env python
"""fetch_chembl.py -- DYRK1A (CHEMBL2292) IC50 activities from the public ChEMBL web API, cached as CSV.
Public data only. Usage: python fetch_chembl.py OUT_DIR"""
import json
import os
import sys
import time

import pandas as pd
import requests

BASE = 'https://www.ebi.ac.uk'
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)


def fetch(endpoint, params):
    out, url = [], f'{BASE}/chembl/api/data/{endpoint}.json'
    params = dict(params, limit=1000)
    while url:
        for attempt in range(5):
            try:
                r = requests.get(url, params=params, timeout=180)
                r.raise_for_status()
                break
            except Exception as e:  # network hiccup: retry
                print('retry', attempt, type(e).__name__, flush=True)
                time.sleep(5 * (attempt + 1))
        else:
            raise SystemExit('ChEMBL request failed')
        d = r.json()
        key = [k for k in d if k != 'page_meta'][0]
        out += d[key]
        nxt = d['page_meta']['next']
        url = BASE + nxt if nxt else None
        params = None
        print(f'  {endpoint}: {len(out)} / {d["page_meta"]["total_count"]}', flush=True)
    return out


tgt = fetch('target', {'target_chembl_id': 'CHEMBL2292'})
print('target:', [(t['pref_name'], t['organism'], t['target_type']) for t in tgt])
json.dump(tgt, open(os.path.join(OUT, 'target.json'), 'w'))
for st in ('IC50', 'Ki', 'Kd'):
    acts = fetch('activity', {'target_chembl_id': 'CHEMBL2292', 'standard_type': st})
    df = pd.DataFrame(acts)
    keep = [c for c in ['activity_id', 'assay_chembl_id', 'assay_type', 'bao_format', 'bao_label', 'canonical_smiles', 'molecule_chembl_id', 'pchembl_value',
                        'standard_relation', 'standard_units', 'standard_value', 'standard_type', 'target_chembl_id', 'target_organism', 'target_pref_name',
                        'data_validity_comment', 'potential_duplicate', 'document_chembl_id', 'document_year'] if c in df.columns]
    df[keep].to_csv(os.path.join(OUT, f'activities_{st}.csv'), index=False)
    print(st, 'activities:', len(df), 'unique molecules:', df.molecule_chembl_id.nunique(), flush=True)
