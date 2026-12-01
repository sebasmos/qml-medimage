#!/usr/bin/env python
"""curate.py -- DYRK1A dataset from public ChEMBL data, following the curation described for the replicated work:
IC50 only, single protein assays, duplicates removed, structures validated, pIC50 >= 6.0 = active; RDKit descriptors.
Public data only.  Usage: python curate.py RAW_DIR OUT_DIR [--n 0]"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
RAW, OUT = sys.argv[1], sys.argv[2]
LIMIT = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 0
os.makedirs(OUT, exist_ok=True)

act = pd.read_csv(os.path.join(RAW, 'activities_IC50.csv'))
steps = []


def log(label, x, key='molecule_chembl_id'):
    steps.append(dict(step=label, rows=int(len(x)), molecules=int(x[key].nunique())))
    print(f'{label:<58} rows {len(x):5d} molecules {x[key].nunique():5d}', flush=True)


x = act; log('IC50 rows (ChEMBL release as fetched)', x)
x = x[(x.standard_relation == '=') & (x.standard_units == 'nM') & (x.standard_value > 0)]; log("relation '=' in nM", x)
x = x[x.bao_label == 'single protein format']; log('single protein assay format', x)
x = x[x.data_validity_comment.isna()]; log('no data validity comment', x)

lfc, unch = rdMolStandardize.LargestFragmentChooser(), rdMolStandardize.Uncharger()


def standardise(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(unch.uncharge(lfc.choose(m)))
    except Exception:
        return None


x = x.copy()
x['smiles'] = x.canonical_smiles.map(standardise)
x = x[x.smiles.notna()]; log('valid structures (largest fragment, neutralised)', x)
x['pIC50'] = 9.0 - np.log10(x.standard_value.astype(float))
g = x.groupby('smiles').agg(pIC50=('pIC50', 'median'), n_measurements=('pIC50', 'size'), spread=('pIC50', lambda v: float(v.max() - v.min())),
                            chembl_id=('molecule_chembl_id', 'first')).reset_index()
steps.append(dict(step='duplicates merged (median pIC50 per standardised structure)', rows=int(len(x)), molecules=int(len(g))))
print(f'{"duplicates merged (median pIC50)":<58} molecules {len(g):5d}', flush=True)
conflict = g.spread > 1.0
steps.append(dict(step='of which with conflicting measurements (spread > 1 log unit), kept', rows=int(conflict.sum()), molecules=int(conflict.sum())))
g['active'] = (g.pIC50 >= 6.0).astype(int)
print('active fraction (pIC50 >= 6.0): %.3f; molecules with more than one measurement: %d; conflicting (>1 log unit): %d' % (g.active.mean(), int((g.n_measurements > 1).sum()), int(conflict.sum())), flush=True)
if LIMIT:
    g = g.iloc[:LIMIT].copy()

# ---- descriptors: all RDKit 2D descriptors plus 3D shape descriptors of a seeded conformer
t0 = time.time()
rows, bad = [], 0
for i, r in g.iterrows():
    m = Chem.MolFromSmiles(r.smiles)
    d = dict(Descriptors.CalcMolDescriptors(m))
    try:
        mh = Chem.AddHs(m)
        if AllChem.EmbedMolecule(mh, randomSeed=42, maxAttempts=50) == 0:
            try:
                AllChem.MMFFOptimizeMolecule(mh, maxIters=500)
            except Exception:
                pass
            d.update(PMI1=rdMolDescriptors.CalcPMI1(mh), PMI2=rdMolDescriptors.CalcPMI2(mh), PMI3=rdMolDescriptors.CalcPMI3(mh),
                     NPR1=rdMolDescriptors.CalcNPR1(mh), NPR2=rdMolDescriptors.CalcNPR2(mh), RadiusOfGyration=rdMolDescriptors.CalcRadiusOfGyration(mh),
                     SpherocityIndex=rdMolDescriptors.CalcSpherocityIndex(mh), Asphericity=rdMolDescriptors.CalcAsphericity(mh), Eccentricity=rdMolDescriptors.CalcEccentricity(mh))
        else:
            bad += 1
    except Exception:
        bad += 1
    rows.append(d)
    if len(rows) % 100 == 0:
        print(f'  descriptors {len(rows)} / {len(g)} ({time.time() - t0:.0f}s)', flush=True)
D = pd.DataFrame(rows)
D = D.replace([np.inf, -np.inf], np.nan)
n_before = D.shape[1]
D = D.loc[:, D.isna().mean() < 0.05]                       # drop descriptors that failed for more than 5 percent of molecules
D = D.loc[:, D.std(skipna=True) > 0]                       # drop constant descriptors
keep = D.notna().all(axis=1)
steps.append(dict(step='descriptors', rows=int(D.shape[1]), molecules=int(keep.sum())))
print(f'descriptors: {n_before} computed, {D.shape[1]} kept; conformer failures {bad}; molecules with a complete descriptor row {int(keep.sum())} / {len(D)}', flush=True)
g = g[keep.values].reset_index(drop=True); D = D[keep.values].reset_index(drop=True)
g.to_csv(os.path.join(OUT, 'dyrk1a_curated.csv'), index=False)
D.to_csv(os.path.join(OUT, 'dyrk1a_descriptors.csv.gz'), index=False)
json.dump(dict(steps=steps, active_fraction=float(g.active.mean()), n=int(len(g)), n_descriptors=int(D.shape[1]), rdkit=Chem.rdBase.rdkitVersion), open(os.path.join(OUT, 'curation_counts.json'), 'w'), indent=1)
print('final:', len(g), 'molecules,', D.shape[1], 'descriptors, active fraction %.3f' % g.active.mean())
