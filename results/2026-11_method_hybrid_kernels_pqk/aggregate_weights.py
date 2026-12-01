#!/usr/bin/env python
"""aggregate_weights.py -- what the hybrid set HB actually uses (the issue asks to report the learned or selected weights): for the main label, full training size (parts_b), the
weight of every member of HB under the three rules that learn or select, averaged over the 20 seeds and the q cells of a regime (for a selection rule the entry is the share of
runs in which the kernel was picked, since its weight vector is one-hot). Quantum members: fid_cv, fid_exp, pqk_cv, pqk_rule; classical members: rbf_g0.25, rbf_g1, rbf_g4.
For alignf the stored weights are rounded and members below 0.02 are not stored, so the weights of a run are renormalised to sum to 1.
Writes weights_summary.csv (means over seeds and q) and weights_per_seed.csv (the weights or one-hot picks of every run: kernel-combination coefficients, no patient-level values)."""
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REG = {'q 4-12': [4, 8, 12], 'q 64-256': [64, 128, 256]}
MEMBERS = ['fid_cv', 'fid_exp', 'pqk_cv', 'pqk_rule', 'rbf_g0.25', 'rbf_g1', 'rbf_g4']
QUANTUM = ('fid_cv', 'fid_exp', 'pqk_cv', 'pqk_rule')
RULES = [('alignf', 'HB_alignf'), ('cka_select', 'HB_cka_select'), ('cv_select', 'HB_cv_select')]
rows = []
for f in sorted(glob.glob(os.path.join(HERE, 'parts_b', 'res_*_insurance_none_n0_d0_s*.csv'))):
    d = pd.read_csv(f)
    d = d[(d.label == 'insurance') & (d.planted == 'none') & (d.ntrain >= 1800)]
    if not len(d):
        continue
    model, q, seed = d.model.iloc[0], int(d.q.iloc[0]), int(d.seed.iloc[0])
    for rule, m in RULES:
        r = d[d.method == m]
        if not len(r):
            continue
        w = {k: float(v) for k, v in json.loads(r.detail.iloc[0]).items()}
        tot = sum(w.values())
        w = {k: v / tot for k, v in w.items()}
        rows.append(dict(model=model, q=q, seed=seed, rule=rule, **{k: w.get(k, 0.0) for k in MEMBERS}, quantum=sum(w.get(k, 0.0) for k in QUANTUM)))
R = pd.DataFrame(rows)
# per-seed weights of every run (the issue asks for them per seed): kernel-combination coefficients of the hybrid set, no patient-level values
P = R.sort_values(['model', 'q', 'seed', 'rule']).round(4)
P.to_csv(os.path.join(HERE, 'weights_per_seed.csv'), index=False)
out = []
for reg, qs in REG.items():
    for mdl in ['medsiglip-448-v2', 'rad-dino']:
        for rule, _ in RULES:
            g = R[(R.model == mdl) & R.q.isin(qs) & (R.rule == rule)]
            if not len(g):
                continue
            out.append(dict(model=mdl, regime=reg, rule=rule, runs=len(g), **{k: round(float(g[k].mean()), 3) for k in MEMBERS}, quantum_share=round(float(g.quantum.mean()), 3),
                            runs_quantum_over_half=round(float((g.quantum > 0.5).mean()), 3), runs_quantum_zero=round(float((g.quantum < 1e-9).mean()), 3)))
O = pd.DataFrame(out)
O.to_csv(os.path.join(HERE, 'weights_summary.csv'), index=False)
print(O.to_string(index=False))
