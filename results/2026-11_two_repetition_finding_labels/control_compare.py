#!/usr/bin/env python
"""control_compare.py: same-node control of the smoke reproduction (RUNBOOK amendment 1). One stored unit fitted on
one node by (a) the stored script of results/2026-11_bands_two_repetition, unchanged, (b) run.py of this folder and
(c) run.py of results/2026-11_bands_two_repetition_widegrid (transductive arm, rows on the stored grids), compared
with each other, with the stored unit and with the smoke unit. Aggregates only: differences of F1 and AUC, numbers of
differing test predictions, largest difference of a decision value.

  python control_compare.py <root of the control folders> <encoder> <q> <seed>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
root, model, q, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
name = f'{model}_q{q}_s{seed}'
P = '/orcd/pool/005/sebasmos'
SRC = {'stored script, control node': (f'{root}/stored/units/{name}.csv', f'{root}/stored_private/{name}.npz', None),
       'run.py of this folder, control node': (f'{root}/d1/work/insurance/units/{name}.csv', f'{root}/d1/private/insurance/{name}.npz', None),
       'run.py of the wide-grid folder, control node': (f'{root}/d2/work/units/transductive/{name}.csv', f'{root}/d2/private/transductive/{name}.npz', 'd2'),
       'stored unit (15 Nov 2026)': (f'{P}/qr2_bands/units/{name}.csv', f'{P}/data_private/bands_r2/{name}.npz', None),
       'smoke unit of this folder': (f'{P}/qfl_two_rep/d1_smoke/work/insurance/units/{name}.csv', f'{P}/qfl_two_rep/d1_smoke/private/insurance/{name}.npz', None),
       'smoke unit of the wide-grid folder': (f'{P}/qfl_two_rep/d2_smoke/work/units/transductive/{name}.csv', f'{P}/qfl_two_rep/d2_smoke/private/transductive/{name}.npz', 'd2')}
D2 = {'r2_tuned': 'q_rep', 'r2_tuned_base': 'q_base', 'r2_C1': 'qsvm_bal', 'svm_rbf_cv': 'rbf_rep', 'svm_linear_bal': 'svm_linear_bal', 'svm_rbf_bal': 'svm_rbf_bal'}
MODELS = ['r1_C1', 'r2_C1', 'r2_tuned', 'r2_tuned_base', 'svm_linear_bal', 'svm_rbf_bal', 'svm_rbf_cv']
data = {}
for k, (csv, npz, kind) in SRC.items():
    if os.path.exists(csv) and os.path.exists(npz):
        data[k] = (pd.read_csv(csv).set_index('classifier'), np.load(npz), kind)
rows = []
keys = list(data)
for i, a in enumerate(keys):
    for b in keys[i + 1:]:
        (ua, za, ka), (ub, zb, kb) = data[a], data[b]
        assert np.array_equal(za['subject'], zb['subject']) and np.array_equal(za['y'], zb['y'])
        for m in MODELS:
            na, nb = (D2.get(m) if ka else m), (D2.get(m) if kb else m)
            if na is None or nb is None or na not in ua.index or nb not in ub.index:
                continue
            ra, rb = ua.loc[na], ub.loc[nb]
            rows.append(dict(unit=name, first=a, second=b, model=m, host_first=ra.host, host_second=rb.host, cpu_first=ra.cpu, cpu_second=rb.cpu,
                             abs_diff_f1=abs(ra.test_f1 - rb.test_f1), abs_diff_auc=abs(ra.test_auc - rb.test_auc),
                             test_predictions_differing=int((za['pred_' + na] != zb['pred_' + nb]).sum()), test_rows=int(len(za['y'])),
                             max_abs_diff_decision_value=float(np.abs(za['score_' + na] - zb['score_' + nb]).max()),
                             same_pick=bool(np.isclose(float(ra.C), float(rb.C)) and str(ra.bw_label) == str(rb.bw_label)) if m in ('r2_tuned', 'r2_tuned_base', 'svm_rbf_cv') else ''))
R = pd.DataFrame(rows)
out = os.path.join(HERE, 'control_same_node.csv')
R.to_csv(out, mode='a', header=not os.path.exists(out), index=False)
pd.set_option('display.width', 280, 'display.max_columns', 30, 'display.max_colwidth', 46)
print(R.drop(columns=['cpu_first', 'cpu_second']).to_string())
print(R[['host_first', 'cpu_first']].drop_duplicates().to_string()); print(R[['host_second', 'cpu_second']].drop_duplicates().to_string())
