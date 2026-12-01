"""Fix the confirmatory design for seeds 10-19 from seeds 0-9 only (run before any seed 10-19 result exists)."""
import json
import pandas as pd

CL1 = ['linear', 'rbf_scale', 'rbf_cv', 'C_avg', 'C_cka_select', 'C_cka_weight', 'C_cv_select']
CL2 = ['linear', 'rbf_scale', 'rbf_cv', 'C7_avg', 'C7_cka_select', 'C7_cv_select']
out = {}
for stage, f, CL, new in [('stage1', 'all_results.csv', CL1, ('Q8_', 'H_', 'pqk_')), ('stage2', 'scale_all_results.csv', CL2, ('H7_', 'pqk_', 'fid_rule'))]:
    d = pd.read_csv(f)
    d = d[d.seed <= 9]
    bar, delta = {}, {}
    for (model, q), g in d.groupby(['model', 'q']):
        piv = g.pivot(index='seed', columns='method', values='f1')
        m = piv.mean()
        b = max(CL, key=lambda x: m[x])
        bar[f'{model}|{q}'] = b
        for c in piv.columns:
            if c.startswith(new) or c in new:
                delta.setdefault(c, []).append(float(m[c] - m[b]))
    pooled = {k: sum(v) / len(v) for k, v in delta.items()}
    top3 = sorted(pooled, key=pooled.get, reverse=True)[:3]
    out[stage] = {'bar_method_per_cell': bar, 'candidates_top3_by_pooled_delta_seeds_0_9': top3,
                  'pooled_delta_seeds_0_9': {k: round(pooled[k], 5) for k in top3}}
json.dump(out, open('prereg_confirmatory.json', 'w'), indent=1)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'bar_method_per_cell'} for k, v in out.items()}, indent=1))
print('bar per cell, stage 1:', out['stage1']['bar_method_per_cell'])
print('bar per cell, stage 2:', out['stage2']['bar_method_per_cell'])
