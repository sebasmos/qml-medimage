#!/usr/bin/env python3
"""
mlx_grid.py -- results/2026-11_favourable_regime_comparators_mlp_ext: the ladders of the stored perceptron run
extended by three further values beyond the two ends that its stage 3 still hits, and the stored widening rule
applied to them (RUNBOOK.md, section 3).  Standard library only.

The ladders, the rule and every helper are those of qcp_grid.py of
results/2026-11_favourable_regime_comparators_mlp, imported without change; this file only appends the new
ladder values and raises the stage limit from 3 to 6.

  python3 mlx_grid.py stage4      the grid of stage 4 by the rule, from the stored stage 3 picks (all 200 units)
  python3 mlx_grid.py show        the extended ladders
"""
import csv
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MLP = os.path.join(os.path.dirname(HERE), '2026-11_favourable_regime_comparators_mlp')
sys.path.insert(0, MLP)
import qcp_grid as G  # noqa: E402

# Three further steps per ladder, continuing its progression (RUNBOOK section 3.1).
# Networks: the stored upper steps are a wider and a deeper network whose first layers grow by 256 and by 128 units
# per step, (512, 256) / (256, 128, 64), (768, 384) / (384, 192, 96), (1024, 512) / (512, 256, 128); each later layer
# is half of the one before it.
NET_EXT = [[(1280, 640), (640, 320, 160)], [(1536, 768), (768, 384, 192)], [(1792, 896), (896, 448, 224)]]
# Patience: the stored upper steps double, 100, 200, 400.
PAT_EXT = [800, 1600, 3200]
STORED_TOP = {'net': len(G.NET_LADDER) - 1, 'pat': len(G.PAT_LADDER) - 1}     # last position of the stored ladders
G.NET_LADDER.extend(NET_EXT)                 # G.LADDERS holds the same list objects, so every helper sees the extension
G.PAT_LADDER.extend(PAT_EXT)
STORED_MAX_STAGE = G.MAX_STAGE               # 3
G.MAX_STAGE = 6
assert G.LADDERS['net'] is G.NET_LADDER and G.LADDERS['pat'] is G.PAT_LADDER
assert len(G.NET_LADDER) == 13 and G.PAT_LADDER == [1, 2, 5, 10, 50, 100, 200, 400, 800, 1600, 3200]
STORED_PARTS = os.path.join(MLP, 'parts')
N_UNITS = G.N_UNITS


def stored_picks(k, fs='pca'):
    files = sorted(glob.glob(os.path.join(STORED_PARTS, 'unit', f'*_k{k}.csv')))
    rows = [next(csv.DictReader(open(f))) for f in files]
    assert len(rows) == N_UNITS, f'stage {k}: {len(rows)} of {N_UNITS} stored units'
    return rows, [{a: r[f'{fs}_{a}'] for a in G.AXES} for r in rows]


def stage4():
    """The rule of the stored runbook (section 3.4) applied to the stored stage 3 picks with the extended ladders."""
    stored = json.load(open(os.path.join(MLP, 'stage_grids.json')))
    lists3 = stored['stages'][str(STORED_MAX_STAGE)]['pca']
    rows, picks = stored_picks(STORED_MAX_STAGE)
    sh = G.shares_of(picks)
    full_pick = sum(float(r['full_cv_acc']) > float(r['pca_cv_acc']) for r in rows) / len(rows)
    new = G.next_lists(sh)
    seen = set()
    for j in range(STORED_MAX_STAGE + 1):
        if stored['stages'][str(j)].get('pca'):
            seen.update(G.key(*p) for p in G.points(stored['stages'][str(j)]['pca']))
    pts = G.points(new)
    return {'lists_stage3': lists3, 'edges_stage3': G.edges(lists3, sh), 'pick_shares_stage3': {a: {G.pos_str(a, i): round(s, 4) for i, s in sh[a].items()} for a in G.AXES},
            'lists_stage4': new, 'describe_stage4': G.describe(new), 'n_points': len(pts), 'n_new_points': sum(G.key(*p) not in seen for p in pts),
            'n_fits_per_fold': len(G.trajectories(new)),
            'n_fits_per_fold_new_networks': sum(G.pos_of('net', t[1]) > STORED_TOP['net'] for t in G.trajectories(new)),
            'share_of_units_where_the_full_embedding_is_the_perceptron_pick_at_stage3': full_pick}


if __name__ == '__main__':
    c = sys.argv[1] if len(sys.argv) > 1 else 'show'
    if c == 'stage4':
        print(json.dumps(stage4(), indent=1))
    else:
        for a in G.AXES:
            print(a, [G.pos_str(a, i) for i in range(len(G.LADDERS[a]))])
