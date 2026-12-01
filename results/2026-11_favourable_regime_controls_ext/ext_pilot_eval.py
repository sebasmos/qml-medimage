#!/usr/bin/env python3
"""ext_pilot_eval.py: evaluate 20-unit GPU equivalence pilot or cross-machine ORCD-vs-Brev pilot.

Strict pre-registered pass criterion:
  1. All 20 pilot units present in both dir-a and dir-b.
  2. Identical hyperparameter picks on 20 of 20 units (exact dict equality).
  3. Every score (cv_acc, acc, bacc, f1, auc) differs by at most 0.0042 on every unit.
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ext_common as C  # noqa: E402

SCORE_KEYS = ['cv_acc', 'acc', 'bacc', 'f1', 'auc']


def _load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=C.STAGES)
    ap.add_argument('--pilot-type', required=True, choices=['gpu', 'xmachine'])
    ap.add_argument('--dir-a', required=True, help='Reference directory (e.g., ORCD CPU)')
    ap.add_argument('--dir-b', required=True, help='Candidate directory (e.g., GPU or Brev)')
    ap.add_argument('--label-a', default='ref')
    ap.add_argument('--label-b', default='cand')
    ap.add_argument('--units-file', default=os.path.join(HERE, 'pilot_units.json'))
    ap.add_argument('--out-prefix', required=True, help='Output prefix (writes .json and .csv)')
    a = ap.parse_args()

    units = _load_json(a.units_file)['pilot_20_units']
    assert len(units) == 20, f'expected 20 pilot units, got {len(units)}'

    rows = []
    missing_a, missing_b = [], []
    n_same_hp = 0
    max_diff_overall = 0.0
    max_diff_by_metric = {k: 0.0 for k in SCORE_KEYS}
    hosts_a, hosts_b = set(), set()
    backends_a, backends_b = set(), set()
    wall_a_sum, wall_b_sum = 0.0, 0.0
    cpuh_a_sum, cpuh_b_sum = 0.0, 0.0
    gpuh_b_sum = 0.0

    for uid in units:
        design, mk, q, idx = C.parse_unit_id(uid)
        pa = C.part_path(a.dir_a, a.stage, design, mk, q, idx)
        pb = C.part_path(a.dir_b, a.stage, design, mk, q, idx)
        if not os.path.exists(pa):
            missing_a.append(uid)
        if not os.path.exists(pb):
            missing_b.append(uid)
        if not (os.path.exists(pa) and os.path.exists(pb)):
            continue
        da = _load_json(pa)
        db = _load_json(pb)
        hosts_a.add(f'{da.get("machine")}:{da.get("host")}')
        hosts_b.add(f'{db.get("machine")}:{db.get("host")}')
        backends_a.add(str(da.get('backend')))
        backends_b.add(str(db.get('backend')))
        wall_a_sum += float(da.get('elapsed_s', 0.0))
        wall_b_sum += float(db.get('elapsed_s', 0.0))
        cpuh_a_sum += float(da.get('elapsed_s', 0.0)) * float(da.get('cpu_threads', 1)) / 3600.0
        cpuh_b_sum += float(db.get('elapsed_s', 0.0)) * float(db.get('cpu_threads', 1)) / 3600.0
        if db.get('gpu_used'):
            gpuh_b_sum += float(db.get('elapsed_s', 0.0)) / 3600.0

        same_hp = int(da['hyperparams'] == db['hyperparams'])
        n_same_hp += same_hp
        diffs = {}
        unit_max_diff = 0.0
        for k in SCORE_KEYS:
            d = abs(float(da['scores'][k]) - float(db['scores'][k]))
            diffs[k] = d
            unit_max_diff = max(unit_max_diff, d)
            max_diff_by_metric[k] = max(max_diff_by_metric[k], d)
        max_diff_overall = max(max_diff_overall, unit_max_diff)

        rows.append({
            'stage': a.stage,
            'unit_id': uid,
            'same_hyperparams': same_hp,
            'hp_a': json.dumps(da['hyperparams'], sort_keys=True),
            'hp_b': json.dumps(db['hyperparams'], sort_keys=True),
            'max_score_diff': unit_max_diff,
            **{f'diff_{k}': diffs[k] for k in SCORE_KEYS},
            'cv_acc_a': da['scores']['cv_acc'],
            'cv_acc_b': db['scores']['cv_acc'],
            'acc_a': da['scores']['acc'],
            'acc_b': db['scores']['acc'],
            'host_a': da.get('host'),
            'host_b': db.get('host'),
            'backend_a': da.get('backend'),
            'backend_b': db.get('backend'),
            'elapsed_s_a': da.get('elapsed_s'),
            'elapsed_s_b': db.get('elapsed_s'),
        })

    complete = (len(missing_a) == 0 and len(missing_b) == 0 and len(rows) == 20)
    passed = bool(complete and n_same_hp == 20 and max_diff_overall <= C.SCORE_TOL)
    report = {
        'stage': a.stage,
        'pilot_type': a.pilot_type,
        'label_a': a.label_a,
        'label_b': a.label_b,
        'n_expected': 20,
        'n_compared': len(rows),
        'missing_a': missing_a,
        'missing_b': missing_b,
        'complete': complete,
        'n_same_hyperparams': n_same_hp,
        'score_tolerance': C.SCORE_TOL,
        'max_score_diff_overall': max_diff_overall,
        'max_score_diff_by_metric': max_diff_by_metric,
        'passed': passed,
        'hosts_a': sorted(hosts_a),
        'hosts_b': sorted(hosts_b),
        'backends_a': sorted(backends_a),
        'backends_b': sorted(backends_b),
        'total_wall_s_a': round(wall_a_sum, 2),
        'total_wall_s_b': round(wall_b_sum, 2),
        'total_cpu_hours_a': round(cpuh_a_sum, 4),
        'total_cpu_hours_b': round(cpuh_b_sum, 4),
        'total_gpu_hours_b': round(gpuh_b_sum, 4),
        'est_380u_cpu_hours_a': round(cpuh_a_sum * (380.0 / max(1, len(rows))), 2),
        'est_380u_gpu_hours_b': round(gpuh_b_sum * (380.0 / max(1, len(rows))), 2) if gpuh_b_sum > 0 else 0.0,
    }

    os.makedirs(os.path.dirname(os.path.abspath(a.out_prefix)), exist_ok=True)
    with open(a.out_prefix + '.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    if rows:
        with open(a.out_prefix + '.csv', 'w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    status = 'PASS' if passed else ('INCOMPLETE' if not complete else 'FAIL')
    print(
        f'PILOT [{a.pilot_type}] {a.stage}: {status} | compared={len(rows)}/20 '
        f'same_hp={n_same_hp}/20 max_diff={max_diff_overall:.6f} (tol={C.SCORE_TOL})',
        flush=True,
    )


if __name__ == '__main__':
    main()
