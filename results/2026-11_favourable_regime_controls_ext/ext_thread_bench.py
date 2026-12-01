#!/usr/bin/env python3
"""ext_thread_bench.py: benchmark 5 units per stage across candidate CPU thread counts
and compute wall time, CPU-hours, and units per CPU-hour to select optimal threads.
"""
import argparse
import csv
import json
import os
import socket
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ext_common as C  # noqa: E402
import ext_run as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=C.STAGES)
    ap.add_argument('--threads', required=True, help='Comma-separated thread counts, e.g. 1,2,4,8')
    ap.add_argument('--units-file', default=os.path.join(HERE, 'pilot_units.json'))
    ap.add_argument('--out-dir', default=os.path.join(HERE, 'pilots', 'thread_bench'))
    ap.add_argument('--summary-out', default=None)
    ap.add_argument('--data-base', default=None)
    ap.add_argument('--pool-dir', default=None)
    a = ap.parse_args()

    with open(a.units_file, 'r', encoding='utf-8') as f:
        units = list(json.load(f)['bench_5_units'])
    thread_list = [int(x.strip()) for x in a.threads.split(',') if x.strip()]
    commit_hash = C.git_commit_hash()
    code_hash = C.code_md5()

    rows = []
    for t in thread_list:
        sub_out = os.path.join(a.out_dir, f't{t}')
        for uid in units:
            dest = C.part_path(sub_out, a.stage, *C.parse_unit_id(uid))
            if os.path.exists(dest) and os.path.getsize(dest) > 0:
                with open(dest, 'r', encoding='utf-8') as f:
                    rec = json.load(f)
            else:
                rec = R.run_one_unit(
                    a.stage, uid, 'cpu', t, sub_out, 'orcd',
                    data_base=a.data_base, pool_dir=a.pool_dir, overwrite=False,
                    commit_hash=commit_hash, code_hash=code_hash,
                )
            cpu_sec = rec['elapsed_s'] * t
            rows.append({
                'stage': a.stage,
                'unit_id': uid,
                'threads': t,
                'host': rec['host'],
                'elapsed_s': rec['elapsed_s'],
                'sec_prep': rec['sec_prep'],
                'sec_cv': rec['sec_cv'],
                'sec_refit': rec['sec_refit'],
                'cpu_hours': cpu_sec / 3600.0,
                'units_per_cpu_hour': 3600.0 / cpu_sec if cpu_sec > 0 else 0.0,
                'cv_acc': rec['scores']['cv_acc'],
                'acc': rec['scores']['acc'],
            })

    summary = []
    for t in thread_list:
        sub = [r for r in rows if r['threads'] == t]
        tot_wall = sum(r['elapsed_s'] for r in sub)
        tot_cpu_h = sum(r['cpu_hours'] for r in sub)
        u_per_cpuh = len(sub) / tot_cpu_h if tot_cpu_h > 0 else 0.0
        summary.append({
            'stage': a.stage,
            'threads': t,
            'n_units': len(sub),
            'mean_wall_s': round(tot_wall / len(sub), 2),
            'mean_cpu_hours_per_unit': round(tot_cpu_h / len(sub), 4),
            'est_cpu_hours_380u': round(380.0 * tot_cpu_h / len(sub), 1),
            'units_per_cpu_hour': round(u_per_cpuh, 4),
            'hosts': sorted({r['host'] for r in sub}),
        })
    best = max(summary, key=lambda x: x['units_per_cpu_hour'])
    out_json = a.summary_out or os.path.join(HERE, 'pilots', f'thread_bench_{a.stage}.json')
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump({
            'stage': a.stage,
            'host': socket.gethostname(),
            'units': units,
            'summary_by_threads': summary,
            'recommended_threads': best['threads'],
            'recommended_units_per_cpu_hour': best['units_per_cpu_hour'],
            'per_unit_timings': rows,
        }, f, indent=2)

    out_csv = out_json.replace('.json', '.csv')
    with open(out_csv, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f'thread_bench {a.stage}: recommended_threads={best["threads"]} '
          f'({best["units_per_cpu_hour"]:.4f} units/CPU-h, est_380u={best["est_cpu_hours_380u"]:.1f} CPU-h)',
          flush=True)


if __name__ == '__main__':
    main()
