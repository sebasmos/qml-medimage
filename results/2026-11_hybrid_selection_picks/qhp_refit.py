#!/usr/bin/env python3
"""qhp_refit.py: refit of ONE stored unit with the stored script, unchanged (RUNBOOK.md, amendment 2, point 2).

  run     (inside the job QHP_refit) imports results/2026-11_method_hybrid_kernels_pqk/run_b.py as it is and calls its
          compute() for one encoder, q and seed (main label, all training rows). The only addition is a recorder around
          the stored alignf_weights: it calls the stored function, returns its result untouched and keeps a copy.
          Writes into the working folder given by --out: the result files of run_b.py and refit_weights_raw.json.
  report  (login node) compares the refit with the stored part file and writes refit.csv and refit_weights.csv next to
          this script, then prints the reading fixed in the amendment.

  python qhp_refit.py run    --model rad-dino --q 4 --seed 3 --out <working folder>
  python qhp_refit.py report --model rad-dino --q 4 --seed 3 --out <working folder>
"""
import sys
sys.dont_write_bytecode = True          # no bytecode into the source folder (also set in the job script)
import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), '2026-11_method_hybrid_kernels_pqk')
REPO = os.path.dirname(os.path.dirname(HERE))
SETS = ['H7', 'HB', 'C7', 'C7t']        # order of the sets in run_b.py:304-307; alignf_weights is called once per set (line 313)
ARM, MEMBER, SINGLE = 'H7_alignf', 'rbf_g0.25', 'H7_cka_select'


def tag(a):
    return '%s_q%d_insurance_none_n0_d0_s%d' % (a.model, a.q, a.seed)


def run(a):
    import warnings
    os.makedirs(a.out, exist_ok=True)
    sys.path.insert(0, REPO)
    sys.path.insert(0, SRC)
    import run_b                                    # the stored script, unchanged
    calls = []
    stored = run_b.alignf_weights

    def recorder(Ks, y_pm):
        w = stored(Ks, y_pm)                        # the stored function
        calls.append([float(x) for x in w])         # a copy of the unrounded weights
        return w                                    # passed on untouched

    run_b.alignf_weights = recorder
    warnings.filterwarnings('ignore')               # as the main block of run_b.py does
    ns = argparse.Namespace(cmd='compute', model=a.model, q=a.q, seeds=str(a.seed), label='insurance', planted='none', ntrain=0, draw=0, flip=0.10, out=a.out)
    run_b.compute(ns)
    with open(os.path.join(a.out, 'refit_weights_raw.json'), 'w') as f:
        json.dump(dict(unit=tag(a), sets_in_call_order=SETS, calls=len(calls), weights=[[repr(x) for x in c] for c in calls], host=os.uname().nodename,
                       threads=os.environ.get('OMP_NUM_THREADS', ''), cpus=os.environ.get('SLURM_CPUS_PER_TASK', ''), job=os.environ.get('SLURM_JOB_ID', '')), f, indent=1)
    print('recorded %d calls of alignf_weights' % len(calls), flush=True)


def rows(path):
    with open(path, newline='') as f:
        return {r['method']: r for r in csv.DictReader(f)}


def report(a):
    new = rows(os.path.join(a.out, 'res_%s.csv' % tag(a)))
    old = rows(os.path.join(SRC, 'parts_b', 'res_%s.csv' % tag(a)))
    raw = json.load(open(os.path.join(a.out, 'refit_weights_raw.json')))
    assert raw['calls'] == len(SETS) and raw['sets_in_call_order'] == SETS, raw['calls']
    out = []
    for m in old:
        o, n = old[m], new.get(m)
        r = dict(unit=tag(a), method=m, f1_stored=o['f1'], f1_refit=n['f1'] if n else '', auc_stored=o['auc'], auc_refit=n['auc'] if n else '', predicted_positives_stored=o['npp'],
                 predicted_positives_refit=n['npp'] if n else '', detail_stored=o['detail'], detail_refit=n['detail'] if n else '')
        r['f1_identical'] = 'yes' if n and float(o['f1']) == float(n['f1']) else 'no'
        r['auc_identical'] = 'yes' if n and float(o['auc']) == float(n['auc']) else 'no'
        r['detail_identical'] = 'yes' if n and o['detail'] == n['detail'] else 'no'
        out.append(r)
    with open(os.path.join(HERE, 'refit.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(out)
    wt = []
    for sname, ws in zip(SETS, raw['weights']):
        names = list(json.loads(new[sname + '_avg']['detail']))            # the members of the set, in the order of the script
        assert len(names) == len(ws), sname
        vals = [float(x) for x in ws]
        rule = {n: round(v, 3) for n, v in zip(names, vals) if v > 0.02}   # the storage rule of run_b.py:314
        ok_new = rule == json.loads(new[sname + '_alignf']['detail'])
        ok_old = rule == json.loads(old[sname + '_alignf']['detail'])
        for n, x, v in zip(names, ws, vals):
            wt.append(dict(unit=tag(a), set=sname, arm=sname + '_alignf', member=n, weight_unrounded=x, entry_under_the_storage_rule=('%.3f' % round(v, 3)) if v > 0.02 else 'not stored',
                           storage_rule_gives_the_refitted_detail='yes' if ok_new else 'no', storage_rule_gives_the_stored_detail='yes' if ok_old else 'no',
                           detail_stored=old[sname + '_alignf']['detail']))
    with open(os.path.join(HERE, 'refit_weights.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(wt[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(wt)
    same = lambda k: sum(r[k] == 'yes' for r in out)
    print('methods of the unit: %d; F1 identical to the stored value: %d; AUC identical: %d; detail identical: %d' % (len(out), same('f1_identical'), same('auc_identical'), same('detail_identical')))
    print('refit on host %s, job %s, %s threads' % (raw['host'], raw['job'], raw['threads']))
    o, n = old[ARM], new[ARM]
    print('%s: F1 stored %s, refit %s; AUC stored %s, refit %s' % (ARM, o['f1'], n['f1'], o['auc'], n['auc']))
    print('%s: AUC stored %s, refit %s' % (SINGLE, old[SINGLE]['auc'], new[SINGLE]['auc']))
    h7 = {r['member']: float(r['weight_unrounded']) for r in wt if r['set'] == 'H7'}
    print('unrounded weights of H7_alignf: ' + '; '.join('%s %r' % kv for kv in h7.items()))
    if float(o['f1']) != float(n['f1']):
        print('READING: the refit does NOT reproduce the stored F1 of %s exactly; nothing further is concluded.' % ARM)
        return
    others = sum(v for k, v in h7.items() if k != MEMBER)
    cond = (float(o['auc']) == float(n['auc']) and float(old[SINGLE]['auc']) == float(new[SINGLE]['auc']), 0.9995 <= h7[MEMBER] < 1.0, others > 0)
    if all(cond):
        print('READING: the refit reproduces the stored F1 and AUC; the weight of %s is %r (stored as 1.0) and the other members carry %r in all. '
              'Rounding of the stored weight explains the difference between %s and the single member.' % (MEMBER, h7[MEMBER], others, ARM))
    elif h7[MEMBER] == 1.0:
        print('READING: the unrounded weight of %s is exactly 1; rounding does NOT explain the difference.' % MEMBER)
    else:
        print('READING: not all three conditions hold (AUCs equal to the stored ones: %s; weight in [0.9995, 1): %s; weight on other members: %s); no conclusion.' % cond)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'report'])
    ap.add_argument('--model', default='rad-dino')
    ap.add_argument('--q', type=int, default=4)
    ap.add_argument('--seed', type=int, default=3)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    {'run': run, 'report': report}[args.cmd](args)
