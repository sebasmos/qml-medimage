"""Record of the block surgery of 2 Nov 2026 (run BEFORE the recompute, so the consistency check against crosscheck.csv only holds for that earlier state).
Move pre-PCA-fix blocks (and the assembled kernels built from them) of the mixed cross-check tasks aside.
Run in results/2026-11_scale_gpu.  Usage: python3 prefix_blocks.py [--apply]   (dry run by default; Python 3.6 safe)."""
import csv
import os
import shutil
import sys

PCA_FIX = '2026-10-31T06:58:11'
APPLY = '--apply' in sys.argv
starts = {r['job']: r['start'] for r in csv.DictReader(open('crosscheck_mps/job_starts.csv'))}
chk = {(r['encoder'], int(r['seed']), int(r['q']), r['beta']): int(r['blocks_newpca']) for r in csv.DictReader(open('crosscheck_mps/crosscheck.csv'))}
BT = {'1': '1', '1/4': '1over4'}
TASKS = [(7, 'medsiglip-448', 1, 16, '1/4'), (8, 'medsiglip-448', 2, 16, '1/4'), (13, 'medsiglip-448', 1, 256, '1'),
         (19, 'medsiglip-448', 1, 256, '1/4'), (21, 'rad-dino', 0, 256, '1/4'), (22, 'rad-dino', 1, 256, '1/4'),
         (23, 'rad-dino', 2, 256, '1/4'), (24, 'medsiglip-448', 0, 128, '1')]
tot_move = 0
for tid, model, seed, q, beta in TASKS:
    tdir = 'kernels/%s/seed%d/q%d_beta%s' % (model, seed, q, BT[beta])
    last = {}
    for r in csv.DictReader(open(os.path.join(tdir, 'timing_blocks.csv'))):
        last[(r['kind'], int(r['block']))] = str(int(float(r['job'])))        # keep='last'
    files = sorted(f for f in os.listdir(os.path.join(tdir, 'blocks')) if f.endswith('.npy') and not f.endswith('.tmp.npy'))
    old, new = [], []
    for f in files:
        kind, k = f[:-4].split('_')
        job = last.get((kind, int(k)))
        st = starts.get(job) if job else None
        known = st is not None and st[:2] == '20'          # 'None' or empty = accounting lost: count as old, like the comparison script
        (new if (known and st > PCA_FIX) else old).append(f)
    expect_new = chk[(model, seed, q, beta)]
    status = 'OK' if len(new) == expect_new and len(files) == 98 else 'MISMATCH'
    print('task %2d %-14s seed%d q%-3d beta %-3s: blocks %d, post-fix %d (comparison script says %d), pre-fix to move %d  [%s]' % (
        tid, model, seed, q, beta, len(files), len(new), expect_new, len(old), status))
    if status != 'OK':
        print('   stopping: selection disagrees with the comparison script'); sys.exit(1)
    tot_move += len(old)
    if APPLY:
        pre = os.path.join(tdir, 'blocks_preseed'); asm = os.path.join(tdir, 'preseed_assembled')
        os.makedirs(pre, exist_ok=True); os.makedirs(asm, exist_ok=True)
        for f in old:
            shutil.move(os.path.join(tdir, 'blocks', f), os.path.join(pre, f))
        for f in ['done.json', 'K_train.npy', 'K_test.npy', 'y_train.npy', 'y_test.npy', 'check_recurrence.json']:
            p = os.path.join(tdir, f)
            if os.path.exists(p):
                shutil.move(p, os.path.join(asm, f))
        mt = 'metrics/%s_seed%d_q%d_beta%s.csv' % (model, seed, q, BT[beta])
        if os.path.exists(mt):
            shutil.copy(mt, os.path.join(asm, os.path.basename(mt)))
print('total pre-fix blocks %s: %d' % ('moved' if APPLY else 'that would move', tot_move))
