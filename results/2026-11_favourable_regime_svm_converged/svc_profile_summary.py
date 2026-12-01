#!/usr/bin/env python3
"""
svc_profile_summary.py -- results/2026-11_favourable_regime_svm_converged: one table of the profile that was run
before the runbook was fixed (svc_run.py --mode profile, eight units).  Standard library only.

  python3 svc_profile_summary.py [PROFILE_PARTS_DIR] > profile_summary.csv

Per unit: how the pass with the stored caps compares with the stored unit (aggregates of parts/unit) and, for the
fits that reached the cap, how long the same fit took with no cap (seconds and iterations of parts/fits).  The
accuracy of a fit with no cap was not kept in the profile.
"""
import csv
import glob
import os
import sys

D = sys.argv[1] if len(sys.argv) > 1 else '/orcd/pool/005/sebasmos/qfx_controls/svm_converged/profile/parts'
out = csv.writer(sys.stdout)
out.writerow(['unit', 'host', 'cpus', 'limit_sec', 'same_rows_as_stored', 'quantum_svm_cv_fits_at_cap', 'quantum_svm_stored_cv_fits_at_cap',
              'quantum_svm_same_pick_as_stored', 'quantum_svm_absdiff_test_acc_vs_stored', 'linear_svm_cv_fits_at_cap', 'linear_svm_stored_cv_fits_at_cap',
              'linear_svm_same_pick_as_stored', 'linear_svm_absdiff_test_acc_vs_stored', 'rbf_svm_cv_fits_at_cap', 'rbf_svm_stored_cv_fits_at_cap',
              'rbf_svm_same_pick_as_stored', 'rbf_svm_absdiff_cv_acc_vs_stored', 'rbf_svm_absdiff_test_acc_vs_stored', 'fits_at_cap_run_with_no_cap',
              'ended_with_no_cap', 'not_ended_within_limit', 'seconds_median', 'seconds_max', 'iterations_median', 'iterations_max',
              'iterations_max_over_the_stored_cap'])
tot = {'n': 0, 'ok': 0, 'sec': [], 'it': []}
for f in sorted(glob.glob(os.path.join(D, 'unit', '*.csv'))):
    u = next(csv.DictReader(open(f)))
    name = os.path.basename(f)[:-4]
    fits = [r for r in csv.DictReader(open(os.path.join(D, 'fits', name + '.csv'))) if r['pass'] == 'nocap']
    ok = [r for r in fits if r['status'] == 'ok']
    sec = sorted(float(r['sec']) for r in ok)
    it = sorted(float(r['n_iter']) for r in ok)
    med = lambda v: v[len(v) // 2] if v else float('nan')
    tot['n'] += len(fits)
    tot['ok'] += len(ok)
    tot['sec'] += sec
    tot['it'] += it
    out.writerow([name, u['host'], u['n_cpus'], u['limit_sec'], u['repro_same_rows'], u['q_cap_n_cv_hit'], u['q_stored_n_cv_hit'], u['q_cap_same_pick_as_stored'],
                  u['q_cap_absdiff_acc_vs_stored'], u['lin_cap_n_cv_hit'], u['lin_stored_n_cv_hit'], u['lin_cap_same_pick_as_stored'], u['lin_cap_absdiff_acc_vs_stored'],
                  u['rbf_cap_n_cv_hit'], u['rbf_stored_n_cv_hit'], u['rbf_cap_same_pick_as_stored'], u['rbf_cap_absdiff_cv_vs_stored'], u['rbf_cap_absdiff_acc_vs_stored'],
                  len(fits), len(ok), len(fits) - len(ok), '%.1f' % med(sec), '%.1f' % (sec[-1] if sec else float('nan')), '%.0f' % med(it),
                  '%.0f' % (it[-1] if it else float('nan')), '%.1f' % ((it[-1] if it else float('nan')) / 5e7)])
s, i = sorted(tot['sec']), sorted(tot['it'])
out.writerow(['all units', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', tot['n'], tot['ok'], tot['n'] - tot['ok'], '%.1f' % s[len(s) // 2], '%.1f' % s[-1],
              '%.0f' % i[len(i) // 2], '%.0f' % i[-1], '%.1f' % (i[-1] / 5e7)])
