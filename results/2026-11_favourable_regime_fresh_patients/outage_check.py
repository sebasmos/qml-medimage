#!/usr/bin/env python3
"""
outage_check.py -- check of the output files of the two runs that were running during the storage outage of 20 Nov 2026 (about 14:50 to
15:19 EST, every write to /orcd/pool/005/sebasmos failed with "Disk quota exceeded"): results/2026-11_favourable_regime_comparators_mlp_stage4_subset
and results/2026-11_favourable_regime_fresh_patients.  The same file is in both folders.  Standard library only; run on the cluster:

  python3 outage_check.py [HH:MM HH:MM]      the two times only label the files written in that window (default: the first outage)

Part 1 opens every output file, whatever the exit code of its task: complete lines, the same number of fields in every row, the expected number
of rows, no grid point or fit twice, every arm file loads, every stored feature file passes the archive check, no temporary file left over.
Part 2 checks content: the pick written for a unit is the first maximum of the CV table of that unit as it is on disk.
Counts and file names only; no score is printed.
"""
import csv, glob, json, os, sys, time, zipfile
B = '/orcd/pool/005/sebasmos/qfx_controls'
# windows of the two outages of 20 Nov 2026 (EST); the window only labels files, every file is checked whatever its time
WINDOW = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ('14:45', '15:20')
T0 = time.mktime(time.strptime('2026-11-20 ' + WINDOW[0], '%Y-%m-%d %H:%M'))
T1 = time.mktime(time.strptime('2026-11-20 ' + WINDOW[1], '%Y-%m-%d %H:%M'))
bad, inwin, total = [], 0, 0

def check_csv(f, expect_rows=None, min_rows=None):
    raw = open(f, 'rb').read()
    if len(raw) == 0:
        return 'empty file'
    if not raw.endswith(b'\n'):
        return 'last line not ended'
    rows = list(csv.reader(open(f, newline='')))
    w = len(rows[0])
    if any(len(r) != w for r in rows):
        return 'a row with another number of fields'
    n = len(rows) - 1
    if expect_rows is not None and n != expect_rows:
        return '%d rows, %d expected' % (n, expect_rows)
    if min_rows is not None and n < min_rows:
        return '%d rows, at least %d expected' % (n, min_rows)
    return None

def note(f, err):
    global inwin, total
    total += 1
    m = os.path.getmtime(f)
    w = T0 <= m <= T1
    inwin += int(w)
    if err:
        bad.append((f.replace(B + '/', ''), err, 'written in the window' if w else time.strftime('%H:%M', time.localtime(m))))

# ---- stage 4 run
S = B + '/mlp_stage4/parts'
for f in sorted(glob.glob(S + '/unit/*.csv')):
    note(f, check_csv(f, expect_rows=1))
k4 = sorted(glob.glob(S + '/unit/*_k4.csv'))
for f in sorted(glob.glob(S + '/cv/*.csv')):
    name = os.path.basename(f)
    done = os.path.exists(S + '/unit/' + name.replace('_pca.csv', '_k4.csv').replace('_full.csv', '_k4.csv'))
    if name.endswith('_pca.csv'):
        err = check_csv(f, expect_rows=2562) if done else check_csv(f, min_rows=1764)
        if not err:
            keys = [r[0] for r in csv.reader(open(f, newline=''))][1:]
            if len(set(keys)) != len(keys):
                err = 'a grid point twice'
    else:
        err = check_csv(f, expect_rows=576)
    note(f, err)
for f in k4:
    r = next(csv.DictReader(open(f, newline='')))
    if int(float(r['pca_n_pool'])) != 2562 or r['pca_acc'] in ('', 'nan') or int(float(r['stage'])) != 4:
        bad.append((f.replace(B + '/', ''), 'stage 4 part not complete', ''))
# ---- fresh-patient run
P = B + '/fresh_patients/parts'
ARMS = ['svm', 'pca_logreg', 'full_rbf', 'full_logreg', 'orig_pca', 'orig_full', 'krr_rbf', 'pca_hgb_rt', 'full_hgb_rt', 'pca_mlpw', 'full_mlpw']
for f in sorted(glob.glob(P + '/arms/*.json')):
    try:
        d = json.load(open(f))
        err = None if len(d) >= 3 else 'too few entries'
    except Exception as e:
        err = 'does not load: %s' % type(e).__name__
    note(f, err)
units_done = sorted(glob.glob(P + '/unit/*_d*.csv'))
for f in units_done:
    err = check_csv(f, expect_rows=1)
    name = os.path.basename(f)[:-4]
    if not err:
        miss = [a for a in ARMS if not os.path.exists('%s/arms/%s_%s.json' % (P, name, a))]
        if miss:
            err = 'arm files missing: ' + ','.join(miss)
    if not err:
        r = next(csv.DictReader(open(f, newline='')))
        if r.get('lead', '') in ('', 'nan') or int(float(r['n_candidates'])) != 17 or int(float(r['pca_mlpw_n_pool'])) != 1764 or int(float(r['full_mlpw_n_pool'])) != 576:
            err = 'unit part not complete'
    note(f, err)
for f in sorted(glob.glob(P + '/fits/*_d*.csv')):
    name = os.path.basename(f)[:-4]
    err = check_csv(f, min_rows=1)
    if not err:
        rows = list(csv.DictReader(open(f, newline='')))
        keys = [(r['arm'], r['pass'], r['ci'], r['fold']) for r in rows]
        if len(set(keys)) != len(keys):
            err = 'a fit twice'
        elif os.path.exists('%s/arms/%s_svm.json' % (P, name)):
            ncv = {p: sum(1 for r in rows if r['pass'] == p and int(r['fold']) >= 0) for p in ('cap', 'nocap')}
            nref = sum(1 for r in rows if int(r['fold']) == -1)
            if ncv['cap'] != 1040 or ncv['nocap'] != 1040 or nref < 6:
                err = 'SVM arm marked done with %d + %d CV fits and %d refits' % (ncv['cap'], ncv['nocap'], nref)
    note(f, err)
for f in sorted(glob.glob(P + '/cv/*_d*.csv')):
    name = os.path.basename(f)[:-4]
    fs = name.rsplit('_', 1)[1]
    full_n = {'pca': 1764, 'full': 576}[fs]
    done = os.path.exists('%s/arms/%s_%s_mlpw.json' % (P, name.rsplit('_', 1)[0], fs))
    err = check_csv(f, expect_rows=full_n) if done else check_csv(f, min_rows=1)
    if not err:
        keys = [r[0] for r in csv.reader(open(f, newline=''))][1:]
        if len(set(keys)) != len(keys):
            err = 'a grid point twice'
    note(f, err)
for f in sorted(glob.glob(B + '/fresh_patients/work/units/*.npz')):
    try:
        z = zipfile.ZipFile(f)
        err = z.testzip()
        err = ('bad member ' + err) if err else (None if set(z.namelist()) >= {'F_tr.npy', 'F_te.npy', 'G_tr.npy', 'G_te.npy', 'y_tr.npy', 'y_te.npy', 'info.npy'} else 'arrays missing')
    except Exception as e:
        err = 'does not open: %s' % type(e).__name__
    note(f, err)
tmp = [f for d in (S, P, B + '/fresh_patients/work') for f in glob.glob(d + '/**/*.tmp*', recursive=True)]
print('files checked: %d (%d written between %s and %s); stage 4 units with a stage 4 part: %d; fresh-patient units with a part: %d' % (total, inwin, WINDOW[0], WINDOW[1], len(k4), len(units_done)))
print('files that fail a check: %d' % len(bad))
for b in bad:
    print('   BAD', b[0], '|', b[1], '|', b[2])
print('left-over temporary files: %d' % len(tmp))
for f in tmp[:40]:
    print('   TMP', f.replace(B + '/', ''), os.path.getsize(f), time.strftime('%H:%M', time.localtime(os.path.getmtime(f))))

# ---- part 2: content
import math

def first_max(path, last_stage):
    rows = [r for r in csv.DictReader(open(path, newline='')) if int(r['stage']) <= last_stage]
    rows.sort(key=lambda r: (int(r['stage']), int(r['order'])))
    best, bv = None, -math.inf
    for r in rows:
        v = float(r['cv'])
        v = -math.inf if math.isnan(v) else v
        if v > bv:
            best, bv = r, v
    return best, bv, len(rows)

def key(alpha, net, lr, pat):
    return '%r|%s|%r|%d' % (float(alpha), str(net), float(lr), int(float(pat)))

bad2, n = [], 0
S = B + '/mlp_stage4/parts'
for f in sorted(glob.glob(S + '/unit/*_k4.csv')):
    name = os.path.basename(f)[:-len('_k4.csv')]
    p = next(csv.DictReader(open(f, newline='')))
    b, bv, npts = first_max('%s/cv/%s_pca.csv' % (S, name), 4)
    n += 1
    if b['key'] != key(p['pca_alpha'], p['pca_net'], p['pca_lr'], p['pca_pat']) or bv != float(p['pca_cv_acc']) or npts != int(float(p['pca_n_pool'])):
        bad2.append('stage 4 ' + name)
P = B + '/fresh_patients/parts'
m = 0
for f in sorted(glob.glob(P + '/unit/*_d*.csv')):
    name = os.path.basename(f)[:-4]
    for fs, last in (('pca', 3), ('full', 1)):
        a = json.load(open('%s/arms/%s_%s_mlpw.json' % (P, name, fs)))
        b, bv, npts = first_max('%s/cv/%s_%s.csv' % (P, name, fs), last)
        m += 1
        t = fs + '_mlpw_'
        if b['key'] != key(a[t + 'alpha'], a[t + 'net'], a[t + 'lr'], a[t + 'pat']) or bv != float(a[t + 'cv_acc']) or npts != int(a[t + 'n_pool']):
            bad2.append('fresh ' + name + ' ' + fs)
print('stage 4 units checked: %d; fresh-patient perceptron arms checked: %d; disagreements: %d' % (n, m, len(bad2)))
for b in bad2:
    print('   BAD', b)
