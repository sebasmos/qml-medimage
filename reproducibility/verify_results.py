#!/usr/bin/env python3
"""Check every results/**/checksums.md5: each listed file that is in the repository must match its md5.

Lines that name files not distributed here (per-task part files and job logs kept on the cluster)
are counted separately.  Standard library only.

  python reproducibility/verify_results.py
"""
import glob, hashlib, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


ok = bad = absent = 0
for cf in sorted(glob.glob(os.path.join(ROOT, 'results', '**', 'checksums.md5'), recursive=True)):
    d = os.path.dirname(cf)
    for line in open(cf, encoding='utf-8', errors='replace'):
        m = re.match(r'^([0-9a-f]{32})\s+\*?(.+?)\s*$', line)
        if not m:
            continue
        p = os.path.normpath(os.path.join(d, m.group(2)))
        if not os.path.isfile(p):
            absent += 1
        elif md5(p) == m.group(1):
            ok += 1
        else:
            bad += 1
            print('MISMATCH', os.path.relpath(p, ROOT))
print(f'{ok} files match their checksums, {bad} do not; {absent} listed files are not distributed here')
sys.exit(1 if bad else 0)
