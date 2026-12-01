#!/usr/bin/env python3
"""Collect the aggregate files behind the paper's tables and figures from results/.

paper_manifest.csv lists one row per data file: the name the table and figure scripts read
(data_file), the result file it is copied from (source) and its md5. Every copy is checked
against that md5.

  python reproducibility/collect_paper_data.py --out reproducibility/build/data
  python reproducibility/collect_paper_data.py --out DIR --from-raw

--from-raw first re-derives the 37 schema-adapted files of results/2026-11_minmax_audit/paper_data_to/
from the stored per-experiment aggregates (build_paper_data_to.py), checks that each one equals the
stored copy byte for byte, and then collects from the re-derived files. Standard library only.
"""
import argparse, csv, hashlib, os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DERIVED = 'results/2026-11_minmax_audit/paper_data_to/'


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, 'build', 'data'))
    ap.add_argument('--from-raw', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(HERE, 'paper_manifest.csv'), newline='') as f:
        rows = list(csv.DictReader(f))
    alt = {}
    if a.from_raw:
        tmp = tempfile.mkdtemp(prefix='paper_data_to_')
        subprocess.run([sys.executable, os.path.join(ROOT, DERIVED.rstrip('/').rsplit('/', 1)[0], 'build_paper_data_to.py'),
                        '--out', tmp], check=True, stdout=subprocess.DEVNULL)
        same = diff = 0
        for fn in sorted(os.listdir(tmp)):
            stored = os.path.join(ROOT, DERIVED, fn)
            if os.path.exists(stored) and md5(stored) == md5(os.path.join(tmp, fn)):
                same += 1
            else:
                diff += 1
                print(f'DIFF re-derived {fn} differs from the stored {DERIVED}{fn}')
            alt[DERIVED + fn] = os.path.join(tmp, fn)
        print(f're-derived from raw results: {same} files identical to the stored copies, {diff} different')
        if diff:
            sys.exit(1)
    bad = 0
    for r in rows:
        src = alt.get(r['source'], os.path.join(ROOT, r['source']))
        if not os.path.exists(src):
            print(f"MISSING {r['source']}"); bad += 1; continue
        if md5(src) != r['md5']:
            print(f"MD5 {r['source']} differs from the manifest"); bad += 1; continue
        shutil.copyfile(src, os.path.join(a.out, r['data_file']))
    shutil.copyfile(os.path.join(HERE, 'paper_manifest.csv'), os.path.join(a.out, 'MANIFEST.csv'))
    print(f'collected {len(rows) - bad} of {len(rows)} data files into {a.out}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
