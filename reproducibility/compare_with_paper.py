#!/usr/bin/env python3
"""Compare the regenerated tables and figures with those of the paper (reproducibility/expected/).

Tables: byte equality, and equality of everything but the '% data:' provenance comments.
Figures: both PDFs are rasterised at 100 dpi (pdftoppm if it is on PATH, else PyMuPDF) and compared
pixel by pixel.

  python reproducibility/compare_with_paper.py --build reproducibility/build
"""
import argparse, glob, os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, 'expected')


def body(p):
    return [l for l in open(p, encoding='utf-8').read().split('\n') if not l.startswith('% data:')]


def raster(pdf, tmp, tag):
    import numpy as np
    if shutil.which('pdftoppm'):
        stem = os.path.join(tmp, tag)
        subprocess.run(['pdftoppm', '-r', '100', '-singlefile', '-png', pdf, stem], check=True)
        from PIL import Image  # installed with matplotlib
        return np.asarray(Image.open(stem + '.png').convert('RGB'))
    import fitz
    pm = fitz.open(pdf)[0].get_pixmap(dpi=100)
    return np.frombuffer(pm.samples, dtype=np.uint8).reshape(pm.h, pm.w, pm.n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', default=os.path.join(HERE, 'build'))
    a = ap.parse_args()
    fail = 0
    t_bytes = t_body = 0
    tabs = sorted(glob.glob(os.path.join(EXP, 'tables', '*.tex')))
    for e in tabs:
        g = os.path.join(a.build, 'tables', os.path.basename(e))
        if not os.path.exists(g):
            print('NOT BUILT', os.path.basename(e)); fail += 1; continue
        if open(e, 'rb').read() == open(g, 'rb').read():
            t_bytes += 1; t_body += 1
        elif body(e) == body(g):
            t_body += 1
        else:
            print('DIFFERS', os.path.basename(e)); fail += 1
    print(f'tables: {t_body} of {len(tabs)} equal to the paper ({t_bytes} byte for byte, '
          f'{t_body - t_bytes} equal apart from the provenance comment)')
    figs = sorted(glob.glob(os.path.join(EXP, 'figures', '*.pdf')))
    same = 0
    tmp = tempfile.mkdtemp()
    for e in figs:
        g = os.path.join(a.build, 'figures', os.path.basename(e))
        if not os.path.exists(g):
            print('NOT BUILT', os.path.basename(e)); fail += 1; continue
        x, y = raster(e, tmp, 'e'), raster(g, tmp, 'g')
        if x.shape == y.shape and (x != y).sum() == 0:
            same += 1
        else:
            print('DIFFERS', os.path.basename(e), 'differing pixels:',
                  'shape' if x.shape != y.shape else int((x != y).any(axis=-1).sum()))
            fail += 1
    shutil.rmtree(tmp, ignore_errors=True)
    print(f'figures: {same} of {len(figs)} pixel-identical to the paper')
    sys.exit(1 if fail else 0)


if __name__ == '__main__':
    main()
