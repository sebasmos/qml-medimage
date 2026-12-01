#!/usr/bin/env python
"""K step 6: the pooling and patch-size comparison at every qubit count (pre-registered in README.md, section "Patch size and pooling at every qubit count").

Merges the per-q screen outputs of the four sets vit32-in21k-cls, vit32-in21k-mean, vit16-in21k-cls, vit16-in21k-mean into <results>/<set>/screen.csv (idempotent; rows for the
same set, seed and q must agree, the number of disagreements is printed), then applies the three pre-registered readings mechanically:
  1. "No encoder variant gives the QSVM a significant advantage over the balanced RBF" holds if no cell of the 44 has Holm p below 0.05 in favour of the QSVM
     (exact paired sign-flip test over the 10 seeds on test F1; Holm over the 44 cells).
  2. Pooling: per patch size, per seed, the QSVM-minus-RBF F1 contrast averaged over q for the CLS variant minus the same for the mean variant; 95 percent bootstrap interval of its
     mean over the seeds inside +-0.02 F1 means "pooling does not matter", otherwise the direction is reported.
  3. Patch size: the same for ViT-B/16 minus ViT-B/32 within each pooling.
Writes vit16_cells.csv and vit16_readings.md next to the results folder content. Refuses to apply the readings if a cell has fewer than 10 seeds (use --allow-incomplete to see a
provisional table, never to be quoted).
Usage: python aggregate_vit16.py --results <repo>/results/2026-11_extract --raw ~/orcd/pool/code/quantum/experiments/K_extract_extra_encoders/screen [--dry] [--allow-incomplete]
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.expanduser("~/orcd/pool/code/QML-MedImage-draft")
sys.path.insert(0, REPO)
from qml_exact import stats as qst  # noqa: E402

SETS = ["vit32-in21k-cls", "vit32-in21k-mean", "vit16-in21k-cls", "vit16-in21k-mean"]
QS = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
SEEDS = list(range(10))
MARGIN = 0.02
NBOOT = 10000


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


def boot_ci(x, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(NBOOT, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def merge(set_, results, raw, dry):
    frames, f = [], f"{results}/{set_}/screen.csv"
    if os.path.exists(f):
        frames.append(pd.read_csv(f))
    for g in sorted(glob.glob(f"{raw}/{set_}/screen_q*.csv")):
        frames.append(pd.read_csv(g))
    if not frames:
        return pd.DataFrame(), 0
    D = pd.concat(frames, ignore_index=True)
    key = ["set", "seed", "q"]
    dup = D[D.duplicated(key, keep=False)].sort_values(key)
    mismatch = 0
    for _, g in dup.groupby(key):
        for c in ("f1_qsvm", "f1_lin", "f1_rbf", "auc_qsvm", "g_rbf_to_q"):
            if c in g and np.nanmax(np.abs(g[c].values - g[c].values[0])) > 1e-9:
                mismatch += 1
    D = D.drop_duplicates(key, keep="last").sort_values(["q", "seed"]).reset_index(drop=True)
    D = D[D["q"].isin(QS) & D["seed"].isin(SEEDS)]
    if not dry:
        os.makedirs(f"{results}/{set_}", exist_ok=True)
        D.to_csv(f, index=False)
    return D, mismatch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--dry", action="store_true", help="do not write the merged screen.csv files")
    ap.add_argument("--allow-incomplete", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.results, exist_ok=True)
    frames, mism = [], 0
    for s in SETS:
        D, m = merge(s, a.results, a.raw, a.dry)
        mism += m
        frames.append(D)
    D = pd.concat(frames, ignore_index=True)
    have = D.groupby(["set", "q"]).seed.nunique()
    missing = [(s, q, int(have.get((s, q), 0))) for s in SETS for q in QS if have.get((s, q), 0) < len(SEEDS)]
    print(f"cells with 10 seeds: {len(SETS) * len(QS) - len(missing)} of {len(SETS) * len(QS)}; rows that disagree between merged copies: {mism}")
    if missing:
        print("incomplete cells (set, q, seeds):", missing)
        if not a.allow_incomplete:
            print("not applying the readings: results incomplete")
            sys.exit(2)
    rows = []
    for s in SETS:
        for q in QS:
            g = D[(D.set == s) & (D.q == q)].sort_values("seed")
            if len(g) < 2:
                continue
            x, y = g.f1_qsvm.values, g.f1_rbf.values
            pb, p2 = qst.signflip_p(x, y)
            pw, _ = qst.signflip_p(y, x)
            rows.append(dict(set=s, q=q, n_seeds=len(g), f1_qsvm=x.mean(), f1_lin=g.f1_lin.mean(), f1_rbf=y.mean(), delta_rbf=float((x - y).mean()),
                             delta_lin=float((x - g.f1_lin.values).mean()), wins=int((x > y).sum()), ties=int((x == y).sum()), losses=int((x < y).sum()),
                             p_better=pb, p_worse=pw, auc_qsvm=g.auc_qsvm.mean(), auc_rbf=g.auc_rbf.mean(), conc_frac_lt_1e3=g["conc_offdiag_frac_lt_1e-3"].mean()))
    C = pd.DataFrame(rows)
    C["holm_better"] = holm(C.p_better.values)
    C["holm_worse"] = holm(C.p_worse.values)
    sfx = '_PROVISIONAL' if missing else ''                           # an incomplete screen never overwrites the real outputs
    C.to_csv(f"{a.results}/vit16_cells{sfx}.csv", index=False)

    # ---- readings
    sig_q = C[C.holm_better < 0.05]
    sig_r = C[C.holm_worse < 0.05]
    r1 = len(sig_q) == 0
    contrast = D.assign(c=D.f1_qsvm - D.f1_rbf).groupby(["set", "seed"]).c.mean().unstack("set")      # per seed, mean over q
    def interval(num, den):
        if num not in contrast or den not in contrast:
            return float('nan'), float('nan'), float('nan'), False
        d = (contrast[num] - contrast[den]).values
        lo, hi = boot_ci(d)
        return float(d.mean()), lo, hi, (lo >= -MARGIN and hi <= MARGIN)
    L = ['## Results of the pooling and patch-size screen (pre-registered readings applied mechanically)', '',
         f'Cells: {len(C)} (four sets, q = {", ".join(map(str, QS))}), ten seeds each unless marked; merged rows that disagree: {mism}.', '']
    L += [f'**Reading 1: "No encoder variant gives the QSVM a significant advantage over the balanced RBF" {"holds" if r1 else "does not hold"}.** '
          f'Cells with Holm p below 0.05 in favour of the QSVM (F1, exact sign-flip over the seeds, Holm over {len(C)} cells): {len(sig_q)}'
          + ('' if r1 else ': ' + '; '.join(f'{r.set} q = {int(r.q)} ({r.delta_rbf:+.3f}, Holm p {r.holm_better:.3f})' for r in sig_q.itertuples()))
          + f'. Cells with the RBF significantly ahead: {len(sig_r)}'
          + ('' if not len(sig_r) else ': ' + '; '.join(f'{r.set} q = {int(r.q)} ({r.delta_rbf:+.3f}, Holm p {r.holm_worse:.3f})' for r in sig_r.itertuples())) + '.', '']
    for ps in ('vit32', 'vit16'):
        m, lo, hi, ok = interval(f'{ps}-in21k-cls', f'{ps}-in21k-mean')
        if m != m:
            L.append(f'- Reading 2 ({ps}): not available (a set is missing).')
            continue
        L.append(f'- **Reading 2 ({ps}): pooling {"does not matter" if ok else "matters"}** (CLS minus mean patch, QSVM-minus-RBF F1 contrast averaged over q, mean over seeds {m:+.4f}, 95 percent bootstrap interval [{lo:+.4f}, {hi:+.4f}], margin +-{MARGIN}'
                 + ('' if ok else f'; direction: {"CLS" if m > 0 else "mean patch"} higher') + ').')
    for pool in ('cls', 'mean'):
        m, lo, hi, ok = interval(f'vit16-in21k-{pool}', f'vit32-in21k-{pool}')
        if m != m:
            L.append(f'- Reading 3 ({pool}): not available (a set is missing).')
            continue
        L.append(f'- **Reading 3 ({pool}): patch size {"does not matter" if ok else "matters"}** (ViT-B/16 minus ViT-B/32, same contrast, mean over seeds {m:+.4f}, 95 percent bootstrap interval [{lo:+.4f}, {hi:+.4f}], margin +-{MARGIN}'
                 + ('' if ok else f'; direction: {"ViT-B/16" if m > 0 else "ViT-B/32"} higher') + ').')
    L += ['', 'QSVM minus balanced RBF, test F1, mean over seeds (a star marks Holm p below 0.05 in favour of the QSVM, a dagger in favour of the RBF):', '',
          '| set | ' + ' | '.join(f'q = {q}' for q in QS) + ' | mean over q |', '|---|' + '---|' * (len(QS) + 1)]
    for s in SETS:
        cells = []
        for q in QS:
            r = C[(C.set == s) & (C.q == q)]
            cells.append('n/a' if not len(r) else f'{r.delta_rbf.iloc[0]:+.3f}' + ('*' if r.holm_better.iloc[0] < 0.05 else '') + ('†' if r.holm_worse.iloc[0] < 0.05 else ''))
        L.append(f'| {s} | ' + ' | '.join(cells) + f' | {C[C.set == s].delta_rbf.mean():+.3f} |')
    L += ['', 'Mean test F1 over seeds and q (QSVM, linear, RBF):', '', '| set | QSVM | linear | RBF |', '|---|---|---|---|']
    for s in SETS:
        g = C[C.set == s]
        L.append(f'| {s} | {g.f1_qsvm.mean():.3f} | {g.f1_lin.mean():.3f} | {g.f1_rbf.mean():.3f} |')
    txt = '\n'.join(L) + '\n'
    assert chr(0x2014) not in txt
    if missing:
        txt = '**PROVISIONAL: the screen is incomplete, do not quote.**\n\n' + txt
    open(f'{a.results}/vit16_readings{sfx}.md', 'w', encoding='utf-8').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
