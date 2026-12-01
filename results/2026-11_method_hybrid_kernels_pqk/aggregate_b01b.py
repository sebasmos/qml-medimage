#!/usr/bin/env python
"""B01b aggregator: parts_b01b_c12/, parts_b01b_c7m/ and the stored B01 cell (parts_b01, Fashion-MNIST coat/pullover, q = 64, unplanted) -> b01b_cells.csv, b01b_summary.md.
Applies the pre-registered readings of RUNBOOK row B01b mechanically. Public data only.
Reading 0: the recomputed C7t_<rule> and rbf_cv must reproduce the stored B01 values (same seeds) to within 1e-6 AUC, else the run is invalid.
Reading 1/2: contrasts HB_avg and HB_cka_select minus C12_<rule> and minus C7m_<rule> (same rule on both sides): a lead survives if mean > +0.002 and Holm p < 0.05 (Holm over the four);
all four survive: not explained by width flexibility or set structure; none survives: attributed to weak matched classical sets; otherwise mixed.
Reading 3 (beside, outside the readings): alignf and cv_select analogues, and C12_<rule>, C7m_<rule> minus rbf_cv.
Usage: python aggregate_b01b.py [--out .]"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=".")
a = ap.parse_args()
MARGIN, TOL = 0.002, 1e-6
MODEL, Q = "fmnist_coat_pullover", 64


def load(d):
    fs = sorted(glob.glob(os.path.join(d, "res_*.csv")))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def signflip(d, n_mc=200000, seed=0):
    d = np.asarray(d, float)
    obs = float(np.mean(d))
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    rng = np.random.default_rng(seed)
    ge = tot = 0
    for _ in range(n_mc // 20000):
        null = (rng.choice([-1.0, 1.0], size=(20000, len(d))) * d[None, :]).mean(axis=1)
        ge += int((null >= obs - 1e-12).sum())
        tot += 20000
    return (1 + ge) / (1 + tot)


def boot(d, seed=0):
    d = np.asarray(d, float)
    m = np.random.default_rng(seed).choice(d, size=(10000, len(d)), replace=True).mean(axis=1)
    return float(np.percentile(m, 5)), float(np.percentile(m, 95))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj, run = np.empty(m), 0.0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


st = load("parts_b01")
st = st[(st.model == MODEL) & (st.q == Q) & (st.planted.astype(str) == "none")]
PS = st.pivot_table(index="seed", columns="method", values="auc")
P = {}
for c, nm in (("c12", "C12"), ("c7m", "C7m")):
    r = load(f"parts_b01b_{c}")
    P[nm] = r.pivot_table(index="seed", columns="method", values="auc") if len(r) else pd.DataFrame()
n12, n7m = len(P["C12"]), len(P["C7m"])
RULES = ["avg", "cka_select", "cv_select", "alignf"]
# reading 0
chk = []
for nm in ("C12", "C7m"):
    if not len(P[nm]):
        continue
    for m in ["rbf_cv"] + [f"C7t_{r}" for r in RULES]:
        s = P[nm].index.intersection(PS.index)
        chk.append(dict(control=nm, method=m, seeds=len(s), max_abs_diff=float((P[nm].loc[s, m] - PS.loc[s, m]).abs().max())))
chk = pd.DataFrame(chk)
valid = bool(len(chk) and (chk.max_abs_diff <= TOL).all())
complete = (n12 == 100 and n7m == 100)
rows = []
for nm in ("C12", "C7m"):
    if not len(P[nm]):
        continue
    for rule in RULES:
        s = P[nm].index.intersection(PS.index)
        d = (PS.loc[s, f"HB_{rule}"] - P[nm].loc[s, f"{nm}_{rule}"]).values
        lo, hi = boot(d)
        rows.append(dict(a=f"HB_{rule}", b=f"{nm}_{rule}", family="registered" if rule in ("avg", "cka_select") else "beside", n_seeds=len(d), mean=float(d.mean()), lo90=lo, hi90=hi, wins=int((d > 0).sum()), p_better=signflip(d)))
    for rule in RULES:
        s = P[nm].index.intersection(PS.index)
        d = (P[nm].loc[s, f"{nm}_{rule}"] - P[nm].loc[s, "rbf_cv"]).values
        lo, hi = boot(d)
        rows.append(dict(a=f"{nm}_{rule}", b="rbf_cv", family="beside", n_seeds=len(d), mean=float(d.mean()), lo90=lo, hi90=hi, wins=int((d > 0).sum()), p_better=signflip(d)))
C = pd.DataFrame(rows)
C["holm_better"] = np.nan
reg = C.family == "registered"
if reg.any():
    C.loc[reg, "holm_better"] = holm(C.loc[reg, "p_better"].values)
C.to_csv(os.path.join(a.out, "b01b_cells.csv"), index=False)
R = C[reg].copy()
R["survives"] = (R["mean"] > MARGIN) & (R.holm_better < 0.05)
L = ["# B01b summary: matched classical controls C12 and C7m on the Fashion-MNIST 64-qubit cell (readings of RUNBOOK row B01b applied mechanically)", "",
     f"Seeds: C12 {n12}, C7m {n7m} of 100 ({'complete' if complete else 'PARTIAL: readings below are partial and not final'}).", "",
     f"**Reading 0 (validity):** recomputed `C7t_<rule>` and `rbf_cv` against the stored B01 values: largest absolute AUC difference {chk.max_abs_diff.max():.2e} over {len(chk)} checks (tolerance {TOL:.0e}): {'valid' if valid else 'INVALID, no reading is made'}.", ""]
if valid and len(R):
    ns = int(R.survives.sum())
    verdict = ("all four contrasts survive: the hybrid lead on this cell is not explained by width flexibility or by set structure" if ns == len(R) == 4 else
               "no contrast survives: the lead is attributed to weak matched classical sets, no evidence of a contribution of the quantum members" if ns == 0 and len(R) == 4 else
               f"mixed: {ns} of {len(R)} contrasts survive (see the table)")
    L += [f"**Readings 1 and 2: {verdict}.** A lead survives a control if the mean is above +{MARGIN} and the Holm p (over the four) is below 0.05.", "",
          "| contrast | seeds | mean | 90% interval | wins | p | Holm p | survives |", "|---|---|---|---|---|---|---|---|"]
    for _, r in R.iterrows():
        L.append(f"| {r.a} minus {r.b} | {int(r.n_seeds)} | {r['mean']:+.4f} | [{r.lo90:+.4f}, {r.hi90:+.4f}] | {int(r.wins)}/{int(r.n_seeds)} | {r.p_better:.4f} | {r.holm_better:.4f} | {'yes' if r.survives else 'no'} |")
    L += ["", "**Reading 3 (beside, outside the readings):**", "", "| contrast | seeds | mean | 90% interval | wins |", "|---|---|---|---|---|"]
    for _, r in C[C.family == "beside"].iterrows():
        L.append(f"| {r.a} minus {r.b} | {int(r.n_seeds)} | {r['mean']:+.4f} | [{r.lo90:+.4f}, {r.hi90:+.4f}] | {int(r.wins)}/{int(r.n_seeds)} |")
L += [""]
txt = "\n".join(L) + "\n"
assert chr(0x2014) not in txt
open(os.path.join(a.out, "b01b_summary.md"), "w", encoding="utf-8").write(txt)
print(txt)
