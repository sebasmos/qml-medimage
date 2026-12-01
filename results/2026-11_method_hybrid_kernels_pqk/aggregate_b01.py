#!/usr/bin/env python
"""B01 aggregator: parts_b01/ -> b01_cells.csv, b01_summary.md. Applies the pre-registered readings of RUNBOOK row B01 mechanically. Public data only.
Per (dataset, q) cell and contrast: mean test-AUC difference over seeds, 90 percent bootstrap interval (10,000 resamples of the seeds), wins/ties/losses, paired one-sided sign-flip p
(exact for up to 16 seeds, otherwise Monte Carlo with 200,000 random sign vectors and the +1 correction), Holm over the whole family of unplanted cells.
Usage: python aggregate_b01.py [--parts parts_b01] [--out .]"""
import argparse
import glob
import itertools
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--parts", default="parts_b01")
ap.add_argument("--out", default=".")
a = ap.parse_args()
AHEAD_MARGIN, TIE_BOUND = 0.002, 0.01
CONTRASTS = [("fid_cv", "rbf_cv"), ("pqk_cv", "rbf_cv"), ("fid_rule", "rbf_cv"), ("pqk_rule", "rbf_cv"), ("fid_cv", "bar_cvsel"), ("pqk_cv", "bar_cvsel"),
             ("HB_avg", "C7t_avg"), ("HB_alignf", "C7t_alignf"), ("HB_cka_select", "C7t_cka_select"), ("HB_cv_select", "C7t_cv_select")]    # every contrast has a classical counterpart: the family of reading 1
EXTRA = [("HB_avg", "rbf_cv"), ("HB_cka_select", "rbf_cv"), ("HB_alignf", "rbf_cv"), ("HB_cv_select", "rbf_cv"), ("C7t_avg", "rbf_cv"), ("C7t_cka_select", "rbf_cv")]      # added 4 Nov after an independent review, not part of any reading
QQ = [("pqk_cv", "fid_cv"), ("pqk_rule", "fid_rule")]      # quantum against quantum: reported separately (clarification of 4 Nov, see RUNBOOK row B01), never part of reading 1
HEAD = [("fid_cv", "rbf_cv"), ("pqk_cv", "rbf_cv"), ("HB_alignf", "C7t_alignf")]
res = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.parts, "res_*.csv")))], ignore_index=True)
geo = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.parts, "geo_*.csv")))], ignore_index=True)
res["planted"] = res.planted.astype(str)
geo["planted"] = geo.planted.astype(str)


def signflip(d, n_mc=200000, seed=0):
    d = np.asarray(d, float)
    n, obs = len(d), float(np.mean(d))
    if n == 0 or np.allclose(d, 0):
        return 1.0, 1.0
    if n <= 16:
        s = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
        null = (s * d[None, :]).mean(axis=1)
        return float(np.mean(null >= obs - 1e-12)), float(np.mean(null <= obs + 1e-12))
    rng = np.random.default_rng(seed)
    ge = le = tot = 0
    for _ in range(n_mc // 20000):
        null = (rng.choice([-1.0, 1.0], size=(20000, n)) * d[None, :]).mean(axis=1)
        ge += int((null >= obs - 1e-12).sum())
        le += int((null <= obs + 1e-12).sum())
        tot += 20000
    return (1 + ge) / (1 + tot), (1 + le) / (1 + tot)


def nb(d, g):
    """Nadeau-Bengio corrected 90 percent interval (added 4 Nov after an independent review): the variance of the mean over J overlapping re-splits is (1/J + n_test/n_train) s^2, not s^2 / J."""
    from scipy import stats
    d = np.asarray(d, float)
    J = len(d)
    ratio = float((g.n_test / g.ntrain).iloc[0])
    se = float(d.std(ddof=1) * np.sqrt(1 / J + ratio))
    t = float(stats.t.ppf(0.95, J - 1))
    return dict(lo90_nb=float(d.mean() - t * se), hi90_nb=float(d.mean() + t * se), z_nb=float(d.mean() / se) if se > 0 else float("nan"))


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


rows = []
for (model, q, planted), g in res.groupby(["model", "q", "planted"]):
    P = g.pivot_table(index="seed", columns="method", values="auc")
    for ca, cb in CONTRASTS + QQ + EXTRA:
        if ca not in P or cb not in P:
            continue
        d = (P[ca] - P[cb]).dropna().values
        if len(d) < 2:
            continue
        pb, pw = signflip(d)
        lo, hi = boot(d)
        rows.append(dict(model=model, q=int(q), planted=planted, family="quantum_vs_quantum" if (ca, cb) in QQ else ("added_after_review" if (ca, cb) in EXTRA else "classical"), a=ca, b=cb, n_seeds=len(d), mean=float(d.mean()), lo90=lo, hi90=hi, wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
                         p_better=pb, p_worse=pw, bound=float(max(abs(lo), abs(hi))), **nb(d, g)))
C = pd.DataFrame(rows)
fam = (C.planted == "none") & (C.family == "classical")
famq = (C.planted == "none") & (C.family == "quantum_vs_quantum")
C["holm_better"] = np.nan
C["holm_worse"] = np.nan
for mask in (fam, famq):
    if mask.any():
        C.loc[mask, "holm_better"] = holm(C.loc[mask, "p_better"].values)
        C.loc[mask, "holm_worse"] = holm(C.loc[mask, "p_worse"].values)
C.to_csv(os.path.join(a.out, "b01_cells.csv"), index=False)
U = C[fam]
Q = C[famq]
ahead = U[(U["mean"] > AHEAD_MARGIN) & (U.holm_better < 0.05)]
behind = U[(U["mean"] < -AHEAD_MARGIN) & (U.holm_worse < 0.05)]
L = ["# B01 summary: the tuned, bandwidth-matched and hybrid comparisons on public non-medical data (readings of RUNBOOK row B01 applied mechanically)", "",
     f"Cells: {len(U)} unplanted (dataset, q, contrast) cells with a classical counterpart (reading 1 family); seeds per cell: " + ", ".join(f"{m} q={int(q)}: {int(g.n_seeds.max())}" for (m, q), g in U.groupby(['model', 'q'])) + ".", ""]
L += [f"**Reading 1: {'no quantum or hybrid method is ahead of its tuned or matched classical counterpart' if len(ahead) == 0 else 'some quantum or hybrid methods are ahead'}.** Ahead = mean test-AUC difference above {AHEAD_MARGIN} and Holm-corrected one-sided sign-flip p below 0.05 over all {len(U)} cells: {len(ahead)} cells"
      + ("." if len(ahead) == 0 else ": " + "; ".join(f"{r.model} q = {r.q}: {r.a} minus {r.b} {r['mean']:+.4f} (Holm p {r.holm_better:.3f})" for _, r in ahead.iterrows()) + ".")
      + f" The classical counterpart is significantly ahead (mean below -{AHEAD_MARGIN}, Holm p below 0.05) in {len(behind)} cells.", ""]
L += ["**Reading 2: the three headline contrasts** (test AUC, mean difference over seeds, 90 percent interval, wins/ties/losses, bound = smallest margin that contains the interval; tie at 0.01 if the bound is at most 0.01):", "",
      "| dataset | q | contrast | seeds | mean | 90% interval | W/T/L | bound | tie at 0.01 |", "|---|---|---|---|---|---|---|---|---|"]
for (m, q), g in U.groupby(["model", "q"]):
    for ca, cb in HEAD:
        r = g[(g.a == ca) & (g.b == cb)]
        if len(r):
            r = r.iloc[0]
            L.append(f"| {m} | {int(q)} | {ca} minus {cb} | {int(r.n_seeds)} | {r['mean']:+.4f} | [{r.lo90:+.4f}, {r.hi90:+.4f}] | {int(r.wins)}/{int(r.ties)}/{int(r.losses)} | {r.bound:.4f} | {'yes' if r.bound <= TIE_BOUND else 'no'} |")
L += ["", f"**Reported separately (quantum against quantum, not part of reading 1; Holm over its own {len(Q)} cells):** projected minus fidelity kernel, test AUC.", "",
      "| dataset | q | contrast | seeds | mean | 90% interval | W/T/L | Holm p (projected ahead) |", "|---|---|---|---|---|---|---|---|"]
for _, r in Q.sort_values(["model", "q", "a"]).iterrows():
    L.append(f"| {r.model} | {int(r.q)} | {r.a} minus {r.b} | {int(r.n_seeds)} | {r['mean']:+.4f} | [{r.lo90:+.4f}, {r.hi90:+.4f}] | {int(r.wins)}/{int(r.ties)}/{int(r.losses)} | {r.holm_better:.3f} |")
L += [""]
pl = C[(C.planted == "pqk") & (C.family == "classical")]
lines = []
for (m, q), g in pl.groupby(["model", "q"]):
    r = g[(g.a == "pqk_cv") & (g.b == "rbf_cv")]
    if len(r):
        r = r.iloc[0]
        lines.append(f"{m} q = {int(q)}: pqk_cv minus rbf_cv {r['mean']:+.4f} [{r.lo90:+.4f}, {r.hi90:+.4f}] over {int(r.n_seeds)} seeds, {'detected' if r.lo90 > 0 else 'NOT detected'}")
L += ["**Reading 3 (positive control, labels planted from the projected kernel, 10 percent flipped): " + ("; ".join(lines) if lines else "not run") + ".** A planted advantage that is detected means a null result on the same data is informative; one that is not detected means the exclusion statements for that data set have no calibration.", ""]
cl = []
for (m, q), g in geo[geo.planted == "none"].groupby(["model", "q"]):
    if int(q) >= 64:
        fb, fr = g[g.kernel == "fid_b1"]["frac_below_1e-3"].mean(), g[g.kernel == "fid_rule"]["frac_below_1e-3"].mean()
        cl.append(f"{m} q = {int(q)}: share of near-zero off-diagonal training entries {fb:.3f} at angle scale 1, {fr:.3f} at the bandwidth rule ({'concentration is a bandwidth property' if fb > 0.5 and fr < 0.5 else 'not as stated'})")
L += ["**Reading 4 (concentration at q = 64):** " + ("; ".join(cl) if cl else "not run") + ".", ""]
reg = C[(C.planted == "none") & ((C.family == "classical") | ((C.a == "pqk_cv") & (C.b == "fid_cv")))].copy()
reg["h"] = holm(reg.p_better.values)
n_reg = int(((reg["mean"] > AHEAD_MARGIN) & (reg.h < 0.05)).sum())
L += ["## Added after the independent review of 4 Nov (not part of any pre-registered reading)", "",
      f"**Reading 1 under the family as registered.** The registered family had {len(reg)} cells (it included `pqk_cv` minus `fid_cv`): {n_reg} cells are ahead by the rule (the five projected-over-fidelity cells and the two hybrid cells below); after the clarification the family has {len(U)} cells and {len(ahead)} ahead. "
      f"The clarification was written after a test run of the aggregator on about 40 percent of the runs had shown `pqk_cv` minus `fid_cv` positive; the second quantum-against-quantum contrast, `pqk_rule` minus `fid_rule`, was added to the separate table and was never registered.", "",
      "**The two hybrid cells against the tuned RBF itself** (Fashion-MNIST, 64 qubits; contrasts added after the review): the hybrid sets are ahead of their matched classical sets because those sets sit below the tuned RBF.", "",
      "| contrast | mean | 90% interval | wins |", "|---|---|---|---|"]
for a_, b_ in EXTRA:
    r = C[(C.model == "fmnist_coat_pullover") & (C.q == 64) & (C.planted == "none") & (C.a == a_) & (C.b == b_)]
    if len(r):
        r = r.iloc[0]
        L.append(f"| {a_} minus {b_} | {r['mean']:+.4f} | [{r.lo90:+.4f}, {r.hi90:+.4f}] | {int(r.wins)}/100 |")
bar = res[(res.model == "fmnist_coat_pullover") & (res.q == 64) & (res.planted == "none")].pivot_table(index="seed", columns="method", values="auc")
L += ["", f"Mean test AUC at 64 qubits on Fashion-MNIST: tuned RBF {bar['rbf_cv'].mean():.4f}, cross-validated classical bar {bar['bar_cvsel'].mean():.4f}, hybrid sets {bar['HB_avg'].mean():.4f} (average), {bar['HB_cka_select'].mean():.4f} (CKA selection), {bar['HB_alignf'].mean():.4f} (alignment weights), {bar['HB_cv_select'].mean():.4f} (cross-validated selection); the bar is above every hybrid set.", "",
      "**Sensitivity to the overlap of the splits (Nadeau-Bengio).** The 100 seeds of DYRK1A are re-splits of one fixed set of 1,036 molecules (828 training, 104 test molecules), so the variance of the mean difference is (1/100 + 104/828) s^2, 13.6 times the naive s^2/100 (the standard error is 3.7 times larger). Corrected 90 percent intervals of the headline contrasts on DYRK1A (the Fashion-MNIST draws overlap by about 11 percent, so their naive intervals are close to valid):", "",
      "| q | contrast | mean | corrected 90% interval | z | tie at 0.01 |", "|---|---|---|---|---|---|"]
for q_ in (4, 8, 12, 64):
    for a_, b_ in HEAD[:2]:
        r = C[(C.model == "dyrk1a") & (C.q == q_) & (C.planted == "none") & (C.a == a_) & (C.b == b_)].iloc[0]
        L.append(f"| {q_} | {a_} minus {b_} | {r['mean']:+.4f} | [{r.lo90_nb:+.4f}, {r.hi90_nb:+.4f}] | {r.z_nb:+.1f} | {'yes' if max(abs(r.lo90_nb), abs(r.hi90_nb)) <= TIE_BOUND else 'no'} |")
L += [""]
txt = "\n".join(L) + "\n"
assert chr(0x2014) not in txt
open(os.path.join(a.out, "b01_summary.md"), "w", encoding="utf-8").write(txt)
print(txt)
