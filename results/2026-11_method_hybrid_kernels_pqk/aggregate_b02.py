#!/usr/bin/env python
"""B02a aggregator: parts_b02/ (six other chest-finding labels, q = 64, 128, 256, 20 seeds) -> b02_contrasts.csv, b02_summary.md. Applies the pre-registered readings of RUNBOOK row B02a
mechanically. Aggregates only (no per-patient values; PhysioNet DUA). Informational comparison with C3 (q = 4, 8, 12) reads parts_b and is outside every reading.
Usage: python aggregate_b02.py [--parts parts_b02] [--c3parts parts_b] [--out .]"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--parts", default="parts_b02")
ap.add_argument("--c3parts", default="parts_b")
ap.add_argument("--out", default=".")
a = ap.parse_args()
MARGIN, TIE, LABELS_N, EXPECT_Q = 0.002, 0.01, 6, (64, 128, 256)
FAMILY = [("HB_cv_select", "bar_cvsel"), ("HB_cv_select", "C7t_cv_select"), ("HB_alignf", "C7t_alignf"), ("HB_cka_select", "C7t_cka_select"), ("pqk_cv", "rbf_cv"), ("fid_cv", "rbf_cv")]
ENC = ["medsiglip-448-v2", "rad-dino"]

res = pd.concat([pd.read_csv(f, usecols=lambda c: c in ("model", "q", "seed", "label", "planted", "method", "auc")) for f in sorted(glob.glob(os.path.join(a.parts, "res_*.csv")))], ignore_index=True)
res = res[res.planted.astype(str) == "none"]
LABELS = sorted(res.label.unique())

_S16 = np.array([[1.0 if (i >> b) & 1 else -1.0 for b in range(16)] for i in range(1 << 16)])
_S4 = np.array([[1.0 if (i >> b) & 1 else -1.0 for b in range(4)] for i in range(1 << 4)])


def signflip_exact(d):
    """one-sided exact sign-flip p (all 2^n sign patterns, n = 20) for mean(d) at least the observed mean."""
    d = np.asarray(d, float)
    n = len(d)
    if n != 20 or np.allclose(d, 0):
        return float("nan") if n != 20 else 1.0
    null = ((_S16 @ d[:16])[:, None] + (_S4 @ d[16:])[None, :]).ravel() / n
    return float(np.mean(null >= d.mean() - 1e-12))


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


def contrasts(df, qs, tag):
    rows = []
    for (lab, model), g in df[df.q.isin(qs)].groupby(["label", "model"]):
        # per seed the mean over the q cells of the regime; a seed counts only if every q of the regime is present
        P = g.pivot_table(index=["seed", "q"], columns="method", values="auc")
        full = P.groupby(level="seed").size() == len(qs)
        P = P[P.index.get_level_values("seed").isin(full[full].index)].groupby(level="seed").mean()
        for ca, cb in FAMILY:
            if ca not in P or cb not in P:
                continue
            d = (P[ca] - P[cb]).dropna().values
            lo, hi = boot(d) if len(d) > 1 else (float("nan"),) * 2
            rows.append(dict(regime=tag, label=lab, model=model, a=ca, b=cb, n_seeds=len(d), mean=float(d.mean()) if len(d) else float("nan"), lo90=lo, hi90=hi, wins=int((d > 0).sum()),
                             p_better=signflip_exact(d), bound=float(max(abs(lo), abs(hi)))))
    return pd.DataFrame(rows)


C = contrasts(res, EXPECT_Q, "q64-256")
n_cells = res.groupby(["label", "model", "q"]).seed.nunique()
n_runs = int(len(res.drop_duplicates(["label", "model", "q", "seed"])))
complete = (n_runs == 720) and bool((n_cells == 20).all()) and len(LABELS) == LABELS_N
C["holm_better"] = holm(C.p_better.fillna(1.0).values) if len(C) else []
C.to_csv(os.path.join(a.out, "b02_contrasts.csv"), index=False)
tag = "" if complete else " (PARTIAL: not all 720 runs exist, readings are partial and not final)"
ahead = C[(C["mean"] > MARGIN) & (C.holm_better < 0.05)]
L = ["# B02a summary: six other chest-finding labels at q = 64, 128, 256 (readings of RUNBOOK row B02a applied mechanically)", "",
     f"Runs: {n_runs} of 720 (labels: {', '.join(LABELS)}); family of reading 1: {len(C)} cells (6 contrasts x 12 label-by-encoder cells).{tag}", ""]
L += [f"**Reading 1: {'the null result extends to large q (no cell of the family has a mean above +0.002 with Holm p below 0.05 in favour of the hybrid or quantum method)' if len(ahead) == 0 else 'some cells are ahead'}**"
      + ("." if len(ahead) == 0 else ": " + "; ".join(f"{r.label} / {r.model}: {r.a} minus {r.b} {r['mean']:+.4f} (Holm p {r.holm_better:.3f})" for _, r in ahead.iterrows()) + "."), ""]
L += ["**Reading 2 (tie at 0.01: larger absolute end of the 90 percent interval at most 0.01):**", ""]
for ca, cb in FAMILY[4:]:
    t = C[(C.a == ca) & (C.b == cb)]
    L.append(f"- {ca} minus {cb}: {int((t.bound <= TIE).sum())} of {len(t)} cells tied; mean over cells {t['mean'].mean():+.4f} (range {t['mean'].min():+.4f} to {t['mean'].max():+.4f}).")
L += ["", "**Reading 3 (alignment-weight lead, `HB_alignf` minus `C7t_alignf`; persists if the mean over the six labels is at least +0.002 and positive in at least 5 of 6 labels; does not persist if at most +0.001; otherwise inconclusive):**", ""]
for m in ENC:
    t = C[(C.a == "HB_alignf") & (C.b == "C7t_alignf") & (C.model == m)]
    if len(t):
        mm, npos = float(t["mean"].mean()), int((t["mean"] > 0).sum())
        v = "persists" if (mm >= MARGIN and npos >= 5) else ("does not persist" if mm <= 0.001 else "inconclusive")
        L.append(f"- {m}: mean over {len(t)} labels {mm:+.4f}, positive in {npos} of {len(t)}: **{v}**" + ("" if len(t) == LABELS_N else " (partial)") + ".")
L += ["", "## Contrasts per cell (q = 64, 128, 256 pooled per seed)", "", "| label | encoder | contrast | seeds | mean | 90% interval | wins | p | Holm p |", "|---|---|---|---|---|---|---|---|---|"]
for _, r in C.sort_values(["a", "b", "label", "model"]).iterrows():
    L.append(f"| {r.label} | {r.model} | {r.a} minus {r.b} | {int(r.n_seeds)} | {r['mean']:+.4f} | [{r.lo90:+.4f}, {r.hi90:+.4f}] | {int(r.wins)} | {r.p_better:.4f} | {r.holm_better:.4f} |")
# reading 4: informational
L += ["", "## Reading 4 (informational, outside every reading): the same contrasts per q, and C3 at q = 4, 8, 12", "", "| regime | contrast | mean over the 12 label-by-encoder cells | range of cell means |", "|---|---|---|---|"]
parts = [(f"q = {q}", contrasts(res, (q,), f"q{q}")) for q in EXPECT_Q]
c3 = glob.glob(os.path.join(a.c3parts, "res_*.csv"))
if c3:
    r3 = pd.concat([pd.read_csv(f, usecols=lambda c: c in ("model", "q", "seed", "label", "planted", "method", "auc")) for f in c3 if "insurance" not in os.path.basename(f)], ignore_index=True)
    r3 = r3[(r3.planted.astype(str) == "none") & r3.label.isin(LABELS) & r3.q.isin((4, 8, 12))]
    if len(r3):
        parts.append(("q = 4, 8, 12 (C3)", contrasts(r3, (4, 8, 12), "C3")))
for name, t in parts:
    for ca, cb in FAMILY:
        s = t[(t.a == ca) & (t.b == cb)]
        if len(s):
            L.append(f"| {name} | {ca} minus {cb} | {s['mean'].mean():+.4f} | {s['mean'].min():+.4f} to {s['mean'].max():+.4f} |")
L += [""]
txt = "\n".join(L) + "\n"
assert chr(0x2014) not in txt
open(os.path.join(a.out, "b02_summary.md"), "w", encoding="utf-8").write(txt)
print(txt[:3000])
