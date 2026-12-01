"""Aggregate raw/ -> all_results.csv, comparison.csv, summary.md (tests as in README.md)."""
import glob, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
from qml_exact.stats import signflip_p

files = sorted(glob.glob(os.path.join(HERE, "raw", "*_s*_results.csv")))
res = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
lit = pd.read_csv(os.path.join(HERE, "raw", "their_literal_results.csv")) if os.path.exists(os.path.join(HERE, "raw", "their_literal_results.csv")) else pd.DataFrame()
res.to_csv(os.path.join(HERE, "all_results.csv"), index=False)
if len(lit): lit.to_csv(os.path.join(HERE, "their_literal.csv"), index=False)
CELL = ["protocol", "task", "N", "q", "band"]
QV, BASE, METRICS = ["qsvm_b1", "qsvm_bw", "qsvm_b1_cvC"], ["linear", "rbf", "rbf_cv", "logreg"], ["acc", "macro_f1"]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(1.0, run)
    return adj


piv = {m: res.pivot_table(index=CELL + ["seed"], columns="classifier", values=m) for m in METRICS}
rows = []
for m in METRICS:
    for cell, g in piv[m].groupby(level=CELL):
        g = g.droplevel(CELL).sort_index()
        for qv in QV:
            if qv not in g or g[qv].isna().any(): continue
            for b in BASE:
                if b not in g or len(g) < 10: continue
                a, bb = g[qv].values, g[b].values
                pb, p2 = signflip_p(a, bb); pw, _ = signflip_p(bb, a)
                rows.append(dict(zip(CELL, cell), metric=m, qsvm=qv, baseline=b, n_seeds=len(a), mean_qsvm=a.mean(), mean_base=bb.mean(),
                                 delta=float((a - bb).mean()), wins=int((a > bb).sum()), ties=int((a == bb).sum()), losses=int((a < bb).sum()),
                                 p_better=pb, p_worse=pw, p_two=p2))
cmp_ = pd.DataFrame(rows)
for c in ["p_better", "p_worse"]:
    cmp_["holm_" + c[2:]] = np.nan
    for _, g in cmp_.groupby(["protocol", "qsvm", "baseline", "metric"]):
        cmp_.loc[g.index, "holm_" + c[2:]] = holm(g[c].values)
cmp_.to_csv(os.path.join(HERE, "comparison.csv"), index=False)


def md(df, fmt="{:.4f}"):
    cols = list(df.columns); L = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows(): L.append("| " + " | ".join(fmt.format(v) if isinstance(v, float) else str(v) for v in r.values) + " |")
    return L


S = ["# R5 summary: MNIST / Fashion-MNIST, the authors' protocol vs the fair protocol", "",
     f"Raw files: {len(files)} (expected 80). Seeds per cell: {res.groupby(CELL).seed.nunique().min()}-{res.groupby(CELL).seed.nunique().max()}.", ""]
if len(lit):
    S += ["## their_literal (7v9, MAX=1000, random_state=255, leaky MinMax, C=1, deterministic)", "",
          "Accuracy on all 200 validation samples / on the first 5 (as in their scripts). Band A.", ""]
    t = lit[lit.band == "A"]
    for q in sorted(t.q.unique()):
        S += [f"q = {q}", ""]
        d = t[t.q == q].pivot_table(index="N", columns="classifier", values="acc").reset_index()
        d5 = t[(t.q == q) & (t.classifier == "qsvm_b1")][["N", "acc_first5"]].rename(columns={"acc_first5": "qsvm_b1 first5"})
        S += md(d.merge(d5, on="N")) + [""]
for proto in ["their", "fair"]:
    for band in ["A", "B"]:
        for m in METRICS:
            S += ["", f"## {proto}, band {band}: mean {m} over 10 seeds", ""]
            d = res[(res.protocol == proto) & (res.band == band)].groupby(["task", "N", "q", "classifier"])[m].mean().unstack("classifier")
            d = d[[c for c in ["qsvm_b1", "qsvm_bw", "qsvm_b1_cvC", "linear", "rbf", "rbf_cv", "logreg"] if c in d]].reset_index()
            S += md(d)
S += ["", "## Win counts (QSVM mean accuracy above baseline) and Holm-significant counts", "",
      "Cells = task x N x q (8 tasks x 3 N x 2 q = 48 for qsvm_b1; 24 for qsvm_bw which only exists at q=8). W = delta > 0; sigW = Holm one-sided p < 0.05 (QSVM better); sigL = Holm p < 0.05 (QSVM worse).", ""]
A = cmp_[cmp_.metric == "acc"]
t = A.groupby(["protocol", "band", "qsvm", "baseline"]).apply(lambda g: pd.Series(dict(
    cells=len(g), W=int((g.delta > 0).sum()), L=int((g.delta < 0).sum()), T=int((g.delta == 0).sum()),
    sigW=int((g.holm_better < 0.05).sum()), sigL=int((g.holm_worse < 0.05).sum()), mean_delta=g.delta.mean()))).reset_index()
S += md(t)
S += ["", "## 7v9 (their task), accuracy, qsvm_b1 vs baselines, per N and q", ""]
d = A[(A.task == "mnist_7v9") & (A.qsvm == "qsvm_b1")][["protocol", "band", "N", "q", "baseline", "mean_qsvm", "mean_base", "delta", "wins", "ties", "losses", "p_better", "holm_better"]]
S += md(d.sort_values(["protocol", "band", "N", "q", "baseline"]))
open(os.path.join(HERE, "summary.md"), "w").write("\n".join(S) + "\n")
print("wrote", len(res), "result rows,", len(cmp_), "comparisons")
