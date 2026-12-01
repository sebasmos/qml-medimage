"""Aggregate raw/ -> all_results.csv, geometry.csv, comparison.csv, summary.md (pre-registered tests, see README)."""
import glob, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
from qml_exact.stats import signflip_p

res = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, "raw", "*_results.csv")))], ignore_index=True)
geo = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, "raw", "*_geometry.csv")))], ignore_index=True)
ds = pd.read_csv(os.path.join(HERE, "datasets.csv")).set_index("name")
res.to_csv(os.path.join(HERE, "all_results.csv"), index=False)
geo.to_csv(os.path.join(HERE, "geometry.csv"), index=False)
names = [n for n in ds.index if n in set(res.dataset)]
qprim = {n: min(8, int(ds.loc[n, "n_features"])) for n in names}
METRICS = ["bal_acc", "f1_min", "auc"]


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


rows = []
for n in names:
    d = res[res.dataset == n]
    for q in sorted(d.q.unique()):
        if q == 0:
            continue
        kind = "primary_q" if q == qprim[n] else "q16"
        for qs in ["qsvm_b1", "qsvm_b0.25"]:
            for base in ["rbf_bal", "linear_bal", "rbf_cv"]:
                for m in METRICS:
                    a = d[(d.q == q) & (d.classifier == qs)].sort_values("seed")[m].values
                    b = d[(d.q == q) & (d.classifier == base)].sort_values("seed")[m].values
                    if len(a) != len(b) or len(a) < 10:
                        continue
                    pb, p2 = signflip_p(a, b)
                    pw, _ = signflip_p(b, a)
                    rows.append(dict(dataset=n, q=q, qkind=kind, qsvm=qs, baseline=base, metric=m, n_seeds=len(a),
                                     mean_qsvm=a.mean(), mean_base=b.mean(), delta=float((a - b).mean()),
                                     sd_delta=float((a - b).std(ddof=1)),
                                     wins=int((a > b).sum()), ties=int((a == b).sum()), losses=int((a < b).sum()),
                                     p_better=pb, p_worse=pw, p_two=p2))
cmp_ = pd.DataFrame(rows)
for c in ["p_better", "p_worse", "p_two"]:
    cmp_["holm_" + c[2:]] = np.nan
    for _, g in cmp_.groupby(["qkind", "qsvm", "baseline", "metric"]):
        cmp_.loc[g.index, "holm_" + c[2:]] = holm(g[c].values)
cmp_.to_csv(os.path.join(HERE, "comparison.csv"), index=False)

L = ["# R2 summary: fair QSVM pipeline on standard binary datasets", "",
     f"Datasets completed: {len(names)} (10 seeds each; primary QSVM = beta 1 at q = min(8, n_features); primary metric = balanced accuracy).", ""]
L += ["## Datasets", "", "| dataset | rows | features | minority frac | q |", "|---|---|---|---|---|"]
for n in names:
    qq = sorted(int(q) for q in res[res.dataset == n].q.unique() if q > 0)
    L.append(f"| {n} | {ds.loc[n, 'n_rows']} | {ds.loc[n, 'n_features']} | {ds.loc[n, 'minority_frac']:.3f} | {qq} |")
for m, title in [("bal_acc", "mean balanced accuracy"), ("f1_min", "mean minority-class F1"), ("auc", "mean AUC")]:
    L += ["", f"## {title} (mean over 10 seeds)", "",
          "| dataset | q | qsvm b1 | qsvm b0.25 | linear bal | rbf bal | rbf cv | RF (orig) | GB (orig) |", "|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        d = res[res.dataset == n]
        ceil = {c: d[d.classifier == c][m].mean() for c in ["rf_orig", "gb_orig"]}
        for q in sorted(x for x in d.q.unique() if x > 0):
            v = {c: d[(d.q == q) & (d.classifier == c)][m].mean() for c in ["qsvm_b1", "qsvm_b0.25", "linear_bal", "rbf_bal", "rbf_cv"]}
            L.append(f"| {n} | {int(q)} | " + " | ".join(f"{v[c]:.4f}" for c in v) + f" | {ceil['rf_orig']:.4f} | {ceil['gb_orig']:.4f} |")
P = cmp_[(cmp_.qkind == "primary_q") & (cmp_.qsvm == "qsvm_b1") & (cmp_.metric == "bal_acc")]
L += ["", "## Primary paired comparisons (balanced accuracy, QSVM b1 at primary q; exact sign-flip over 10 seeds, Holm over datasets)", "",
      "| dataset | vs | delta | W/T/L | p better (raw) | Holm better | Holm worse | p two (raw) | Holm two |", "|---|---|---|---|---|---|---|---|---|"]
for base in ["rbf_bal", "linear_bal", "rbf_cv"]:
    for _, r in P[P.baseline == base].iterrows():
        L.append(f"| {r.dataset} | {base} | {r.delta:+.4f} | {r.wins}/{r.ties}/{r.losses} | {r.p_better:.4f} | {r.holm_better:.4f} | {r.holm_worse:.4f} | {r.p_two:.4f} | {r.holm_two:.4f} |")
nd = len(names)
Pr, Pl = P[P.baseline == "rbf_bal"], P[P.baseline == "linear_bal"]
h1_n = int((Pr.holm_two >= 0.05).sum())
band = int((Pr.delta.abs() < 0.01).sum())
verdict = "SUPPORTED" if h1_n >= 6 else "NOT SUPPORTED"
L += ["", "## Pre-registered claims", "",
      f"- H1 (QSVM vs balanced RBF not significantly different, Holm two-sided p >= 0.05): {h1_n} of {nd} datasets -> {verdict} (majority threshold 6 of 10). Datasets with |mean delta| < 0.01: {band} of {nd}.",
      f"- H2 vs balanced RBF: QSVM better (Holm one-sided p < 0.05) on {int((Pr.holm_better < 0.05).sum())}, worse on {int((Pr.holm_worse < 0.05).sum())} of {nd}.",
      f"- H2 vs balanced linear: QSVM better on {int((Pl.holm_better < 0.05).sum())}, worse on {int((Pl.holm_worse < 0.05).sum())} of {nd}.",
      f"- Mean delta over datasets (bal acc): vs RBF {Pr.delta.mean():+.4f}, vs linear {Pl.delta.mean():+.4f}; datasets with mean delta > 0: vs RBF {int((Pr.delta > 0).sum())}, vs linear {int((Pl.delta > 0).sum())}."]
geo["ratio"] = geo["s_q"] / geo["s_rbf"]
gt = geo.groupby(["dataset", "q"]).agg(g_rbf_to_q=("g_rbf_to_q", "mean"), g_q_to_rbf=("g_q_to_rbf", "mean"), s_q=("s_q", "mean"),
                                       s_rbf=("s_rbf", "mean"), ratio_sQ_sRBF=("ratio", "mean"),
                                       eff_rank_q=("eff_rank_q", "mean"), eff_rank_rbf=("eff_rank_rbf", "mean"),
                                       offdiag_mean_q=("offdiag_mean_q", "mean"), offdiag_sd_q=("offdiag_sd_q", "mean")).reset_index()
gt.to_csv(os.path.join(HERE, "geometry_summary.csv"), index=False)
L += ["", "## Geometry (beta 1, lam = 1e-2 N; mean over seeds)", "",
      "| dataset | q | g(RBF->Q) | g(Q->RBF) | s_Q | s_RBF | s_Q/s_RBF | eff rank Q | eff rank RBF | offdiag mean Q | offdiag sd Q |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for _, r in gt.iterrows():
    L.append(f"| {r.dataset} | {int(r.q)} | {r.g_rbf_to_q:.3f} | {r.g_q_to_rbf:.3f} | {r.s_q:.2f} | {r.s_rbf:.2f} | {r.ratio_sQ_sRBF:.3f} | {r.eff_rank_q:.1f} | {r.eff_rank_rbf:.1f} | {r.offdiag_mean_q:.4f} | {r.offdiag_sd_q:.4f} |")
open(os.path.join(HERE, "summary.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
