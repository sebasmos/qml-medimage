"""Pooled seed-level tests of QSVM edge. Design: README.md (committed before running)."""
import itertools, os, warnings
_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 2))  # repo root
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
Q = [4, 5, 6, 8, 9, 10, 11, 12, 16]
Q_PLC = [4, 8, 11, 16]
V2 = os.path.join(_REPO, "results/2026-11_rerun_v2/all_results.csv")
N2 = os.path.join(_REPO, "results/2026-11_method_stacking_diversity/all_results.csv")
OUT = os.path.dirname(os.path.abspath(__file__))
ENC = ["rad-dino", "medsiglip-v2", "vit-b32-timm"]
FLIPS = np.array(list(itertools.product([1, -1], repeat=10)))

def cells(df, a, b, metric, qs, enc):
    d = df[(df.model == enc) & df.q.isin(qs)].pivot_table(index=["seed", "q"], columns="classifier", values=metric)
    return (d[a] - d[b]).dropna().rename("delta").reset_index()

def test(cd, qs):
    sm = cd.groupby("seed").delta.mean().values
    n = len(sm); assert n == 10
    obs = sm.mean()
    null = (FLIPS * sm).mean(1)
    p = float((np.abs(null) >= abs(obs) - 1e-15).mean())
    rng = np.random.default_rng(0)
    bm = sm[rng.integers(0, n, (10000, n))].mean(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    sd = sm.std(ddof=1)
    r = dict(n_seeds=n, n_q=len(qs), mean_delta=obs, ci_low=lo, ci_high=hi, p_signflip=p,
             cohen_dz=obs / sd if sd > 0 else np.nan, seeds_positive=int((sm > 0).sum()))
    cd = cd.copy(); cd["qf"] = cd.q.astype(str)
    try:
        m = smf.mixedlm("delta ~ C(qf, Sum)", cd, groups=cd["seed"]).fit(reml=True)
        r.update(mixed_coef=m.params["Intercept"], mixed_se=m.bse["Intercept"], mixed_p=m.pvalues["Intercept"])
    except Exception as e:
        r.update(mixed_coef=np.nan, mixed_se=np.nan, mixed_p=np.nan)
    try:
        o = smf.ols("delta ~ C(qf, Sum)", cd).fit(cov_type="cluster", cov_kwds={"groups": cd["seed"].values}, use_t=True)
        r.update(cr_coef=o.params["Intercept"], cr_se=o.bse["Intercept"], cr_p=o.pvalues["Intercept"])
    except Exception:
        r.update(cr_coef=np.nan, cr_se=np.nan, cr_p=np.nan)
    return r

def holm(ps):
    ps = np.array(ps); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, k in enumerate(o):
        run = max(run, (len(ps) - i) * ps[k]); adj[k] = min(1, run)
    return adj

v2 = pd.read_csv(V2); n2 = pd.read_csv(N2)
n2 = n2.rename(columns={"method": "classifier"})
n2["model"] = n2.model.replace({"medsiglip-448-v2": "medsiglip-v2"})
rows = []
comps = [("primary", "qsvm_bal", "svm_linear_bal"), ("secondary", "qsvm_bal_b0.25", "svm_linear_bal"),
         ("secondary", "qsvm_bal", "svm_rbf_cv"), ("secondary", "qsvm_bal", "svm_rbf_bal")]
for metric in ["test_f1", "test_auc"]:
    for fam, a, b in comps:
        blk = []
        for enc in ENC:
            blk.append(dict(family=fam if metric == "test_f1" else "sensitivity_auc", metric=metric, a=a, b=b, encoder=enc,
                            **test(cells(v2, a, b, metric, Q, enc), Q)))
        adj = holm([r["p_signflip"] for r in blk])
        for r, h in zip(blk, adj): r["p_holm_3enc"] = h
        rows += blk
# placebos
for enc in ["rad-dino", "medsiglip-v2"]:
    rows.append(dict(family="placebo_a_rbf4_vs_linear", metric="test_f1", a="svm_rbf4", b="svm_linear", encoder=enc,
                     p_holm_3enc=np.nan, **test(cells(n2, "svm_rbf4", "svm_linear", "test_f1", Q_PLC, enc), Q_PLC)))
for enc in ENC:
    rows.append(dict(family="placebo_b_rbf_bal_vs_linear_bal", metric="test_f1", a="svm_rbf_bal", b="svm_linear_bal", encoder=enc,
                     p_holm_3enc=np.nan, **test(cells(v2, "svm_rbf_bal", "svm_linear_bal", "test_f1", Q, enc), Q)))
# QSVM vs linear on the placebo q-grid for reference (n2 file)
for enc in ["rad-dino", "medsiglip-v2"]:
    rows.append(dict(family="ref_qsvm_b1_vs_linear_on_n2_grid", metric="test_f1", a="qsvm_b1", b="svm_linear", encoder=enc,
                     p_holm_3enc=np.nan, **test(cells(n2, "qsvm_b1", "svm_linear", "test_f1", Q_PLC, enc), Q_PLC)))
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/pooled_tests.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
cols = ["family", "metric", "a", "b", "encoder", "mean_delta", "ci_low", "ci_high", "p_signflip", "p_holm_3enc", "cohen_dz", "seeds_positive", "mixed_coef", "mixed_p", "cr_p"]
print(res[cols].round(4).to_string())
with open(f"{OUT}/summary.md", "w") as f:
    f.write("# Pooled edge tests (aggregates only)\n\nSee README.md for design. Metric test_f1 unless stated.\n\n")
    f.write(res[cols].round(4).to_markdown(index=False))
