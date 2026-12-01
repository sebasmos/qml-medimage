#!/usr/bin/env python3
"""X12: MIMIC-CXR seed-level summary and DerSimonian-Laird / Hartung-Knapp pooling across independent datasets.

Usage:  python pooling.py        (reads tracked all_results.csv files, writes next to this file)
Design and fixed reading: RUNBOOK.md. No random numbers. Aggregates only.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RES = REPO / "results"
MARGINS = [0.02, 0.05]


# ------------------------------------------------------------------ estimator (numpy)
def dl_hk(y, v, level=0.95):
    """DerSimonian-Laird random effects with Hartung-Knapp intervals. y: unit means, v: within-unit variances."""
    y = np.asarray(y, float); v = np.asarray(v, float); k = len(y)
    if k < 2 or np.any(v <= 0):
        raise ValueError("need k >= 2 and positive variances")
    w = 1.0 / v
    mu_fe = float(np.sum(w * y) / np.sum(w))
    Q = float(np.sum(w * (y - mu_fe) ** 2))
    df = k - 1
    C = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0
    ws = 1.0 / (v + tau2)
    mu = float(np.sum(ws * y) / np.sum(ws))
    var_dl = 1.0 / float(np.sum(ws))
    q = float(np.sum(ws * (y - mu) ** 2) / df)
    var_hk = q * var_dl
    var_hkm = max(1.0, q) * var_dl
    a = 1 - level
    z = stats.norm.ppf(1 - a / 2); t = stats.t.ppf(1 - a / 2, df)
    out = dict(k=k, mu_fe=mu_fe, Q=Q, df=df, p_Q=float(stats.chi2.sf(Q, df)), tau2=tau2, tau=tau2 ** 0.5,
               I2=max(0.0, (Q - df) / Q) if Q > 0 else 0.0, mu=mu,
               se_dl=var_dl ** 0.5, lo_dl=mu - z * var_dl ** 0.5, hi_dl=mu + z * var_dl ** 0.5,
               q_hk=q, se_hk=var_hk ** 0.5, lo_hk=mu - t * var_hk ** 0.5, hi_hk=mu + t * var_hk ** 0.5,
               se_hkm=var_hkm ** 0.5, lo_hkm=mu - t * var_hkm ** 0.5, hi_hkm=mu + t * var_hkm ** 0.5)
    if k >= 3:
        tp = stats.t.ppf(1 - a / 2, k - 2); s = (tau2 + var_hkm) ** 0.5
        out.update(pi_lo=mu - tp * s, pi_hi=mu + tp * s)
    else:
        out.update(pi_lo=np.nan, pi_hi=np.nan)
    return out


def t_interval(x, level=0.95, ratio=None):
    """Mean and t interval of seed-level values; with ratio = n_test/n_train the Nadeau-Bengio variance."""
    x = np.asarray(x, float); n = len(x); m = float(x.mean()); sd = float(x.std(ddof=1))
    se = sd * np.sqrt(1.0 / n + (ratio if ratio is not None else 0.0))
    t = stats.t.ppf(1 - (1 - level) / 2, n - 1)
    return m, sd, m - t * se, m + t * se


def inside(lo, hi, d):
    return bool(lo > -d and hi < d)


def reading(lo, hi):
    if inside(lo, hi, 0.02):
        r = "inside 0.02"
    elif inside(lo, hi, 0.05):
        r = "inside 0.05, not inside 0.02"
    else:
        r = "not inside 0.05"
    if lo > 0:
        r += "; interval above zero"
    elif hi < 0:
        r += "; interval below zero"
    return r


# ------------------------------------------------------------------ seed-level contrasts per unit
def seed_contrast(df, cells, clf_col, metric, qc, cc):
    """Returns (Series D_s indexed by seed, n_cells, mean n_test/n_train) using cells with all seeds present."""
    w = df.pivot(index=cells + ["seed"], columns=clf_col, values=metric)      # raises on duplicates
    d = (w[qc] - w[cc]).dropna().unstack("seed")                             # cells x seeds
    d = d.dropna(axis=0, how="any")
    rt = df.assign(_r=df.n_test / df.n_train).groupby(cells)._r.mean()
    ratio = float(rt.reindex(d.index).mean())
    return d.mean(axis=0), int(d.shape[0]), ratio


def unit_row(unit, source, metric, contrast, D, n_cells, ratio):
    n = len(D); m = float(D.mean()); var = float(D.var(ddof=1))
    return dict(unit=unit, source=source, metric=metric, contrast=contrast, n_cells=n_cells, n_seeds=n,
                ratio_test_train=ratio, y=m, sd_seed=var ** 0.5, v_naive=var / n, v_nb=var * (1.0 / n + ratio),
                n_seeds_positive=int((D > 0).sum()))


def build_units(tuned):
    rows, per_seed = [], {}
    u = pd.read_csv(RES / "2026-11_method_uci_datasets" / "all_results.csv")
    u = u[u.q > 0]
    qc, cc = ("qsvm_b1", "rbf_cv") if tuned else ("qsvm_b1", "rbf_bal")
    for ds, g in u.groupby("dataset", sort=True):
        D, nc, rt = seed_contrast(g, ["dataset", "q"], "classifier", "bal_acc", qc, cc)
        rows.append(dict(group="tabular", **unit_row(ds, "2026-11_method_uci_datasets", "bal_acc", f"{qc} minus {cc}", D, nc, rt)))
    m = pd.read_csv(RES / "2026-11_method_mnist_fmnist" / "all_results.csv")
    m = m[(m.protocol == "fair") & (m.band == "B")].copy()
    m["n_train"] = m["N"]
    m["dataset"] = np.where(m.task.str.startswith("fmnist"), "fashion_mnist", "mnist")
    qc, cc = ("qsvm_b1_cvC", "rbf_cv") if tuned else ("qsvm_b1", "rbf")
    for ds, g in m.groupby("dataset", sort=False):
        D, nc, rt = seed_contrast(g, ["task", "N", "q"], "classifier", "acc", qc, cc)
        rows.append(dict(group="image", **unit_row(ds, "2026-11_method_mnist_fmnist", "acc", f"{qc} minus {cc}", D, nc, rt)))
    qc, cc = ("qsvm_bal", "svm_rbf_cv") if tuned else ("qsvm_bal", "svm_rbf_bal")
    r = pd.read_csv(RES / "2026-11_rerun_v2" / "all_results.csv")
    D, nc, rt = seed_contrast(r, ["model", "q"], "classifier", "test_f1", qc, cc)
    rows.append(dict(group="chest", **unit_row("mimic_cxr", "2026-11_rerun_v2", "test_f1", f"{qc} minus {cc}", D, nc, rt)))
    c = pd.read_csv(RES / "2026-11_method_chexpert_insurance" / "all_results.csv")
    D, nc, rt = seed_contrast(c, ["model", "q"], "classifier", "test_f1", qc, cc)
    rows.append(dict(group="chest", **unit_row("chexpert", "2026-11_method_chexpert_insurance", "test_f1", f"{qc} minus {cc}", D, nc, rt)))
    return pd.DataFrame(rows)


ANALYSES = [("P1", ["tabular"], "ten public tabular datasets"),
            ("P2", ["tabular", "image"], "P1 plus MNIST and Fashion-MNIST"),
            ("P3", ["tabular", "image", "chest"], "P2 plus MIMIC-CXR and CheXpert")]


def pooled_rows(U, comparator):
    out = []
    for name, groups, desc in ANALYSES:
        g = U[U.group.isin(groups)]
        for vname in ["naive", "nb"]:
            v = g[f"v_{vname}"].values.astype(float).copy()
            floored = v <= 0
            if floored.any():
                v[floored] = v[~floored].min()
            y = g.y.values
            r = dl_hk(y, v)
            r90 = dl_hk(y, v, level=0.90)
            um, usd, ulo, uhi = t_interval(y)
            row = dict(analysis=name, description=desc, comparator=comparator, variance=vname,
                       units=";".join(g.unit), n_floored=int(floored.sum()), **r,
                       lo90_hkm=r90["lo_hkm"], hi90_hkm=r90["hi_hkm"],
                       unweighted_mean=um, unweighted_lo=ulo, unweighted_hi=uhi,
                       min_unit=float(y.min()), max_unit=float(y.max()), n_units_positive=int((y > 0).sum()))
            for d in MARGINS:
                row[f"inside_{d}"] = inside(r["lo_hkm"], r["hi_hkm"], d)
            row["reading"] = reading(r["lo_hkm"], r["hi_hkm"])
            out.append(row)
    return out


# ------------------------------------------------------------------ part (a)
MIMIC_CONTRASTS = [("qsvm_bal", "svm_rbf_bal", "primary"), ("qsvm_bal", "svm_rbf_cv", "secondary"),
                   ("qsvm_bal_b0.25", "svm_rbf_bal", "secondary"), ("qsvm_bal", "svm_linear_bal", "secondary")]


def mimic_part():
    r = pd.read_csv(RES / "2026-11_rerun_v2" / "all_results.csv")
    rows, seedrows = [], []
    for metric in ["test_f1", "test_auc"]:
        for qc, cc, role in MIMIC_CONTRASTS:
            for sub in ["all"] + sorted(r.model.unique()):
                g = r if sub == "all" else r[r.model == sub]
                D, nc, rt = seed_contrast(g, ["model", "q"], "classifier", metric, qc, cc)
                m, sd, lo, hi = t_interval(D.values)
                _, _, lo90, hi90 = t_interval(D.values, level=0.90)
                _, _, lonb, hinb = t_interval(D.values, ratio=rt)
                rows.append(dict(metric=metric, contrast=f"{qc} minus {cc}",
                                 role=role if metric == "test_f1" else "secondary", cells=sub, n_cells=nc,
                                 n_seeds=len(D), mean=m, sd_seed=sd, lo95=lo, hi95=hi, lo90=lo90, hi90=hi90,
                                 lo95_nb=lonb, hi95_nb=hinb, ratio_test_train=rt,
                                 n_seeds_positive=int((D > 0).sum()),
                                 inside_0_02=inside(lo, hi, 0.02), inside_0_05=inside(lo, hi, 0.05),
                                 inside_0_02_nb=inside(lonb, hinb, 0.02), inside_0_05_nb=inside(lonb, hinb, 0.05),
                                 reading=reading(lo, hi), reading_nb=reading(lonb, hinb)))
                if sub == "all":
                    for s, val in D.items():
                        seedrows.append(dict(metric=metric, contrast=f"{qc} minus {cc}", cells=sub, n_cells=nc,
                                             seed=int(s), mean_contrast_over_cells=float(val)))
    return pd.DataFrame(rows), pd.DataFrame(seedrows)


def main():
    A, PS = mimic_part()
    A.to_csv(HERE / "mimic_summary.csv", index=False, float_format="%.6g")
    PS.to_csv(HERE / "mimic_per_seed.csv", index=False, float_format="%.6g")
    Us, Ps = [], []
    for tuned, comp in [(False, "class-weighted RBF, default C (primary)"), (True, "tuned RBF (sensitivity)")]:
        U = build_units(tuned)
        U.insert(0, "comparator", comp)
        Us.append(U)
        Ps += pooled_rows(U, comp)
    U = pd.concat(Us, ignore_index=True)
    P = pd.DataFrame(Ps)
    U.to_csv(HERE / "units.csv", index=False, float_format="%.6g")
    P.to_csv(HERE / "pooled.csv", index=False, float_format="%.6g")

    L = ["# X12 summary (generated by pooling.py; design and reading in RUNBOOK.md)", "",
         "Differences are quantum minus classical. Part (a) is a summary over seeds, not a meta-analysis.", "",
         "## Part (a): MIMIC-CXR, one value per seed (mean over cells), paired t interval over 10 seeds", "",
         "| metric | contrast | role | cells | n cells | mean | 95% interval | 95% interval, Nadeau-Bengio | seeds above zero | reading | reading, Nadeau-Bengio |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in A.iterrows():
        L.append(f"| {r['metric']} | {r['contrast']} | {r['role']} | {r['cells']} | {r['n_cells']} | {r['mean']:+.4f} | "
                 f"[{r['lo95']:+.4f}, {r['hi95']:+.4f}] | [{r['lo95_nb']:+.4f}, {r['hi95_nb']:+.4f}] | "
                 f"{r['n_seeds_positive']} of {r['n_seeds']} | {r['reading']} | {r['reading_nb']} |")
    L += ["", "## Part (b): units (one row per independent dataset)", "",
          "| comparator | unit | metric | contrast | cells | mean diff | sd over seeds | seeds above zero |", "|---|---|---|---|---|---|---|---|"]
    for _, r in U.iterrows():
        L.append(f"| {r['comparator']} | {r['unit']} | {r['metric']} | {r['contrast']} | {r['n_cells']} | {r['y']:+.4f} | "
                 f"{r['sd_seed']:.4f} | {r['n_seeds_positive']} of {r['n_seeds']} |")
    L += ["", "## Part (b): pooled difference, DerSimonian-Laird with Hartung-Knapp", "",
          "| analysis | comparator | variance | k | pooled diff | 95% modified Hartung-Knapp (primary) | 95% Hartung-Knapp | 95% DerSimonian-Laird normal | tau | I2 | Q (p) | 95% prediction interval | unweighted mean and t interval | units above zero | reading |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in P.iterrows():
        L.append(f"| {r['analysis']} | {r['comparator']} | {r['variance']} | {r['k']} | {r['mu']:+.4f} | "
                 f"[{r['lo_hkm']:+.4f}, {r['hi_hkm']:+.4f}] | [{r['lo_hk']:+.4f}, {r['hi_hk']:+.4f}] | "
                 f"[{r['lo_dl']:+.4f}, {r['hi_dl']:+.4f}] | {r['tau']:.4f} | {r['I2']:.2f} | {r['Q']:.1f} ({r['p_Q']:.3g}) | "
                 f"[{r['pi_lo']:+.4f}, {r['pi_hi']:+.4f}] | {r['unweighted_mean']:+.4f} [{r['unweighted_lo']:+.4f}, {r['unweighted_hi']:+.4f}] | "
                 f"{r['n_units_positive']} of {r['k']} | {r['reading']} |")
    L.append("")
    (HERE / "summary.md").write_text("\n".join(L))
    print("units:", len(U), "pooled rows:", len(P), "mimic rows:", len(A), "floored units:", int(P.n_floored.sum()))


if __name__ == "__main__":
    main()
