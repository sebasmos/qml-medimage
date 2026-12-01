#!/usr/bin/env python3
"""R6: equivalence (TOST + 90% bootstrap CI) of QSVM vs classical from existing per-seed CSVs. No model fitting.

Usage: python run.py [BASE]   (BASE default: repo root). Outputs next to this file.
"""
import sys, os, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
BASE = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else REPO
OUT = Path(__file__).resolve().parent
DELTAS = [0.01, 0.02, 0.03]
B = 10000
ALPHA = 0.05
rng = np.random.default_rng(20261101)
TQ = stats.t.ppf(1 - ALPHA, 9)  # one-sided 5% => two-sided 90%

PATHS = {
    "step4": "results/2026-11_rerun_v2",
    "r1": "results/2026-11_method_best_classical",
    "r2": "results/2026-11_method_uci_datasets",
    "r3": "results/2026-11_method_encoding_range",
    "r4": "results/2026-11_method_chexpert_insurance",
    "r5": "results/2026-11_method_mnist_fmnist",
}


def load(k):
    p = BASE / PATHS[k] / "all_results.csv"
    if not p.exists():
        print(f"MISSING per-seed file for {k}: {p}")
        return None
    return pd.read_csv(p)


def wide_of(df, cells, clf, metric):
    idx = cells + ["n_train", "n_test", "seed"]
    w = df.pivot(index=idx, columns=clf, values=metric)  # raises on duplicate rows
    return w.reset_index()


# ---------------------------------------------------------------- loaders
def set_step4():
    d = load("step4")
    if d is None: return None
    d = d.rename(columns={"model": "encoder"})
    w = wide_of(d, ["encoder", "q"], "classifier", "test_f1")
    pairs = []
    for qc, tag in [("qsvm_bal", "beta1"), ("qsvm_bal_b0.25", "beta0.25")]:
        for cc in ["svm_linear_bal", "svm_rbf_bal", "svm_rbf_cv"]:
            pairs.append((f"{qc} vs {cc}", qc, cc))
    pairs += [("qsvm_unbal vs svm_linear_unbal (Band A)", "qsvm_unbal", "svm_linear_unbal"),
              ("qsvm_unbal vs svm_rbf_unbal (Band A)", "qsvm_unbal", "svm_rbf_unbal")]
    return dict(w=w, cells=["encoder", "q"], pairs=pairs, metric="test_f1",
                subsets=lambda c: ["all", c["encoder"]], family=lambda c: "all")


def set_r1():
    d = load("r1")
    if d is None: return None
    d = d.copy()
    cl = d[d.featureset == "pca"]          # same PCA-q features only; 'full' excluded on purpose
    qs = d[d.featureset == "qsvm"]
    ref = cl.groupby(["model", "seed"])[["n_train", "n_test"]].first().reset_index()
    qs = qs.drop(columns=["n_train", "n_test"]).merge(ref, on=["model", "seed"], how="left")
    d2 = pd.concat([cl, qs], ignore_index=True).rename(columns={"model": "encoder"})
    d2["q"] = d2["q"].astype(str)
    w = wide_of(d2, ["encoder", "q"], "classifier", "test_f1")
    # best classical per cell, picked on mean CV F1 (clean) and on mean test F1 (oracle)
    clf = ["logreg", "svm_rbf", "mlp", "rf", "hgb"]
    cvm = cl.rename(columns={"model": "encoder"}).assign(q=lambda x: x.q.astype(str)) \
        .groupby(["encoder", "q", "classifier"]).agg(cv=("cv_f1", "mean"), te=("test_f1", "mean")).reset_index()
    pick_cv = cvm.loc[cvm.groupby(["encoder", "q"]).cv.idxmax()].set_index(["encoder", "q"]).classifier
    pick_te = cvm.loc[cvm.groupby(["encoder", "q"]).te.idxmax()].set_index(["encoder", "q"]).classifier
    w["best_cv"] = [w.loc[i, pick_cv[(w.loc[i, "encoder"], w.loc[i, "q"])]] for i in w.index]
    w["best_test"] = [w.loc[i, pick_te[(w.loc[i, "encoder"], w.loc[i, "q"])]] for i in w.index]
    w.attrs["picks_cv"] = pick_cv.to_dict(); w.attrs["picks_te"] = pick_te.to_dict()
    pairs = [(f"{qc} vs {cc}", qc, cc) for qc in ["qsvm_bal", "qsvm_bal_b0.25"]
             for cc in clf + ["best_cv", "best_test"]]
    return dict(w=w, cells=["encoder", "q"], pairs=pairs, metric="test_f1",
                subsets=lambda c: ["all", c["encoder"]], family=lambda c: "all", extra=(pick_cv, pick_te))


def set_r2():
    d = load("r2")
    if d is None: return None
    d = d[d.q > 0]
    w = wide_of(d, ["dataset", "q"], "classifier", "bal_acc")
    pairs = [(f"{qc} vs {cc}", qc, cc) for qc in ["qsvm_b1", "qsvm_b0.25"]
             for cc in ["rbf_bal", "linear_bal", "rbf_cv"]]
    return dict(w=w, cells=["dataset", "q"], pairs=pairs, metric="bal_acc",
                subsets=lambda c: ["all", c["dataset"]], family=lambda c: "all")


def set_r3():
    d = load("r3")
    if d is None: return None
    qs = d[d.kind == "qsvm"][["dataset", "model", "q", "seed", "n_train", "n_test", "variant", "cl_key", "test_f1"]]
    cl = d[d.kind != "qsvm"]
    cw = cl.pivot(index=["dataset", "model", "q", "seed", "variant"], columns="kind", values="test_f1").reset_index()
    cw = cw.rename(columns={"variant": "cl_key"})
    w = qs.merge(cw, on=["dataset", "model", "q", "seed", "cl_key"], how="left", validate="m:1")
    w = w.rename(columns={"test_f1": "qsvm"})
    miss = w[["svm_rbf_bal", "svm_linear_bal"]].isna().any(axis=1).sum()
    print(f"r3: qsvm rows without matching classical row: {miss} of {len(w)}")
    w = w.dropna(subset=["svm_rbf_bal", "svm_linear_bal"])
    pairs = [("qsvm vs svm_rbf_bal", "qsvm", "svm_rbf_bal"), ("qsvm vs svm_linear_bal", "qsvm", "svm_linear_bal")]
    return dict(w=w, cells=["dataset", "model", "q", "variant"], pairs=pairs, metric="test_f1",
                subsets=lambda c: [c["variant"], f"{c['variant']}|{c['dataset']}", "ALL"],
                family=lambda c: c["variant"])


def set_r4():
    d = load("r4")
    if d is None: return None
    d = d.rename(columns={"model": "encoder"})
    w = wide_of(d, ["encoder", "q"], "classifier", "test_f1")
    pairs = [(f"{qc} vs {cc}", qc, cc) for qc in ["qsvm_bal", "qsvm_bal_b0.25"]
             for cc in ["svm_linear_bal", "svm_rbf_bal", "svm_rbf_cv"]]
    pairs += [("qsvm_unbal vs svm_linear_unbal (Band A)", "qsvm_unbal", "svm_linear_unbal"),
              ("qsvm_unbal vs svm_rbf_unbal (Band A)", "qsvm_unbal", "svm_rbf_unbal")]
    return dict(w=w, cells=["encoder", "q"], pairs=pairs, metric="test_f1",
                subsets=lambda c: ["all", c["encoder"]], family=lambda c: "all")


def set_r5():
    d = load("r5")
    if d is None: return None
    d = d.copy()
    d["n_train"] = d["N"]
    w = wide_of(d, ["task", "protocol", "N", "q", "band"], "classifier", "acc")
    pairs = [("qsvm_b1 vs rbf (untuned)", "qsvm_b1", "rbf"),
             ("qsvm_b1_cvC vs rbf_cv (tuned)", "qsvm_b1_cvC", "rbf_cv"),
             ("qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF)", "qsvm_b1", "rbf_cv"),
             ("qsvm_b1 vs linear", "qsvm_b1", "linear")]
    fam = lambda c: f"{c['protocol']}|band{c['band']}|N{c['N']}"
    return dict(w=w, cells=["task", "protocol", "N", "q", "band"], pairs=pairs, metric="acc",
                subsets=lambda c: [fam(c), f"{c['protocol']}|band{c['band']}|allN"], family=fam)


# ---------------------------------------------------------------- statistics
def signflip_p(u):
    """Exact one-sided sign-flip p for H0: symmetric about 0 vs mean(u) > 0 (u = d +/- delta)."""
    n = len(u)
    if n <= 16:
        s = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    else:
        s = rng.choice([-1, 1], size=(20000, n))
    obs = u.mean()
    return float((((s * u).mean(1)) >= obs - 1e-15).mean())


def cell_stats(d, ratio):
    n = len(d); m = d.mean(); sd = d.std(ddof=1); se = sd / np.sqrt(n)
    bm = d[rng.integers(0, n, (B, n))].mean(1)
    lo, hi = np.percentile(bm, [5, 95])
    se_nb = sd * np.sqrt(1 / n + ratio)
    out = dict(n_seeds=n, mean_diff=m, sd=sd, ci90_lo=lo, ci90_hi=hi,
               bound_boot=max(abs(lo), abs(hi)), bound_t=abs(m) + TQ * se, bound_nb=abs(m) + TQ * se_nb)
    for dl in DELTAS:
        if se > 0:
            pl = stats.t.sf((m + dl) / se, n - 1)
            pu = stats.t.cdf((m - dl) / se, n - 1)
            p = max(pl, pu)
        else:
            p = 0.0 if abs(m) < dl else 1.0
        pf = max(signflip_p(d + dl), signflip_p(dl - d))
        out[f"p_tost_t_{dl}"] = p
        out[f"p_tost_flip_{dl}"] = pf
        out[f"equiv_ci_{dl}"] = bool(lo > -dl and hi < dl)
        out[f"equiv_nb_{dl}"] = bool(out["bound_nb"] < dl)
    return out


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def group_stats(Dm):
    """Dm: cells x seeds matrix of d. Seed-cluster bootstrap + cell bootstrap, union CI."""
    m = Dm.mean(1); mean = m.mean(); ns = Dm.shape[1]; nc = Dm.shape[0]
    colm = Dm.mean(0)
    bs = colm[rng.integers(0, ns, (B, ns))].mean(1)
    lo_s, hi_s = np.percentile(bs, [5, 95])
    if nc > 1:
        bc = m[rng.integers(0, nc, (B, nc))].mean(1)
        lo_c, hi_c = np.percentile(bc, [5, 95])
    else:
        lo_c, hi_c = lo_s, hi_s
    lo, hi = min(lo_s, lo_c), max(hi_s, hi_c)
    return dict(mean_diff=mean, ci_seed_lo=lo_s, ci_seed_hi=hi_s, ci_cell_lo=lo_c, ci_cell_hi=hi_c,
                ci90_lo=lo, ci90_hi=hi, bound=max(abs(lo), abs(hi)))


# ---------------------------------------------------------------- main
def main():
    rows, seedmat = [], {}
    sets = {"step4": set_step4, "r1": set_r1, "r2": set_r2, "r3": set_r3, "r4": set_r4, "r5": set_r5}
    missing, extra = [], {}
    for sname, fn in sets.items():
        S = fn()
        if S is None:
            missing.append(sname); continue
        extra[sname] = S.get("extra")
        w = S["w"]
        for cellkey, g in w.groupby(S["cells"], sort=True):
            cellkey = cellkey if isinstance(cellkey, tuple) else (cellkey,)
            cd = dict(zip(S["cells"], cellkey))
            cid = "|".join(str(x) for x in cellkey)
            g = g.sort_values("seed")
            ratio = float((g.n_test / g.n_train).iloc[0])
            for lab, qc, cc in S["pairs"]:
                if qc not in g or cc not in g: continue
                s = (g[qc] - g[cc]).dropna()
                if len(s) < 5: continue
                st = cell_stats(s.values.astype(float), ratio)
                st.update(set=sname, comparison=lab, cell=cid, family=S["family"](cd),
                          subsets=";".join(S["subsets"](cd)), metric=S["metric"],
                          mean_q=g[qc].mean(), mean_c=g[cc].mean(), n_test=float(g.n_test.iloc[0]),
                          n_train=float(g.n_train.iloc[0]), **{f"c_{k}": v for k, v in cd.items()})
                rows.append(st)
                seedmat[(sname, lab, cid)] = pd.Series(s.values.astype(float), index=g.loc[s.index, "seed"].values)
    cell = pd.DataFrame(rows)
    # Holm per (set, comparison, family), per delta, on the t-TOST p
    for dl in DELTAS:
        cell[f"p_holm_{dl}"] = np.nan
        for _, ix in cell.groupby(["set", "comparison", "family"]).groups.items():
            cell.loc[ix, f"p_holm_{dl}"] = holm(cell.loc[ix, f"p_tost_t_{dl}"].values)
        cell[f"equiv_holm_{dl}"] = cell[f"p_holm_{dl}"] < ALPHA
    lead = ["set", "comparison", "family", "cell", "metric", "n_seeds", "n_train", "n_test", "mean_q", "mean_c",
            "mean_diff", "sd", "ci90_lo", "ci90_hi", "bound_boot", "bound_t", "bound_nb"]
    cell = cell[lead + [c for c in cell.columns if c not in lead]]
    cell.to_csv(OUT / "equivalence_by_cell.csv", index=False, float_format="%.6g")

    # set-level groups
    srows = []
    cell["_subs"] = cell.subsets.str.split(";")
    ex = cell.explode("_subs")
    for (sname, lab, sub), g in ex.groupby(["set", "comparison", "_subs"], sort=True):
        mats = [seedmat[(sname, lab, c)] for c in g.cell]
        seeds = sorted(set.intersection(*[set(s.index) for s in mats]))
        Dm = np.vstack([s.loc[seeds].values for s in mats])
        gs = group_stats(Dm)
        r = dict(set=sname, comparison=lab, subset=sub, n_cells=len(g), n_seeds=len(seeds), metric=g.metric.iloc[0],
                 mean_q=g.mean_q.mean(), mean_c=g.mean_c.mean(), **gs,
                 min_cell_diff=g.mean_diff.min(), max_cell_diff=g.mean_diff.max(),
                 median_cell_bound=g.bound_boot.median(), max_cell_bound=g.bound_boot.max(),
                 median_n_test=g.n_test.median())
        for dl in DELTAS:
            r[f"set_equiv_{dl}"] = bool(gs["ci90_lo"] > -dl and gs["ci90_hi"] < dl)
            r[f"frac_ci_{dl}"] = g[f"equiv_ci_{dl}"].mean()
            r[f"frac_holm_{dl}"] = g[f"equiv_holm_{dl}"].mean()
            r[f"frac_nb_{dl}"] = g[f"equiv_nb_{dl}"].mean()
        srows.append(r)
    summ = pd.DataFrame(srows)
    summ.to_csv(OUT / "equivalence_summary.csv", index=False, float_format="%.6g")
    write_md(summ, cell, missing, extra)
    print("cells:", len(cell), "summary rows:", len(summ), "missing:", missing)


def fmt_row(r):
    f = lambda k: "/".join(f"{r[f'{k}_{d}']:.2f}" for d in DELTAS)
    return (f"| {r['set']} | {r['comparison']} | {r['subset']} | {r['n_cells']} | {r['mean_diff']:+.4f} | "
            f"[{r['ci90_lo']:+.4f}, {r['ci90_hi']:+.4f}] | {r['bound']:.4f} | {f('frac_ci')} | {f('frac_holm')} | "
            f"{'yes' if r['set_equiv_0.02'] else 'no'} |")


def write_md(summ, cell, missing, extra):
    hdr = ("| set | comparison | subset | cells | mean diff (Q - C) | 90% CI | equiv. bound | share of cells equiv. at "
           "0.01/0.02/0.03 (CI) | same, Holm-TOST | set-level equiv. at 0.02 |\n|---|---|---|---|---|---|---|---|---|---|")
    L = ["# R6 summary: equivalence of QSVM and classical models (TOST, 90% CI, margins 0.01/0.02/0.03)", "",
         "Differences are quantum minus classical (metric per set in `equivalence_summary.csv`: minority F1 for step4/R1/R3/R4, "
         "balanced accuracy for R2, accuracy for R5). CI = union of seed-cluster and cell-level bootstrap (10,000 each); "
         "equivalence bound = max(|lo|,|hi|) of that CI = smallest margin at which the set-level tie holds. "
         "Shares are descriptive counts of cells (cells are dependent: shared seeds, images, encoders). "
         "Missing per-seed files: " + (", ".join(missing) if missing else "none") + ".", ""]
    def block(title, sub):
        L.extend([f"## {title}", "", hdr])
        for _, r in sub.iterrows(): L.append(fmt_row(r))
        L.append("")
    block("Band B and Band A analog, clean MIMIC (step4), all cells", summ[(summ.set == "step4") & (summ.subset == "all")])
    block("Step4 per encoder", summ[(summ.set == "step4") & (summ.subset != "all")])
    block("R1 best classical, PCA-q features only", summ[(summ.set == "r1") & (summ.subset == "all")])
    block("R1 per encoder", summ[(summ.set == "r1") & (summ.subset != "all")])
    block("R2 ten UCI sets, all cells", summ[(summ.set == "r2") & (summ.subset == "all")])
    block("R2 per dataset", summ[(summ.set == "r2") & (summ.subset != "all")])
    r3 = summ[(summ.set == "r3") & (summ.subset.isin(["E0", "ALL"]) | summ.subset.str.startswith("E0|"))]
    block("R3 encodings: E0, E0 per dataset, and all variants pooled", r3)
    block("R4 CheXpert / insurance, all cells", summ[(summ.set == "r4") & (summ.subset == "all")])
    block("R4 per encoder", summ[(summ.set == "r4") & (summ.subset != "all")])
    block("R5 MNIST / Fashion-MNIST, all N pooled per protocol and band", summ[(summ.set == "r5") & summ.subset.str.endswith("allN")])
    block("R5 per N", summ[(summ.set == "r5") & ~summ.subset.str.endswith("allN")])
    # robustness of per-cell to Nadeau-Bengio
    L.extend(["## Robustness: share of cells equivalent after Nadeau-Bengio variance correction (all subsets 'all'/'allN'/'ALL')", "",
              "| set | comparison | subset | cells | nb 0.01/0.02/0.03 | median per-cell bound (bootstrap) | max per-cell bound |", "|---|---|---|---|---|---|---|"])
    for _, r in summ[summ.subset.isin(["all", "ALL"]) | summ.subset.str.endswith("allN")].iterrows():
        L.append(f"| {r['set']} | {r['comparison']} | {r['subset']} | {r['n_cells']} | "
                 + "/".join(f"{r[f'frac_nb_{d}']:.2f}" for d in DELTAS)
                 + f" | {r['median_cell_bound']:.4f} | {r['max_cell_bound']:.4f} |")
    L.append("")
    if extra.get("r1") is not None:
        pcv, pte = extra["r1"]
        L.extend(["## R1 classical picked as 'best' per cell", "", "| encoder | q | best by CV F1 | best by test F1 |", "|---|---|---|---|"])
        for k in pcv.index:
            L.append(f"| {k[0]} | {k[1]} | {pcv[k]} | {pte[k]} |")
        L.append("")
    (OUT / "summary.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
