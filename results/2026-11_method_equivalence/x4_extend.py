#!/usr/bin/env python3
"""X4: Holm counts, post hoc 0.05 margin, flip table and conservative rule for the R6 equivalence tests.

Usage:  python x4_extend.py        (reads the tracked files T and regen_py311/ R, writes x4/)
Design and decision rule: X4_RUNBOOK.md. No random numbers are drawn here.
"""
import sys
sys.dont_write_bytecode = True
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
RDIR = HERE / "regen_py311"
OUT = HERE / "x4"
PRE = [0.01, 0.02, 0.03]
POST = [0.05]
MARGINS = PRE + POST
ALPHA = 0.05
KEY = ["set", "comparison", "cell"]

# the 11 rows of the paper table (same list as equivalence() in the paper's build_tables.py)
PAPER = [("Band B: QSVM against class-weighted RBF", "step4", "qsvm_bal vs svm_rbf_bal", "all"),
         ("Band B: QSVM against class-weighted linear", "step4", "qsvm_bal vs svm_linear_bal", "all"),
         ("Band B: QSVM against tuned RBF", "step4", "qsvm_bal vs svm_rbf_cv", "all"),
         ("Best tuned classical model on the same reduced features", "r1", "qsvm_bal vs best_cv", "all"),
         ("Ten public datasets: QSVM against class-balanced RBF", "r2", "qsvm_b1 vs rbf_bal", "all"),
         ("MNIST and Fashion-MNIST: QSVM (tuned C) against tuned RBF, unweighted", "r5",
          "qsvm_b1_cvC vs rbf_cv (tuned)", "fair|bandA|allN"),
         ("MNIST and Fashion-MNIST: QSVM (tuned C) against tuned RBF, class-weighted", "r5",
          "qsvm_b1_cvC vs rbf_cv (tuned)", "fair|bandB|allN"),
         ("Ten public datasets: QSVM against class-balanced linear", "r2", "qsvm_b1 vs linear_bal", "all"),
         ("Second chest set: QSVM against class-weighted linear", "r4", "qsvm_bal vs svm_linear_bal", "all"),
         ("Band A: QSVM against unweighted linear", "step4", "qsvm_unbal vs svm_linear_unbal (Band A)", "all"),
         ("QSVM against random forest (reduced features)", "r1", "qsvm_bal vs rf", "all")]


def load_run():
    argv = sys.argv
    sys.argv = [str(HERE / "run.py")]
    spec = importlib.util.spec_from_file_location("r6run", HERE / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.argv = argv
    return mod


def contrasts(mod):
    """Per-seed contrasts, same cells, pairs and filters as run.main(); no statistics, no rng."""
    out = {}
    sets = {"step4": mod.set_step4, "r1": mod.set_r1, "r2": mod.set_r2, "r3": mod.set_r3, "r4": mod.set_r4,
            "r5": mod.set_r5}
    for sname, fn in sets.items():
        S = fn()
        if S is None:
            raise SystemExit("missing input for " + sname)
        for cellkey, g in S["w"].groupby(S["cells"], sort=True):
            cellkey = cellkey if isinstance(cellkey, tuple) else (cellkey,)
            cid = "|".join(str(x) for x in cellkey)
            g = g.sort_values("seed")
            for lab, qc, cc in S["pairs"]:
                if qc not in g or cc not in g:
                    continue
                s = (g[qc] - g[cc]).dropna()
                if len(s) < 5:
                    continue
                out[(sname, lab, cid)] = pd.Series(s.values.astype(float), index=g.loc[s.index, "seed"].values)
    return out


def tost_t(d, dl):
    n = len(d); m = d.mean(); sd = d.std(ddof=1); se = sd / np.sqrt(n)
    if se > 0:
        return float(max(stats.t.sf((m + dl) / se, n - 1), stats.t.cdf((m - dl) / se, n - 1)))
    return 0.0 if abs(m) < dl else 1.0


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p, kind="stable")
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def as_bool(s):
    return s.astype(str).str.strip().str.lower().eq("true")


def sig6(x):
    return float("%.6g" % x)


def main():
    OUT.mkdir(exist_ok=True)
    T = pd.read_csv(HERE / "equivalence_by_cell.csv")
    R = pd.read_csv(RDIR / "equivalence_by_cell.csv")
    TS = pd.read_csv(HERE / "equivalence_summary.csv")
    RS = pd.read_csv(RDIR / "equivalence_summary.csv")
    log = []
    assert len(T) == len(R) and (T[KEY].values == R[KEY].values).all(), "cell keys differ between T and R"
    SK = ["set", "comparison", "subset"]
    assert len(TS) == len(RS) and (TS[SK].values == RS[SK].values).all(), "summary keys differ between T and R"
    assert (T["family"].astype(str).values == R["family"].astype(str).values).all()

    # ---------------- flips between T and R
    flips, colrows = [], []
    for name, A, Bf, keys in [("by_cell", T, R, KEY), ("summary", TS, RS, SK)]:
        nrow_diff = 0
        rowmask = np.zeros(len(A), bool)
        for c in A.columns:
            if c in keys:
                continue
            a, b = A[c], Bf[c]
            if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b) and a.dtype != bool:
                neq = ~((a == b) | (a.isna() & b.isna()))
                mx = float((a[neq] - b[neq]).abs().max()) if neq.any() else 0.0
            else:
                neq = a.astype(object).where(a.notna(), "").astype(str) != b.astype(object).where(b.notna(), "").astype(str)
                mx = float("nan")
            rowmask |= neq.values
            if neq.any():
                colrows.append(dict(file=name, column=c, n_rows_differ=int(neq.sum()), max_abs_diff=mx))
                for i in np.where(neq.values)[0]:
                    flips.append(dict(file=name, set=A.loc[i, "set"], comparison=A.loc[i, "comparison"],
                                      cell_or_subset=A.loc[i, keys[2]], column=c, tracked=a[i], regen=b[i],
                                      is_flag=bool(c.startswith(("equiv_", "set_equiv_")))))
        nrow_diff = int(rowmask.sum())
        log.append(f"{name}: rows that differ between T and R: {nrow_diff} of {len(A)}; "
                   f"by set: {A.loc[rowmask, 'set'].value_counts().to_dict()}")
    F = pd.DataFrame(flips, columns=["file", "set", "comparison", "cell_or_subset", "column", "tracked", "regen",
                                     "is_flag"])
    F.to_csv(OUT / "flips.csv", index=False)
    pd.DataFrame(colrows, columns=["file", "column", "n_rows_differ", "max_abs_diff"]).to_csv(
        OUT / "flip_columns.csv", index=False, float_format="%.6g")
    log.append(f"flag flips (equiv_* or set_equiv_* columns): {int(F.is_flag.sum())}; "
               f"by file and column: {F[F.is_flag].groupby(['file', 'column']).size().to_dict()}")

    # ---------------- per-seed contrasts and exact t TOST at four margins
    D = contrasts(load_run())
    keys = list(map(tuple, T[KEY].astype(str).values))
    assert set(keys) == set(D.keys()) and len(keys) == len(D), "rebuilt contrasts do not match the stored cells"
    C = T[["set", "comparison", "family", "cell", "subsets", "metric", "n_seeds", "n_train", "n_test"]].copy()
    C["mean_diff"] = [D[k].mean() for k in keys]
    C["sd"] = [D[k].std(ddof=1) for k in keys]
    assert (C.n_seeds.values == np.array([len(D[k]) for k in keys])).all()
    for dl in MARGINS:
        C[f"p_tost_t_{dl}"] = [tost_t(D[k].values, dl) for k in keys]
    # self-check against the stored values (6 significant digits) in T and R
    for dl in PRE:
        mine = C[f"p_tost_t_{dl}"].map(sig6).values
        for nm, X in [("T", T), ("R", R)]:
            st = X[f"p_tost_t_{dl}"].values
            bad = ~np.isclose(mine, st, rtol=2e-6, atol=1e-300)
            log.append(f"self-check p_tost_t_{dl} vs {nm}: {int(bad.sum())} mismatches of {len(st)}"
                       + (f", largest relative difference {np.nanmax(np.abs(mine[bad] - st[bad]) / np.maximum(np.abs(st[bad]), 1e-300)):.3g}" if bad.any() else ""))
    for dl in MARGINS:
        C[f"p_holm_{dl}"] = np.nan
        for _, ix in C.groupby(["set", "comparison", "family"]).groups.items():
            C.loc[ix, f"p_holm_{dl}"] = holm(C.loc[ix, f"p_tost_t_{dl}"].values)
        C[f"equiv_holm_{dl}"] = C[f"p_holm_{dl}"] < ALPHA
    for dl in PRE:
        for nm, X in [("T", T), ("R", R)]:
            bad = C[f"equiv_holm_{dl}"].values != as_bool(X[f"equiv_holm_{dl}"]).values
            log.append(f"self-check equiv_holm_{dl} vs {nm}: {int(bad.sum())} mismatches of {len(C)}")
    # interval criterion per file set, 0.05 from the stored bounds
    for dl in MARGINS:
        for nm, X in [("tracked", T), ("regen", R)]:
            if dl in PRE:
                C[f"equiv_ci_{nm}_{dl}"] = as_bool(X[f"equiv_ci_{dl}"]).values
            else:
                C[f"equiv_ci_{nm}_{dl}"] = ((X.ci90_lo > -dl) & (X.ci90_hi < dl)).values
        C[f"equiv_ci_cons_{dl}"] = C[f"equiv_ci_tracked_{dl}"] & C[f"equiv_ci_regen_{dl}"]
        C[f"ci_flag_differs_{dl}"] = C[f"equiv_ci_tracked_{dl}"] != C[f"equiv_ci_regen_{dl}"]
        # Holm flags come from the per-seed contrasts and are identical for both file sets (see self-check)
        C[f"equiv_holm_cons_{dl}"] = C[f"equiv_holm_{dl}"]
        if dl in PRE:
            C[f"equiv_holm_cons_{dl}"] &= as_bool(T[f"equiv_holm_{dl}"]).values & as_bool(R[f"equiv_holm_{dl}"]).values
    C.to_csv(OUT / "equivalence_by_cell_x4.csv", index=False, float_format="%.6g")

    # ---------------- set level
    C["_subs"] = C.subsets.str.split(";")
    C["_k"] = keys
    ex = C.explode("_subs")
    srows = []
    tsi = TS.set_index(SK); rsi = RS.set_index(SK)
    for (sname, lab, sub), g in ex.groupby(["set", "comparison", "_subs"], sort=True):
        mats = [D[k] for k in g["_k"]]
        seeds = sorted(set.intersection(*[set(s.index) for s in mats]))
        ds = np.vstack([s.loc[seeds].values for s in mats]).mean(0)      # one value per seed
        t = tsi.loc[(sname, lab, sub)]; r_ = rsi.loc[(sname, lab, sub)]
        assert int(t.n_cells) == len(g) and int(t.n_seeds) == len(seeds)
        row = dict(set=sname, comparison=lab, subset=sub, n_cells=len(g), n_seeds=len(seeds),
                   metric=g.metric.iloc[0], mean_diff=float(ds.mean()), sd_seed=float(ds.std(ddof=1)),
                   ci90_lo_tracked=t.ci90_lo, ci90_hi_tracked=t.ci90_hi, bound_tracked=t.bound,
                   ci90_lo_regen=r_.ci90_lo, ci90_hi_regen=r_.ci90_hi, bound_regen=r_.bound)
        for dl in MARGINS:
            row[f"n_ci_tracked_{dl}"] = int(g[f"equiv_ci_tracked_{dl}"].sum())
            row[f"n_ci_regen_{dl}"] = int(g[f"equiv_ci_regen_{dl}"].sum())
            row[f"n_ci_cons_{dl}"] = int(g[f"equiv_ci_cons_{dl}"].sum())
            row[f"n_holm_cons_{dl}"] = int(g[f"equiv_holm_cons_{dl}"].sum())
            for nm, x in [("tracked", t), ("regen", r_)]:
                row[f"set_equiv_{nm}_{dl}"] = bool(x.ci90_lo > -dl and x.ci90_hi < dl)
                if dl in PRE:
                    assert row[f"set_equiv_{nm}_{dl}"] == (str(x[f"set_equiv_{dl}"]).strip().lower() == "true"), \
                        (sname, lab, sub, dl, nm)
            row[f"set_equiv_cons_{dl}"] = row[f"set_equiv_tracked_{dl}"] and row[f"set_equiv_regen_{dl}"]
            row[f"p_set_tost_{dl}"] = tost_t(ds, dl)
        srows.append(row)
    S = pd.DataFrame(srows)
    S.to_csv(OUT / "equivalence_summary_x4.csv", index=False, float_format="%.6g")

    # ---------------- the 11 paper rows, Holm across rows, rule 4
    prow = []
    for label, st, comp, sub in PAPER:
        r = S[(S.set == st) & (S.comparison == comp) & (S.subset == sub)]
        assert len(r) == 1, (st, comp, sub)
        d = r.iloc[0].to_dict(); d["label"] = label
        prow.append(d)
    P = pd.DataFrame(prow)
    for dl in MARGINS:
        P[f"p_set_holm_{dl}"] = holm(P[f"p_set_tost_{dl}"].values)
        P[f"tie_rule4_{dl}"] = P[f"set_equiv_cons_{dl}"] & (P[f"p_set_holm_{dl}"] < ALPHA)
    P = P[["label"] + [c for c in P.columns if c != "label"]]
    P.to_csv(OUT / "paper_rows_x4.csv", index=False, float_format="%.6g")

    # ---------------- overall counts by set (comparisons pooled: descriptive only)
    tot = []
    for sname, g in C.groupby("set", sort=False):
        r = dict(set=sname, n_cell_rows=len(g))
        for dl in MARGINS:
            r[f"ci_tracked_{dl}"] = int(g[f"equiv_ci_tracked_{dl}"].sum())
            r[f"ci_regen_{dl}"] = int(g[f"equiv_ci_regen_{dl}"].sum())
            r[f"ci_cons_{dl}"] = int(g[f"equiv_ci_cons_{dl}"].sum())
            r[f"holm_cons_{dl}"] = int(g[f"equiv_holm_cons_{dl}"].sum())
            r[f"ci_flag_differs_{dl}"] = int(g[f"ci_flag_differs_{dl}"].sum())
        tot.append(r)
    TOT = pd.DataFrame(tot)
    TOT.to_csv(OUT / "counts_by_set_x4.csv", index=False)

    # ---------------- markdown
    L = ["# X4 summary (generated by x4_extend.py; rules in X4_RUNBOOK.md)", "",
         "T = tracked files (system Python 3.6.8). R = regen_py311 (pinned environment). The 0.05 margin is post hoc.",
         "", "## Paper table rows", "",
         "| row | cells | mean diff | 90% interval T | 90% interval R | bound T / R | interval tie at 0.01/0.02/0.03/0.05 (both file sets) | seed-clustered TOST p, Holm over 11 rows, same margins | tie by rule 4, same margins | cells equivalent, Holm: 0.01/0.02/0.03/0.05 | cells equivalent, interval, conservative |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    yn = lambda b: "yes" if b else "no"
    for _, r in P.iterrows():
        L.append(f"| {r['label']} | {r['n_cells']} | {r['mean_diff']:+.4f} | [{r['ci90_lo_tracked']:+.4f}, {r['ci90_hi_tracked']:+.4f}] | "
                 f"[{r['ci90_lo_regen']:+.4f}, {r['ci90_hi_regen']:+.4f}] | {r['bound_tracked']:.4f} / {r['bound_regen']:.4f} | "
                 + "/".join(yn(r[f"set_equiv_cons_{d}"]) for d in MARGINS) + " | "
                 + "/".join(f"{r[f'p_set_holm_{d}']:.3g}" for d in MARGINS) + " | "
                 + "/".join(yn(r[f"tie_rule4_{d}"]) for d in MARGINS) + " | "
                 + "/".join(str(r[f"n_holm_cons_{d}"]) for d in MARGINS) + " | "
                 + "/".join(str(r[f"n_ci_cons_{d}"]) for d in MARGINS) + " |")
    L += ["", "## Counts of cell rows by set (all comparisons of the set together, descriptive)", "",
          "| set | cell rows | interval T: 0.01/0.02/0.03/0.05 | interval R | interval, conservative | Holm TOST | interval flags that differ T vs R |",
          "|---|---|---|---|---|---|---|"]
    for _, r in TOT.iterrows():
        f = lambda k: "/".join(str(r[f"{k}_{d}"]) for d in MARGINS)
        L.append(f"| {r['set']} | {r['n_cell_rows']} | {f('ci_tracked')} | {f('ci_regen')} | {f('ci_cons')} | {f('holm_cons')} | {f('ci_flag_differs')} |")
    L += ["", "## Regeneration differences and self-checks", ""] + ["* " + x for x in log] + [""]
    (OUT / "summary_x4.md").write_text("\n".join(L))
    (OUT / "selfcheck.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    print("paper rows:", len(P), "summary rows:", len(S), "cell rows:", len(C))


if __name__ == "__main__":
    main()
