#!/usr/bin/env python
"""X8 aggregation: applies the fixed decision rules of RUNBOOK_X8.md to whatever finished draws exist.
Reads per-draw aggregates and per-row predictions from PRIV (cluster only); writes aggregate CSVs and summary.md here.
Nothing per-row is written or printed.

  python x8_aggregate.py [--jobs 8]
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import x8_run as R

B_F1, B_AUC, LEVEL = 2000, 1000, (5, 95)
EQ_MARGIN, ALPHA, NEED = 0.03, 0.05, 6
MIN_SUBSET_ROWS, MIN_SUBSET_POS = 500, 100
REF = os.path.join(R.REPO, "results", "2026-11_rerun_v2", "comparison.csv")
REF_ENC = {"rad-dino": "rad-dino", "medsiglip": "medsiglip-v2"}
CONTRASTS = [("A", "qsvm_unbal", "svm_linear_unbal", "primary"), ("B", "qsvm_bal", "svm_rbf_bal", "primary"),
             ("B_linear", "qsvm_bal", "svm_linear_bal", "descriptive"), ("unbal_rbf", "qsvm_unbal", "svm_rbf_unbal", "descriptive"),
             ("unbal_vs_bal_linear", "qsvm_unbal", "svm_linear_bal", "descriptive")]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def f1_reps(y, Pa, Pb, mode, seed, B=B_F1):
    """Bootstrap replicates of mean over draws of F1(a) - F1(b).  mode: 'rows' (test patients resampled), 'draws' (training draws resampled),
    'two' (both, the two-level interval).  One test row is one patient in this pool, so resampling rows is the patient-level bootstrap."""
    rs = np.random.RandomState(seed); D, n = Pa.shape
    Pa = Pa.astype(np.float64); Pb = Pb.astype(np.float64); yf = y.astype(np.float64); reps = np.empty(B)
    for i in range(B):
        w = np.bincount(rs.randint(0, n, n), minlength=n).astype(np.float64) if mode in ("rows", "two") else np.ones(n)
        dd = rs.randint(0, D, D) if mode in ("draws", "two") else np.arange(D)
        wy = w * yf; pos = wy.sum()
        fa = 2 * (Pa @ wy) / np.maximum(Pa @ w + pos, 1e-12); fb = 2 * (Pb @ wy) / np.maximum(Pb @ w + pos, 1e-12)
        reps[i] = (fa - fb)[dd].mean()
    return reps


def f1_rows(y, P):
    yf = y.astype(np.float64); P = P.astype(np.float64)
    return 2 * (P @ yf) / np.maximum(P.sum(1) + yf.sum(), 1e-12)


def auc_fast(y, s):
    from scipy.stats import rankdata
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc_two_level(y, Sa, Sb, seed, B=B_AUC):
    rs = np.random.RandomState(seed); D, n = Sa.shape; reps = np.empty(B)
    pt = float(np.mean([auc_fast(y, Sa[j]) - auc_fast(y, Sb[j]) for j in range(D)]))
    for i in range(B):
        ix = rs.randint(0, n, n); dd = rs.randint(0, D, D); yy = y[ix]
        if yy.sum() in (0, n):
            reps[i] = np.nan; continue
        reps[i] = np.mean([auc_fast(yy, Sa[j][ix]) - auc_fast(yy, Sb[j][ix]) for j in dd])
    return pt, float(np.nanpercentile(reps, 5)), float(np.nanpercentile(reps, 95))


def cell(prep, enc, q, subsets, y):
    """All statistics of one (preprocessing, encoder, q) cell, for every test subset."""
    draws = [d for d in range(R.N_DRAWS) if os.path.exists(f"{R.PRIV}/scores/{R.tid(enc, q, prep, d)}.npz")]
    if not draws:
        return [], []
    Z = [np.load(f"{R.PRIV}/scores/{R.tid(enc, q, prep, d)}.npz") for d in draws]
    P = np.stack([z["pred"] for z in Z]); S = np.stack([z["dec"] for z in Z]).astype(np.float64)     # (draws, models, rows)
    mi = {m: i for i, m in enumerate(R.MODELS)}
    means, comps = [], []
    for sname, mask in subsets.items():
        ys = y[mask]
        for m in R.MODELS:
            f = f1_rows(ys, P[:, mi[m]][:, mask]); pp = P[:, mi[m]][:, mask].sum(1)
            means.append(dict(prep=prep, encoder=enc, q=q, subset=sname, n_rows=int(mask.sum()), n_pos=int(ys.sum()), classifier=m, n_draws=len(draws),
                              f1_mean=float(f.mean()), f1_sd=float(f.std(ddof=1)) if len(f) > 1 else np.nan, collapse_frac=float(((pp == 0) | (f == 0)).mean()),
                              auc_mean=float(np.mean([auc_fast(ys, S[j, mi[m]][mask]) for j in range(len(draws))]))))
        for ci, (cname, a, b, role) in enumerate(CONTRASTS):
            Pa, Pb = P[:, mi[a]][:, mask], P[:, mi[b]][:, mask]
            dv = f1_rows(ys, Pa) - f1_rows(ys, Pb); pt = float(dv.mean())
            rr, rd, r2 = f1_reps(ys, Pa, Pb, "rows", 0), f1_reps(ys, Pa, Pb, "draws", 1), f1_reps(ys, Pa, Pb, "two", 2)
            p2 = min(1.0, 2 * min((np.sum(r2 <= 0) + 1) / (len(r2) + 1), (np.sum(r2 >= 0) + 1) / (len(r2) + 1)))
            rec = dict(prep=prep, encoder=enc, q=q, subset=sname, n_rows=int(mask.sum()), contrast=cname, role=role, model_a=a, model_b=b, n_draws=len(draws),
                       f1_a=float(f1_rows(ys, Pa).mean()), f1_b=float(f1_rows(ys, Pb).mean()), delta_f1=pt, delta_sd_over_draws=float(dv.std(ddof=1)) if len(dv) > 1 else np.nan,
                       draws_positive=int((dv > 0).sum()), draws_negative=int((dv < 0).sum()),
                       lo90_testrows=float(np.percentile(rr, 5)), hi90_testrows=float(np.percentile(rr, 95)),
                       lo90_draws=float(np.percentile(rd, 5)), hi90_draws=float(np.percentile(rd, 95)),
                       lo90_two_level=float(np.percentile(r2, 5)), hi90_two_level=float(np.percentile(r2, 95)), p_two_level=float(p2))
            if role == "primary":
                apt, alo, ahi = auc_two_level(ys, S[:, mi[a]][:, mask], S[:, mi[b]][:, mask], 3)
                rec.update(delta_auc=apt, auc_lo90_two_level=alo, auc_hi90_two_level=ahi)
            comps.append(rec)
    return means, comps


def reference():
    """Band A verdict of the 2,370-row result (rerun_v2, seeds 0 to 9): sign of the mean F1 difference and Holm over these 8 cells of the two-sided sign-flip p."""
    c = pd.read_csv(REF)
    c = c[(c.qsvm == "qsvm_unbal") & (c.baseline == "svm_linear_unbal") & c.model.isin(REF_ENC.values()) & c.q.isin(R.QS)].copy()
    assert len(c) == 8
    c["ref_holm_p"] = holm(c.p_signflip_two_sided.values); c["ref_sig"] = c.ref_holm_p < ALPHA; c["ref_sign"] = np.sign(c.delta_mean).astype(int)
    inv = {v: k for k, v in REF_ENC.items()}; c["encoder"] = c.model.map(inv)
    return c[["encoder", "q", "delta_mean", "p_signflip_two_sided", "ref_holm_p", "ref_sig", "ref_sign"]].rename(columns={"delta_mean": "ref_delta_f1", "p_signflip_two_sided": "ref_p_signflip"})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=8); a = ap.parse_args()
    from joblib import Parallel, delayed
    sub = np.load(f"{R.PRIV}/test_subsets.npz"); y = sub["y_test"].astype(int)
    subsets = {"all_6000": np.ones(len(y), bool), "absent_from_seed_files": sub["absent_type9"].astype(bool)}
    step0 = json.load(open(os.path.join(HERE, "step0_patient_overlap.json")))
    # per-draw aggregates
    rows = []
    for enc, q, prep, b in R.tasks():
        for d in range(b * R.BLOCK, (b + 1) * R.BLOCK):
            f = f"{R.PRIV}/parts/{R.tid(enc, q, prep, d)}.json"
            if os.path.exists(f):
                rows += json.load(open(f))
    allr = pd.DataFrame(rows); allr.to_csv(os.path.join(HERE, "all_results.csv"), index=False)
    n_done, n_tot = allr.groupby(["encoder", "q", "prep", "draw"]).ngroups if len(allr) else 0, len(R.ENCS) * len(R.QS) * len(R.PREPS) * R.N_DRAWS
    status = "complete" if n_done == n_tot else f"incomplete: {n_done} of {n_tot} draws"
    res = Parallel(n_jobs=a.jobs)(delayed(cell)(p, e, q, subsets, y) for p in R.PREPS for e in R.ENCS for q in R.QS)
    means = pd.DataFrame([r for m, _ in res for r in m]); comp = pd.DataFrame([r for _, c in res for r in c])
    means.to_csv(os.path.join(HERE, "cell_means.csv"), index=False)
    ref = reference(); ref.to_csv(os.path.join(HERE, "reference_band_a_2370.csv"), index=False)
    # Holm within (prep, subset, contrast) over the 8 encoder x q cells, on the two-level bootstrap p
    comp["holm_p_two_level"] = np.nan
    for _, g in comp.groupby(["prep", "subset", "contrast"]):
        comp.loc[g.index, "holm_p_two_level"] = holm(g.p_two_level.values)
    comp["sig_holm"] = comp.holm_p_two_level < ALPHA
    comp["sign"] = np.sign(comp.delta_f1).astype(int)
    comp = comp.merge(ref, on=["encoder", "q"], how="left")
    comp["ref_sig"] = comp.ref_sig.astype(float); comp["ref_sign"] = comp.ref_sign.astype(float)      # float so that non-A rows can hold NaN
    isA, isB = comp.contrast == "A", comp.contrast == "B"
    comp["band_a_match"] = np.where(isA, (comp.sig_holm == (comp.ref_sig == 1)) & (comp.sign == comp.ref_sign), np.nan)
    comp["band_b_inside"] = np.where(isB, (comp.lo90_two_level > -EQ_MARGIN) & (comp.hi90_two_level < EQ_MARGIN), np.nan)
    comp.loc[~isA, ["ref_delta_f1", "ref_p_signflip", "ref_holm_p", "ref_sig", "ref_sign"]] = np.nan
    comp.to_csv(os.path.join(HERE, "comparison.csv"), index=False)
    # readings
    rd = []
    for (prep, sname), g in comp.groupby(["prep", "subset"], sort=False):
        ga, gb = g[g.contrast == "A"], g[g.contrast == "B"]
        full = bool(len(ga) == 8 and (ga.n_draws == R.N_DRAWS).all())
        nrows = int(g.n_rows.iloc[0]); npos = int(y[subsets[sname]].sum())
        applies = full and nrows >= MIN_SUBSET_ROWS and npos >= MIN_SUBSET_POS
        na, nb = int(ga.band_a_match.sum()), int(gb.band_b_inside.sum())
        rd.append(dict(prep=prep, role="primary" if prep == "trainfit" else "sensitivity", subset=sname, n_rows=nrows, n_pos=npos, cells=len(ga), all_draws_present=full, rule_applies=applies,
                       band_a_cells_matching=na, band_a_reproduces=(na >= NEED) if applies else None,
                       band_a_sig_positive_cells=int((ga.sig_holm & (ga.sign > 0)).sum()),
                       band_b_cells_inside=nb, band_b_reproduces=(nb >= NEED) if applies else None,
                       band_b_max_abs_delta=float(gb.delta_f1.abs().max()), band_b_widest_bound=float(np.maximum(gb.lo90_two_level.abs(), gb.hi90_two_level.abs()).max())))
    rd = pd.DataFrame(rd); rd.to_csv(os.path.join(HERE, "reading.csv"), index=False)
    # summary.md (mechanical)
    f = lambda x: f"{x:+.4f}"
    md = [f"# X8 summary (mechanical, written by x8_aggregate.py). Status: {status}", "",
          f"Test set 6,000 rows (one row per patient). Step 0: {step0['type9_seeds0to19_three_band_encoders']['test_patients_also_in_seed_files']} test patients also appear in the type-9 seed files 0 to 19; "
          f"{step0['type9_seeds0to19_three_band_encoders']['test_patients_absent']} are absent (subset absent_from_seed_files).", "",
          "## Reading against RUNBOOK_X8.md", "",
          "| preprocessing | role | test rows | n | Band A cells matching the 2,370-row verdict (need 6 of 8) | Band A reproduces | Band B cells with two-level 90% interval inside +-0.03 (need 6 of 8) | Band B reproduces |", "|---|---|---|---|---|---|---|---|"]
    for r in rd.itertuples():
        md.append(f"| {r.prep} | {r.role} | {r.subset} | {r.n_rows} | {r.band_a_cells_matching} of {r.cells} | {r.band_a_reproduces if r.rule_applies else 'rule not applied'} | {r.band_b_cells_inside} of {r.cells} | {r.band_b_reproduces if r.rule_applies else 'rule not applied'} |")
    for cname, title in (("A", "Band A: quantum SVM unweighted minus linear SVM unweighted (test F1)"), ("B", "Band B: quantum SVM class-weighted minus RBF SVM class-weighted (test F1)")):
        for (prep, sname), g in comp[comp.contrast == cname].groupby(["prep", "subset"], sort=False):
            md += ["", f"## {title}; preprocessing {prep}; test rows {sname}", ""]
            if cname == "A":
                md += ["| encoder | q | draws | F1 quantum | F1 linear | delta | two-level 90% | Holm p | 2,370-row delta | 2,370-row Holm p | match |", "|---|---|---|---|---|---|---|---|---|---|---|"]
                for r in g.itertuples():
                    md.append(f"| {r.encoder} | {r.q} | {r.n_draws} | {r.f1_a:.3f} | {r.f1_b:.3f} | {f(r.delta_f1)} | [{f(r.lo90_two_level)}, {f(r.hi90_two_level)}] | {r.holm_p_two_level:.4f} | {f(r.ref_delta_f1)} | {r.ref_holm_p:.4f} | {'yes' if r.band_a_match else 'no'} |")
            else:
                md += ["| encoder | q | draws | F1 quantum | F1 RBF | delta | test-row 90% | draws 90% | two-level 90% | inside +-0.03 | delta AUC | AUC two-level 90% |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
                for r in g.itertuples():
                    md.append(f"| {r.encoder} | {r.q} | {r.n_draws} | {r.f1_a:.3f} | {r.f1_b:.3f} | {f(r.delta_f1)} | [{f(r.lo90_testrows)}, {f(r.hi90_testrows)}] | [{f(r.lo90_draws)}, {f(r.hi90_draws)}] | [{f(r.lo90_two_level)}, {f(r.hi90_two_level)}] | {'yes' if r.band_b_inside else 'no'} | {f(r.delta_auc)} | [{f(r.auc_lo90_two_level)}, {f(r.auc_hi90_two_level)}] |")
    open(os.path.join(HERE, "summary.md"), "w").write("\n".join(md) + "\n")
    print(status); print(rd.to_string(index=False))


if __name__ == "__main__":
    main()
