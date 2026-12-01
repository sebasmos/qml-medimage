#!/usr/bin/env python
"""
b01_aggregate.py -- results/2026-11_public_b01_train_only: aggregate all 1,200 B01 + 200 B01b
parts into b01_cells.csv, b01_summary.md, b01b_cells.csv, b01b_summary.md, variant_comparison.csv,
and decision.json, matching aggregate_b01.py and aggregate_b01b.py identically and comparing TO
against stored T (results/2026-11_method_hybrid_kernels_pqk/).
"""
import argparse
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
STORED = os.path.join(REPO, "results", "2026-11_method_hybrid_kernels_pqk")

AHEAD_MARGIN, TIE_BOUND = 0.002, 0.01
B01B_TOL = 1e-6
CONTRASTS = [
    ("fid_cv", "rbf_cv"), ("pqk_cv", "rbf_cv"), ("fid_rule", "rbf_cv"), ("pqk_rule", "rbf_cv"),
    ("fid_cv", "bar_cvsel"), ("pqk_cv", "bar_cvsel"),
    ("HB_avg", "C7t_avg"), ("HB_alignf", "C7t_alignf"), ("HB_cka_select", "C7t_cka_select"), ("HB_cv_select", "C7t_cv_select"),
]
EXTRA = [
    ("HB_avg", "rbf_cv"), ("HB_cka_select", "rbf_cv"), ("HB_alignf", "rbf_cv"), ("HB_cv_select", "rbf_cv"),
    ("C7t_avg", "rbf_cv"), ("C7t_cka_select", "rbf_cv"),
]
QQ = [("pqk_cv", "fid_cv"), ("pqk_rule", "fid_rule")]
HEAD = [("fid_cv", "rbf_cv"), ("pqk_cv", "rbf_cv"), ("HB_alignf", "C7t_alignf")]
RULES = ["avg", "cka_select", "cv_select", "alignf"]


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


def load_res_geo(parts_dir):
    res = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(parts_dir, "res_*.csv")))], ignore_index=True)
    geo = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(parts_dir, "geo_*.csv")))], ignore_index=True)
    res["planted"] = res["planted"].astype(str)
    geo["planted"] = geo["planted"].astype(str)
    return res, geo


def load_b01b_parts(parts_dir):
    fs = sorted(glob.glob(os.path.join(parts_dir, "res_*.csv")))
    if not fs:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def compute_b01_cells(res, geo):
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
            rows.append(dict(
                model=model, q=int(q), planted=planted,
                family="quantum_vs_quantum" if (ca, cb) in QQ else ("added_after_review" if (ca, cb) in EXTRA else "classical"),
                a=ca, b=cb, n_seeds=len(d), mean=float(d.mean()), lo90=lo, hi90=hi,
                wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
                p_better=pb, p_worse=pw, bound=float(max(abs(lo), abs(hi))),
                seed_min=float(d.min()), seed_max=float(d.max()),
                **nb(d, g),
            ))
    C = pd.DataFrame(rows)
    fam = (C["planted"] == "none") & (C["family"] == "classical")
    famq = (C["planted"] == "none") & (C["family"] == "quantum_vs_quantum")
    C["holm_better"] = np.nan
    C["holm_worse"] = np.nan
    C.loc[fam, "holm_better"] = holm(C.loc[fam, "p_better"].values)
    C.loc[fam, "holm_worse"] = holm(C.loc[fam, "p_worse"].values)
    C.loc[famq, "holm_better"] = holm(C.loc[famq, "p_better"].values)
    C.loc[famq, "holm_worse"] = holm(C.loc[famq, "p_worse"].values)

    # Reading 4 concentration at q=64
    r4 = {}
    for (m, q), g in geo[geo["planted"] == "none"].groupby(["model", "q"]):
        if int(q) >= 64:
            fb = float(g[g["kernel"] == "fid_b1"]["frac_below_1e-3"].mean())
            fr = float(g[g["kernel"] == "fid_rule"]["frac_below_1e-3"].mean())
            r4[m] = dict(frac_b1=fb, frac_rule=fr, verdict="concentration is a bandwidth property" if (fb > 0.5 and fr < 0.5) else "not as stated")
    return C, r4


def compute_b01b_cells(res_b01, res_c12, res_c7m):
    st = res_b01[(res_b01["model"] == "fmnist_coat_pullover") & (res_b01["q"] == 64) & (res_b01["planted"] == "none")]
    PS = st.pivot_table(index="seed", columns="method", values="auc")
    P = {
        "C12": res_c12.pivot_table(index="seed", columns="method", values="auc"),
        "C7m": res_c7m.pivot_table(index="seed", columns="method", values="auc"),
    }
    chk = []
    for nm in ("C12", "C7m"):
        for m in ["rbf_cv"] + [f"C7t_{r}" for r in RULES]:
            s = P[nm].index.intersection(PS.index)
            chk.append(dict(control=nm, method=m, seeds=len(s), max_abs_diff=float((P[nm].loc[s, m] - PS.loc[s, m]).abs().max())))
    chk_df = pd.DataFrame(chk)
    max_r0 = float(chk_df["max_abs_diff"].max())
    valid = bool(max_r0 <= B01B_TOL)

    rows = []
    for nm in ("C12", "C7m"):
        for rule in RULES:
            s = P[nm].index.intersection(PS.index)
            d = (PS.loc[s, f"HB_{rule}"] - P[nm].loc[s, f"{nm}_{rule}"]).values
            lo, hi = boot(d)
            pb, _ = signflip(d)
            rows.append(dict(a=f"HB_{rule}", b=f"{nm}_{rule}", family="registered" if rule in ("avg", "cka_select") else "beside",
                             n_seeds=len(d), mean=float(d.mean()), lo90=lo, hi90=hi, wins=int((d > 0).sum()), p_better=pb,
                             seed_min=float(d.min()), seed_max=float(d.max())))
        for rule in RULES:
            s = P[nm].index.intersection(PS.index)
            d = (P[nm].loc[s, f"{nm}_{rule}"] - P[nm].loc[s, "rbf_cv"]).values
            lo, hi = boot(d)
            pb, _ = signflip(d)
            rows.append(dict(a=f"{nm}_{rule}", b="rbf_cv", family="beside",
                             n_seeds=len(d), mean=float(d.mean()), lo90=lo, hi90=hi, wins=int((d > 0).sum()), p_better=pb,
                             seed_min=float(d.min()), seed_max=float(d.max())))
    Cb = pd.DataFrame(rows)
    Cb["holm_better"] = np.nan
    reg = Cb["family"] == "registered"
    Cb.loc[reg, "holm_better"] = holm(Cb.loc[reg, "p_better"].values)
    return Cb, valid, max_r0


def r1_verdict(mean, hb, hw):
    if mean > AHEAD_MARGIN and hb < 0.05:
        return "ahead"
    if mean < -AHEAD_MARGIN and hw < 0.05:
        return "behind"
    return "no difference"


def evaluate(res_b01, geo_b01, res_c12, res_c7m, out_dir=None):
    C, r4 = compute_b01_cells(res_b01, geo_b01)
    Cb, b01b_valid, b01b_max_r0 = compute_b01b_cells(res_b01, res_c12, res_c7m)

    C_t = pd.read_csv(os.path.join(STORED, "b01_cells.csv"))
    C_t["planted"] = C_t["planted"].astype(str)
    Cb_t = pd.read_csv(os.path.join(STORED, "b01b_cells.csv"))
    geo_t = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(STORED, "parts_b01", "geo_*.csv")))], ignore_index=True)
    geo_t["planted"] = geo_t["planted"].astype(str)
    r4_t = {}
    for (m, q), g in geo_t[geo_t["planted"] == "none"].groupby(["model", "q"]):
        if int(q) >= 64:
            fb = float(g[g["kernel"] == "fid_b1"]["frac_below_1e-3"].mean())
            fr = float(g[g["kernel"] == "fid_rule"]["frac_below_1e-3"].mean())
            r4_t[m] = dict(frac_b1=fb, frac_rule=fr, verdict="concentration is a bandwidth property" if (fb > 0.5 and fr < 0.5) else "not as stated")

    vrows = []
    # Reading 1: all 80 unplanted classical-counterpart cells
    U_to = C[(C["planted"] == "none") & (C["family"] == "classical")]
    U_t = C_t[(C_t["planted"] == "none") & (C_t["family"] == "classical")]
    m1 = U_to.merge(U_t, on=["model", "q", "a", "b"], suffixes=("_to", "_t"))
    for _, r in m1.iterrows():
        vt_to = r1_verdict(r["mean_to"], r["holm_better_to"], r["holm_worse_to"])
        vt_t = r1_verdict(r["mean_t"], r["holm_better_t"], r["holm_worse_t"])
        vrows.append(dict(
            group="B01_Reading1_80cells", item=f"{r['model']}:q{int(r['q'])}:{r['a']}_minus_{r['b']}",
            value_to=float(r["mean_to"]), value_t=float(r["mean_t"]),
            diff_to_minus_t=float(r["mean_to"] - r["mean_t"]),
            seed_min_to=float(r["seed_min"]), seed_max_to=float(r["seed_max"]),
            verdict_to=vt_to, verdict_t=vt_t,
            same_or_changed="SAME" if vt_to == vt_t else "CHANGED",
        ))

    # Reading 2: 24 headline contrasts (naive tie at 0.01) + 8 DYRK1A Nadeau-Bengio corrected
    for (ca, cb) in HEAD:
        for _, r in m1[(m1["a"] == ca) & (m1["b"] == cb)].iterrows():
            t_to = "tie at 0.01" if r["bound_to"] <= TIE_BOUND else "not tied"
            t_t = "tie at 0.01" if r["bound_t"] <= TIE_BOUND else "not tied"
            vrows.append(dict(
                group="B01_Reading2_headline_tie001", item=f"{r['model']}:q{int(r['q'])}:{ca}_minus_{cb}",
                value_to=float(r["bound_to"]), value_t=float(r["bound_t"]),
                diff_to_minus_t=float(r["bound_to"] - r["bound_t"]),
                seed_min_to=float(r["lo90_to"]), seed_max_to=float(r["hi90_to"]),
                verdict_to=t_to, verdict_t=t_t,
                same_or_changed="SAME" if t_to == t_t else "CHANGED",
            ))
            if r["model"] == "dyrk1a" and (ca, cb) in HEAD[:2]:
                nb_b_to = max(abs(r["lo90_nb_to"]), abs(r["hi90_nb_to"]))
                nb_b_t = max(abs(r["lo90_nb_t"]), abs(r["hi90_nb_t"]))
                nt_to = "tie at 0.01" if nb_b_to <= TIE_BOUND else "not tied"
                nt_t = "tie at 0.01" if nb_b_t <= TIE_BOUND else "not tied"
                vrows.append(dict(
                    group="B01_Reading2_dyrk1a_NB", item=f"dyrk1a:q{int(r['q'])}:{ca}_minus_{cb}",
                    value_to=float(nb_b_to), value_t=float(nb_b_t),
                    diff_to_minus_t=float(nb_b_to - nb_b_t),
                    seed_min_to=float(r["lo90_nb_to"]), seed_max_to=float(r["hi90_nb_to"]),
                    verdict_to=nt_to, verdict_t=nt_t,
                    same_or_changed="SAME" if nt_to == nt_t else "CHANGED",
                ))

    # Reading 3: 4 planted PQK positive controls
    P_to = C[(C["planted"] == "pqk") & (C["a"] == "pqk_cv") & (C["b"] == "rbf_cv")]
    P_t = C_t[(C_t["planted"] == "pqk") & (C_t["a"] == "pqk_cv") & (C_t["b"] == "rbf_cv")]
    m3 = P_to.merge(P_t, on=["model", "q"], suffixes=("_to", "_t"))
    for _, r in m3.iterrows():
        vt_to = "detected" if r["lo90_to"] > 0 else "NOT detected"
        vt_t = "detected" if r["lo90_t"] > 0 else "NOT detected"
        vrows.append(dict(
            group="B01_Reading3_planted", item=f"{r['model']}:q{int(r['q'])}:pqk_cv_minus_rbf_cv",
            value_to=float(r["mean_to"]), value_t=float(r["mean_t"]),
            diff_to_minus_t=float(r["mean_to"] - r["mean_t"]),
            seed_min_to=float(r["seed_min"]), seed_max_to=float(r["seed_max"]),
            verdict_to=vt_to, verdict_t=vt_t,
            same_or_changed="SAME" if vt_to == vt_t else "CHANGED",
        ))

    # Reading 4: concentration at q=64
    for m in sorted(r4):
        vrows.append(dict(
            group="B01_Reading4_conc_q64", item=f"{m}:q64",
            value_to=r4[m]["frac_b1"], value_t=r4_t[m]["frac_b1"],
            diff_to_minus_t=r4[m]["frac_b1"] - r4_t[m]["frac_b1"],
            seed_min_to=r4[m]["frac_rule"], seed_max_to=r4_t[m]["frac_rule"],
            verdict_to=r4[m]["verdict"], verdict_t=r4_t[m]["verdict"],
            same_or_changed="SAME" if r4[m]["verdict"] == r4_t[m]["verdict"] else "CHANGED",
        ))

    # B01b Readings 1 & 2 (4 registered contrasts)
    mb = Cb[Cb["family"] == "registered"].merge(Cb_t[Cb_t["family"] == "registered"], on=["a", "b"], suffixes=("_to", "_t"))
    for _, r in mb.iterrows():
        vt_to = "survives" if (r["mean_to"] > AHEAD_MARGIN and r["holm_better_to"] < 0.05) else "does not survive"
        vt_t = "survives" if (r["mean_t"] > AHEAD_MARGIN and r["holm_better_t"] < 0.05) else "does not survive"
        vrows.append(dict(
            group="B01b_controls", item=f"{r['a']}_minus_{r['b']}",
            value_to=float(r["mean_to"]), value_t=float(r["mean_t"]),
            diff_to_minus_t=float(r["mean_to"] - r["mean_t"]),
            seed_min_to=float(r["seed_min"]), seed_max_to=float(r["seed_max"]),
            verdict_to=vt_to, verdict_t=vt_t,
            same_or_changed="SAME" if vt_to == vt_t else "CHANGED",
        ))

    VC = pd.DataFrame(vrows)
    changed_df = VC[VC["same_or_changed"] == "CHANGED"]

    r1_to = VC[VC["group"] == "B01_Reading1_80cells"]
    n_ahead_to = int((r1_to["verdict_to"] == "ahead").sum())
    n_behind_to = int((r1_to["verdict_to"] == "behind").sum())
    n_ahead_t = int((r1_to["verdict_t"] == "ahead").sum())
    n_behind_t = int((r1_to["verdict_t"] == "behind").sum())

    decision = dict(
        n_b01_units=int(res_b01.groupby(["model", "q", "planted", "seed"]).ngroups),
        n_b01b_c12_seeds=int(res_c12["seed"].nunique()),
        n_b01b_c7m_seeds=int(res_c7m["seed"].nunique()),
        b01b_reading0_valid=b01b_valid,
        b01b_reading0_max_diff=b01b_max_r0,
        r1_n_ahead_to=n_ahead_to,
        r1_n_ahead_t=n_ahead_t,
        r1_ahead_cells_to=r1_to[r1_to["verdict_to"] == "ahead"]["item"].tolist(),
        r1_n_behind_to=n_behind_to,
        r1_n_behind_t=n_behind_t,
        total_test_rows_outside_range=int(res_b01.groupby(["model", "q", "planted", "seed"])["test_rows_outside_range"].first().sum()),
        max_abs_test_angle=float(res_b01["max_abs_test_angle"].max()),
        n_verdicts_checked=int(len(VC)),
        n_changed=int(len(changed_df)),
        overall_status="SAME" if len(changed_df) == 0 else "CHANGED",
        changed_items=changed_df[["group", "item", "verdict_t", "verdict_to", "value_t", "value_to"]].to_dict("records"),
    )

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        C.to_csv(os.path.join(out_dir, "b01_cells.csv"), index=False)
        Cb.to_csv(os.path.join(out_dir, "b01b_cells.csv"), index=False)
        VC.to_csv(os.path.join(out_dir, "variant_comparison.csv"), index=False)
        with open(os.path.join(out_dir, "decision.json"), "w", encoding="utf-8") as fh:
            json.dump(decision, fh, indent=2)

        # Write concise b01_summary.md and b01b_summary.md
        L = [
            "# B01 summary (train-only MinMax, post hoc)",
            "",
            f"Reading 1 (80 unplanted cells): {n_ahead_to} ahead (T: {n_ahead_t}), {n_behind_to} behind (T: {n_behind_t}).",
            "Ahead cells under TO: " + (", ".join(decision["r1_ahead_cells_to"]) if decision["r1_ahead_cells_to"] else "none") + ".",
            "",
            "| dataset | q | contrast | mean | 90% CI | W/T/L | bound | Holm p (better) | Holm p (worse) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for _, r in U_to[U_to["a"].isin(["fid_cv", "pqk_cv", "HB_avg", "HB_alignf", "HB_cka_select"])].sort_values(["model", "q", "a", "b"]).iterrows():
            L.append(f"| {r['model']} | {int(r['q'])} | {r['a']} - {r['b']} | {r['mean']:+.4f} | [{r['lo90']:+.4f}, {r['hi90']:+.4f}] | {int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])} | {r['bound']:.4f} | {r['holm_better']:.4f} | {r['holm_worse']:.4f} |")
        txt = "\n".join(L) + "\n"
        assert "\u2014" not in txt and "\u2013" not in txt
        with open(os.path.join(out_dir, "b01_summary.md"), "w", encoding="utf-8") as fh:
            fh.write(txt)

        Lb = [
            "# B01b summary (train-only MinMax, post hoc)",
            "",
            f"Reading 0 validity: max_abs_diff = {b01b_max_r0:.2e} (valid={b01b_valid}).",
            "",
            "| contrast | mean | 90% CI | wins | p | Holm p | survives |",
            "|---|---|---|---|---|---|---|",
        ]
        for _, r in Cb[Cb["family"] == "registered"].iterrows():
            surv = "yes" if (r["mean"] > AHEAD_MARGIN and r["holm_better"] < 0.05) else "no"
            Lb.append(f"| {r['a']} - {r['b']} | {r['mean']:+.4f} | [{r['lo90']:+.4f}, {r['hi90']:+.4f}] | {int(r['wins'])}/100 | {r['p_better']:.4f} | {r['holm_better']:.4f} | {surv} |")
        txtb = "\n".join(Lb) + "\n"
        assert "\u2014" not in txtb and "\u2013" not in txtb
        with open(os.path.join(out_dir, "b01b_summary.md"), "w", encoding="utf-8") as fh:
            fh.write(txtb)

    return C, Cb, VC, decision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=HERE)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    res_b01, geo_b01 = load_res_geo(os.path.join(a.root, "parts_b01"))
    res_c12 = load_b01b_parts(os.path.join(a.root, "parts_b01b_c12"))
    res_c7m = load_b01b_parts(os.path.join(a.root, "parts_b01b_c7m"))
    n_u = int(res_b01.groupby(["model", "q", "planted", "seed"]).ngroups)
    if n_u != 1200 or res_c12["seed"].nunique() != 100 or res_c7m["seed"].nunique() != 100:
        raise SystemExit(f"Incomplete parts: b01={n_u}/1200 c12={res_c12['seed'].nunique()}/100 c7m={res_c7m['seed'].nunique()}/100")
    _C, _Cb, _VC, dec = evaluate(res_b01, geo_b01, res_c12, res_c7m, a.out)
    print(f"aggregated b01={dec['n_b01_units']} ahead={dec['r1_n_ahead_to']} (T={dec['r1_n_ahead_t']}) n_changed={dec['n_changed']} status={dec['overall_status']}", flush=True)
    if dec["changed_items"]:
        print("CHANGED ITEMS:", json.dumps(dec["changed_items"], indent=2), flush=True)


if __name__ == "__main__":
    main()
