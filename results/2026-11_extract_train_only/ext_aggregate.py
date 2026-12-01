#!/usr/bin/env python
"""
ext_aggregate.py -- results/2026-11_extract_train_only: aggregate all 710 parts/ CSVs into
summary.csv, vit16_cells.csv, vit16_readings.md, screen_tables.md, variant_comparison.csv,
and decision.json, comparing TO against stored T (results/2026-11_extract/).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
STORED = os.path.join(REPO, "results", "2026-11_extract")
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)
from qml_exact import stats as qst  # noqa: E402

ORDER = [
    "medsiglip-v2", "rad-dino", "vit32-timm-cls", "vit32-in21k-cls", "vit32-in21k-mean",
    "dinov2-base-cls", "dinov2-base-mean", "biomedclip", "xraysiglip",
]
VIT_SETS = ["vit32-in21k-cls", "vit32-in21k-mean", "vit16-in21k-cls", "vit16-in21k-mean"]
VIT_QS = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
MARGIN = 0.02
NBOOT = 10000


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


def boot_ci_vit(x, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(NBOOT, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def load_parts(parts_dir):
    fs = sorted(glob.glob(os.path.join(parts_dir, "*.csv")))
    if not fs:
        raise SystemExit(f"No part CSVs in {parts_dir}")
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return df.sort_values(["set", "q", "seed"]).reset_index(drop=True)


def build_summary(D):
    sets = [s for s in ORDER if s in set(D["set"])] + sorted(set(D["set"]) - set(ORDER))
    metric_cols = [
        "g_rbf_to_q", "g_lin_to_q", "g_q_to_rbf", "g_q_to_lin", "s_q", "s_rbf", "s_lin",
        "ratio_rbf", "ratio_lin", "g_rbf_to_q_lam1e-3", "g_lin_to_q_lam1e-3",
        "s_q_lam1e-3", "s_rbf_lam1e-3", "conc_offdiag_mean", "conc_offdiag_sd",
        "conc_offdiag_frac_lt_1e-3", "conc_eff_rank", "conc_rbf_offdiag_mean",
        "f1_qsvm", "f1_lin", "f1_rbf", "acc_qsvm", "acc_lin", "acc_rbf",
        "auc_qsvm", "auc_lin", "auc_rbf",
    ]
    rows = []
    for s in sets:
        for q, g in D[D["set"] == s].groupby("q"):
            g = g.sort_values("seed")
            r = dict(
                set=s, model=g["model"].iloc[0], q=int(q), n_seeds=len(g),
                seeds=",".join(map(str, g["seed"])), dim=int(g["dim"].iloc[0]),
                n_train=int(g["n_train"].iloc[0]), n_test=int(g["n_test"].iloc[0]),
                sqrt_N=float(np.sqrt(g["n_train"].iloc[0])),
            )
            for c in metric_cols:
                r[f"{c}_mean"] = float(g[c].mean())
                r[f"{c}_sd"] = float(g[c].std(ddof=1)) if len(g) > 1 else np.nan
            for comp, bcol in [("qsvm_vs_lin", "f1_lin"), ("qsvm_vs_rbf", "f1_rbf")]:
                ps = qst.paired_summary(g["f1_qsvm"].values, g[bcol].values)
                for k, v in ps.items():
                    r[f"{comp}_{k}"] = v
            ps_auc = qst.paired_summary(g["auc_qsvm"].values, g["auc_rbf"].values)
            for k, v in ps_auc.items():
                r[f"auc_qsvm_vs_rbf_{k}"] = v
            rows.append(r)
    return pd.DataFrame(rows)


def build_vit16(D):
    sub = D[D["set"].isin(VIT_SETS) & D["q"].isin(VIT_QS)].copy()
    rows = []
    for s in VIT_SETS:
        for q in VIT_QS:
            g = sub[(sub["set"] == s) & (sub["q"] == q)].sort_values("seed")
            if len(g) < 2:
                continue
            x, y = g["f1_qsvm"].values, g["f1_rbf"].values
            pb, _p2 = qst.signflip_p(x, y)
            pw, _ = qst.signflip_p(y, x)
            rows.append(dict(
                set=s, q=int(q), n_seeds=len(g),
                f1_qsvm=float(x.mean()), f1_lin=float(g["f1_lin"].mean()), f1_rbf=float(y.mean()),
                delta_rbf=float((x - y).mean()), delta_lin=float((x - g["f1_lin"].values).mean()),
                wins=int((x > y).sum()), ties=int((x == y).sum()), losses=int((x < y).sum()),
                p_better=float(pb), p_worse=float(pw),
                auc_qsvm=float(g["auc_qsvm"].mean()), auc_rbf=float(g["auc_rbf"].mean()),
                conc_frac_lt_1e3=float(g["conc_offdiag_frac_lt_1e-3"].mean()),
            ))
    C = pd.DataFrame(rows)
    C["holm_better"] = holm(C["p_better"].values)
    C["holm_worse"] = holm(C["p_worse"].values)

    contrast = sub.assign(c=sub["f1_qsvm"] - sub["f1_rbf"]).groupby(["set", "seed"]).c.mean().unstack("set")
    readings = {
        "r1_n_qsvm_ahead": int((C["holm_better"] < 0.05).sum()),
        "r1_n_rbf_ahead": int((C["holm_worse"] < 0.05).sum()),
        "r1_verdict": "holds" if int((C["holm_better"] < 0.05).sum()) == 0 else "does not hold",
    }
    for name, num, den in [
        ("r2_vit32", "vit32-in21k-cls", "vit32-in21k-mean"),
        ("r2_vit16", "vit16-in21k-cls", "vit16-in21k-mean"),
        ("r3_cls", "vit16-in21k-cls", "vit32-in21k-cls"),
        ("r3_mean", "vit16-in21k-mean", "vit32-in21k-mean"),
    ]:
        d = (contrast[num] - contrast[den]).values
        lo, hi = boot_ci_vit(d)
        ok = bool(lo >= -MARGIN and hi <= MARGIN)
        readings[name] = {
            "mean": float(d.mean()), "lo95": lo, "hi95": hi,
            "min_seed": float(d.min()), "max_seed": float(d.max()),
            "verdict": "does not matter" if ok else "matters",
        }
    return C, readings


def cell_verdict(delta, p_two):
    if p_two < 0.05 and delta > 0:
        return "ahead"
    if p_two < 0.05 and delta < 0:
        return "behind"
    return "no difference"


def load_stored_per_seed():
    frames = []
    for fn in sorted(glob.glob(os.path.join(STORED, "*", "screen.csv"))):
        frames.append(pd.read_csv(fn))
    return pd.concat(frames, ignore_index=True)


def evaluate(D, out_dir=None):
    S = build_summary(D)
    C, vit_read = build_vit16(D)

    S_t = pd.read_csv(os.path.join(STORED, "summary.csv"))
    C_t = pd.read_csv(os.path.join(STORED, "vit16_cells.csv"))
    D_t = load_stored_per_seed()
    _Ct_chk, vit_read_t = build_vit16(D_t)

    vrows = []
    s9_to = S[(S["set"].isin(ORDER)) & (S["q"] == 8)].copy()
    s9_t = S_t[(S_t["set"].isin(ORDER)) & (S_t["q"] == 8)].copy()
    p1_rbf_to, p1_rbf_t = [], []
    for s in ORDER:
        g = D[(D["set"] == s) & (D["q"] == 8)].sort_values("seed")
        p1_rbf_to.append(qst.signflip_p(g["f1_qsvm"].values, g["f1_rbf"].values)[0])
        gt = D_t[(D_t["set"] == s) & (D_t["q"] == 8)].sort_values("seed")
        p1_rbf_t.append(qst.signflip_p(gt["f1_qsvm"].values, gt["f1_rbf"].values)[0])
    h1_rbf_to = dict(zip(ORDER, holm(p1_rbf_to)))
    h1_rbf_t = dict(zip(ORDER, holm(p1_rbf_t)))

    for s in ORDER:
        r_to = s9_to[s9_to["set"] == s].iloc[0]
        r_t = s9_t[s9_t["set"] == s].iloc[0]
        g_to = D[(D["set"] == s) & (D["q"] == 8)].sort_values("seed").reset_index(drop=True)
        g_t = D_t[(D_t["set"] == s) & (D_t["q"] == 8)].sort_values("seed").reset_index(drop=True)
        for cname, dcol, pcol, scol in [
            ("qsvm_vs_rbf", "qsvm_vs_rbf_delta_mean", "qsvm_vs_rbf_p_signflip_two_sided", "f1_rbf"),
            ("qsvm_vs_lin", "qsvm_vs_lin_delta_mean", "qsvm_vs_lin_p_signflip_two_sided", "f1_lin"),
        ]:
            vt_to = cell_verdict(r_to[dcol], r_to[pcol])
            vt_t = cell_verdict(r_t[dcol], r_t[pcol])
            diff_seed = (g_to["f1_qsvm"] - g_to[scol]).values - (g_t["f1_qsvm"] - g_t[scol]).values
            vrows.append(dict(
                group="tab_encoders_q8", item=f"{s}:{cname}",
                value_to=float(r_to[dcol]), value_t=float(r_t[dcol]),
                diff_to_minus_t=float(r_to[dcol] - r_t[dcol]),
                seed_diff_min=float(diff_seed.min()), seed_diff_max=float(diff_seed.max()),
                p_to=float(r_to[pcol]), p_t=float(r_t[pcol]),
                verdict_to=vt_to, verdict_t=vt_t,
                same_or_changed="SAME" if vt_to == vt_t else "CHANGED",
            ))

    n_ahead_to = sum(1 for r in vrows if r["item"].endswith(":qsvm_vs_rbf") and r["verdict_to"] == "ahead")
    n_ahead_t = sum(1 for r in vrows if r["item"].endswith(":qsvm_vs_rbf") and r["verdict_t"] == "ahead")
    n_holm_ahead_to = sum(1 for s in ORDER if h1_rbf_to[s] < 0.05 and float(s9_to[s9_to["set"] == s]["qsvm_vs_rbf_delta_mean"].iloc[0]) > 0)
    n_holm_ahead_t = sum(1 for s in ORDER if h1_rbf_t[s] < 0.05 and float(s9_t[s9_t["set"] == s]["qsvm_vs_rbf_delta_mean"].iloc[0]) > 0)
    v_oth_to = "no quantum advantage" if n_ahead_to == 0 else "advantage detected"
    v_oth_t = "no quantum advantage" if n_ahead_t == 0 else "advantage detected"
    vrows.append(dict(
        group="experiment_level", item="OTH-9enc:q8_vs_rbf_unadj",
        value_to=float(n_ahead_to), value_t=float(n_ahead_t),
        diff_to_minus_t=float(n_ahead_to - n_ahead_t), seed_diff_min=np.nan, seed_diff_max=np.nan,
        p_to=np.nan, p_t=np.nan, verdict_to=v_oth_to, verdict_t=v_oth_t,
        same_or_changed="SAME" if v_oth_to == v_oth_t else "CHANGED",
    ))
    vrows.append(dict(
        group="experiment_level", item="OTH-9enc:q8_vs_rbf_holm9",
        value_to=float(n_holm_ahead_to), value_t=float(n_holm_ahead_t),
        diff_to_minus_t=float(n_holm_ahead_to - n_holm_ahead_t), seed_diff_min=np.nan, seed_diff_max=np.nan,
        p_to=np.nan, p_t=np.nan,
        verdict_to="no quantum advantage" if n_holm_ahead_to == 0 else "advantage detected",
        verdict_t="no quantum advantage" if n_holm_ahead_t == 0 else "advantage detected",
        same_or_changed="SAME" if (n_holm_ahead_to == 0) == (n_holm_ahead_t == 0) else "CHANGED",
    ))

    vrows.append(dict(
        group="vit16_readings", item="Reading1:44cells_holm_qsvm_ahead",
        value_to=float(vit_read["r1_n_qsvm_ahead"]), value_t=float(vit_read_t["r1_n_qsvm_ahead"]),
        diff_to_minus_t=float(vit_read["r1_n_qsvm_ahead"] - vit_read_t["r1_n_qsvm_ahead"]),
        seed_diff_min=np.nan, seed_diff_max=np.nan, p_to=np.nan, p_t=np.nan,
        verdict_to=vit_read["r1_verdict"], verdict_t=vit_read_t["r1_verdict"],
        same_or_changed="SAME" if vit_read["r1_verdict"] == vit_read_t["r1_verdict"] else "CHANGED",
    ))
    vrows.append(dict(
        group="vit16_readings", item="Reading1:44cells_holm_rbf_ahead",
        value_to=float(vit_read["r1_n_rbf_ahead"]), value_t=float(vit_read_t["r1_n_rbf_ahead"]),
        diff_to_minus_t=float(vit_read["r1_n_rbf_ahead"] - vit_read_t["r1_n_rbf_ahead"]),
        seed_diff_min=np.nan, seed_diff_max=np.nan, p_to=np.nan, p_t=np.nan,
        verdict_to=f"{vit_read['r1_n_rbf_ahead']} cells", verdict_t=f"{vit_read_t['r1_n_rbf_ahead']} cells",
        same_or_changed="SAME" if vit_read["r1_n_rbf_ahead"] == vit_read_t["r1_n_rbf_ahead"] else "CHANGED",
    ))
    for rkey in ["r2_vit32", "r2_vit16", "r3_cls", "r3_mean"]:
        a_, b_ = vit_read[rkey], vit_read_t[rkey]
        vrows.append(dict(
            group="vit16_readings", item=rkey,
            value_to=a_["mean"], value_t=b_["mean"],
            diff_to_minus_t=a_["mean"] - b_["mean"],
            seed_diff_min=a_["min_seed"], seed_diff_max=a_["max_seed"],
            p_to=np.nan, p_t=np.nan,
            verdict_to=a_["verdict"], verdict_t=b_["verdict"],
            same_or_changed="SAME" if a_["verdict"] == b_["verdict"] else "CHANGED",
        ))

    cm = C.merge(C_t[["set", "q", "delta_rbf", "holm_better", "holm_worse"]], on=["set", "q"], suffixes=("_to", "_t"))
    for _, r in cm.iterrows():
        vt_to = "ahead" if r["holm_better_to"] < 0.05 else ("behind" if r["holm_worse_to"] < 0.05 else "no difference")
        vt_t = "ahead" if r["holm_better_t"] < 0.05 else ("behind" if r["holm_worse_t"] < 0.05 else "no difference")
        g_to = D[(D["set"] == r["set"]) & (D["q"] == r["q"])].sort_values("seed").reset_index(drop=True)
        g_t = D_t[(D_t["set"] == r["set"]) & (D_t["q"] == r["q"])].sort_values("seed").reset_index(drop=True)
        ds = (g_to["f1_qsvm"] - g_to["f1_rbf"]).values - (g_t["f1_qsvm"] - g_t["f1_rbf"]).values
        vrows.append(dict(
            group="vit16_cell", item=f"{r['set']}:q{int(r['q'])}",
            value_to=float(r["delta_rbf_to"]), value_t=float(r["delta_rbf_t"]),
            diff_to_minus_t=float(r["delta_rbf_to"] - r["delta_rbf_t"]),
            seed_diff_min=float(ds.min()), seed_diff_max=float(ds.max()),
            p_to=float(min(r["holm_better_to"], r["holm_worse_to"])),
            p_t=float(min(r["holm_better_t"], r["holm_worse_t"])),
            verdict_to=vt_to, verdict_t=vt_t,
            same_or_changed="SAME" if vt_to == vt_t else "CHANGED",
        ))

    VC = pd.DataFrame(vrows)
    n_changed = int((VC["same_or_changed"] == "CHANGED").sum())
    changed_items = VC[VC["same_or_changed"] == "CHANGED"][
        ["group", "item", "verdict_t", "verdict_to", "value_t", "value_to"]
    ].to_dict("records")

    decision = {
        "n_units": int(len(D)),
        "n_cells": int(len(S)),
        "n_vit16_cells": int(len(C)),
        "max_abs_test_angle_overall": float(D["max_abs_test_angle"].max()),
        "total_test_rows_outside_unit": int(D["test_rows_outside_range"].sum()),
        "n_verdicts_checked": int(len(VC)),
        "n_changed": n_changed,
        "overall_status": "SAME" if n_changed == 0 else "CHANGED",
        "changed_items": changed_items,
        "vit16_readings_to": vit_read,
        "vit16_readings_t": vit_read_t,
    }

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        S.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
        C.to_csv(os.path.join(out_dir, "vit16_cells.csv"), index=False)
        VC.to_csv(os.path.join(out_dir, "variant_comparison.csv"), index=False)
        with open(os.path.join(out_dir, "decision.json"), "w", encoding="utf-8") as fh:
            json.dump(decision, fh, indent=2)

        L = [
            "## Results of the pooling and patch-size screen (train-only MinMax, post hoc)",
            "",
            f"Cells: {len(C)} (four sets, q = {', '.join(map(str, VIT_QS))}), ten seeds each.",
            "",
            f"**Reading 1: \"No encoder variant gives the QSVM a significant advantage over the balanced RBF\" {vit_read['r1_verdict']}.** "
            f"Cells with Holm p below 0.05 in favour of the QSVM: {vit_read['r1_n_qsvm_ahead']}. "
            f"Cells with the RBF significantly ahead: {vit_read['r1_n_rbf_ahead']}.",
            "",
        ]
        for lbl, key in [
            ("Reading 2 (vit32): pooling", "r2_vit32"),
            ("Reading 2 (vit16): pooling", "r2_vit16"),
            ("Reading 3 (cls): patch size", "r3_cls"),
            ("Reading 3 (mean): patch size", "r3_mean"),
        ]:
            rv = vit_read[key]
            L.append(
                f"- **{lbl} {rv['verdict']}** (mean over seeds {rv['mean']:+.4f}, "
                f"95 percent bootstrap interval [{rv['lo95']:+.4f}, {rv['hi95']:+.4f}], margin +-{MARGIN})."
            )
        L += [
            "",
            "| set | " + " | ".join(f"q = {q}" for q in VIT_QS) + " | mean over q |",
            "|---|" + "---|" * (len(VIT_QS) + 1),
        ]
        for s in VIT_SETS:
            cells = [f"{C[(C['set'] == s) & (C['q'] == q)]['delta_rbf'].iloc[0]:+.3f}" for q in VIT_QS]
            L.append(f"| {s} | " + " | ".join(cells) + f" | {C[C['set'] == s]['delta_rbf'].mean():+.3f} |")
        txt_vit = "\n".join(L) + "\n"
        assert "\u2014" not in txt_vit and "\u2013" not in txt_vit
        with open(os.path.join(out_dir, "vit16_readings.md"), "w", encoding="utf-8") as fh:
            fh.write(txt_vit)

        md = [
            "## q = 8, seeds 0-9, train-only MinMax (mean +- sd over seeds; lambda = 1e-2 N)",
            "",
            "| set | dim | g(RBF->Q) | s_Q | s_RBF | eff. rank | F1 QSVM | F1 linear | F1 RBF | QSVM - lin (p) | QSVM - RBF (p) |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for s in ORDER:
            r = S[(S["set"] == s) & (S["q"] == 8)].iloc[0]
            md.append(
                f"| {s} | {int(r['dim'])} | {r['g_rbf_to_q_mean']:.2f} | {r['s_q_mean']:.1f} | {r['s_rbf_mean']:.1f} | "
                f"{r['conc_eff_rank_mean']:.1f} | {r['f1_qsvm_mean']:.3f} | {r['f1_lin_mean']:.3f} | {r['f1_rbf_mean']:.3f} | "
                f"{r['qsvm_vs_lin_delta_mean']:+.3f} ({r['qsvm_vs_lin_p_signflip_two_sided']:.3f}) | "
                f"{r['qsvm_vs_rbf_delta_mean']:+.3f} ({r['qsvm_vs_rbf_p_signflip_two_sided']:.3f}) |"
            )
        txt_scr = "\n".join(md) + "\n"
        assert "\u2014" not in txt_scr and "\u2013" not in txt_scr
        with open(os.path.join(out_dir, "screen_tables.md"), "w", encoding="utf-8") as fh:
            fh.write(txt_scr)

    return S, C, VC, decision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    D = load_parts(a.parts)
    if len(D) != 710:
        raise SystemExit(f"Expected 710 units, got {len(D)}")
    _S, _C, _VC, dec = evaluate(D, a.out)
    print(f"aggregated n_units={dec['n_units']} n_changed={dec['n_changed']} status={dec['overall_status']}", flush=True)
    if dec["changed_items"]:
        print("CHANGED ITEMS:", json.dumps(dec["changed_items"], indent=2), flush=True)


if __name__ == "__main__":
    main()
