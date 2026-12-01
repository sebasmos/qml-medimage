#!/usr/bin/env python
"""
subgroup_aggregate.py -- Aggregate GAP-10d (results/2026-11_method_subgroup_behaviour_train_only).
Produces all_results.csv, subgroup_comparison.csv, summary.md,
variant_comparison.csv, and decision.json.
"""
import argparse
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
STORED_DIR = os.path.join(REPO, "results", "2026-11_method_subgroup_behaviour")

ENCODERS = ["medsiglip-v2", "rad-dino"]
QS = [4, 8, 16]
MODELS = ["qsvm_b1", "qsvm_b0.25", "linear", "rbf", "rbf_cv", "rbf_x4"]
VAR_LIST = ["sex", "age", "race", "view"]
METRICS = ["auc", "f1", "tpr", "fpr", "ece"]
COMPS = [
    ("qsvm_b1", "rbf"), ("qsvm_b1", "linear"),
    ("qsvm_b0.25", "rbf"), ("qsvm_b0.25", "linear"),
    ("qsvm_b1", "rbf_cv"), ("rbf_x4", "rbf"),
]


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    out = np.empty_like(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        out[i] = min(1.0, run)
    return out


def signflip_p(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    obs = d.mean()
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    null = (signs * d[None, :]).mean(axis=1)
    p1 = float(np.mean(null >= obs - 1e-12))
    p2 = float(np.mean(np.abs(null) >= abs(obs) - 1e-12))
    return p1, p2


def load_parts(parts_dir, expected_files):
    files = sorted(glob.glob(os.path.join(parts_dir, "*_q*.csv")))
    if len(files) != expected_files:
        raise RuntimeError(f"Expected {expected_files} CSVs in {parts_dir}, found {len(files)}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df


def per_seed_stats(df):
    d = df[(df["var"] != "all") & (df.survives == 1)]
    recs = []
    for (enc, q, seed, mod), g in d.groupby(["encoder", "q", "seed", "model"]):
        for v in VAR_LIST + ["pooled"]:
            gg = g if v == "pooled" else g[g["var"] == v]
            if len(gg) < 2:
                continue
            r = {"encoder": enc, "q": int(q), "seed": int(seed), "model": mod, "var": v, "n_cells": len(gg)}
            for m in METRICS:
                r[f"{m}_macro"] = float(gg[m].mean())
                r[f"{m}_gap"] = float(gg[m].max() - gg[m].min())
            recs.append(r)
    return pd.DataFrame(recs)


def compare(ps):
    recs = []
    for (enc, q), g in ps.groupby(["encoder", "q"]):
        for a, b in COMPS:
            for v in VAR_LIST + ["pooled"]:
                A = g[(g.model == a) & (g["var"] == v)].set_index("seed")
                B = g[(g.model == b) & (g["var"] == v)].set_index("seed")
                seeds = sorted(set(A.index) & set(B.index))
                if len(seeds) < 3:
                    continue
                for m in [f"{k}_{t}" for k in METRICS for t in ("macro", "gap")]:
                    xa, xb = A.loc[seeds, m].to_numpy(float), B.loc[seeds, m].to_numpy(float)
                    p_a_gt_b, p2 = signflip_p(xa, xb)
                    p_a_lt_b, _ = signflip_p(xb, xa)
                    recs.append({
                        "encoder": enc, "q": int(q), "a": a, "b": b, "var": v, "metric": m,
                        "n_seeds": len(seeds), "a_mean": float(xa.mean()), "b_mean": float(xb.mean()),
                        "delta_mean": float((xa - xb).mean()), "p_two_sided": p2,
                        "p_a_less": p_a_lt_b, "p_a_greater": p_a_gt_b,
                    })
    c = pd.DataFrame(recs)
    for col in ["p_two_sided", "p_a_less", "p_a_greater"]:
        c[f"{col}_holm"] = np.nan
    for _, idx in c[c["var"].isin(VAR_LIST)].groupby(["encoder", "q", "a", "b", "metric"]).groups.items():
        for col in ["p_two_sided", "p_a_less", "p_a_greater"]:
            c.loc[idx, f"{col}_holm"] = holm(c.loc[idx, col].to_numpy(float))
    return c


def evaluate_criterion_12(comp):
    cells = []
    for q in QS:
        for v in VAR_LIST:
            flags = []
            details = {}
            for enc in ENCODERS:
                for b in ["rbf", "linear"]:
                    r = comp[
                        (comp.encoder == enc) & (comp.q == q)
                        & (comp.a == "qsvm_b1") & (comp.b == b)
                        & (comp["var"] == v) & (comp.metric == "auc_gap")
                    ]
                    key = f"{enc}_vs_{b}"
                    if r.empty:
                        flags.append(False)
                        details[key] = {"available": False}
                    else:
                        r0 = r.iloc[0]
                        ok = bool(r0.p_a_less_holm < 0.05 and r0.delta_mean < 0)
                        flags.append(ok)
                        details[key] = {
                            "available": True,
                            "n_seeds": int(r0.n_seeds),
                            "delta_mean": float(r0.delta_mean),
                            "p_a_less": float(r0.p_a_less),
                            "p_a_less_holm": float(r0.p_a_less_holm),
                            "ok": ok,
                        }
            cells.append({"q": int(q), "var": v, "meets": bool(all(flags)), "details": details})
    return cells


def classify_row_verdict(r):
    if r.a == "qsvm_b1" and r.b in ("rbf", "linear") and r.metric == "auc_gap" and r.var != "pooled":
        return "smaller_gap" if (r.p_a_less_holm < 0.05 and r.delta_mean < 0) else "not separated"
    p_use = r.p_two_sided_holm if r.var != "pooled" else r.p_two_sided
    if pd.notna(p_use) and p_use < 0.05:
        return "higher" if r.delta_mean > 0 else "lower"
    return "not separated"


def build_variant_comparison(comp_to, ps_to, comp_t, ps_t):
    key = ["encoder", "q", "a", "b", "var", "metric"]
    t_idx = comp_t.set_index(key)
    rows = []
    for r in comp_to.itertuples(index=False):
        rt = t_idx.loc[(r.encoder, r.q, r.a, r.b, r.var, r.metric)]
        g_to = ps_to[(ps_to.encoder == r.encoder) & (ps_to.q == r.q) & (ps_to["var"] == r.var)]
        g_t = ps_t[(ps_t.encoder == r.encoder) & (ps_t.q == r.q) & (ps_t["var"] == r.var)]
        A_to = g_to[g_to.model == r.a].set_index("seed")[r.metric]
        B_to = g_to[g_to.model == r.b].set_index("seed")[r.metric]
        A_t = g_t[g_t.model == r.a].set_index("seed")[r.metric]
        B_t = g_t[g_t.model == r.b].set_index("seed")[r.metric]
        seeds = sorted(set(A_to.index) & set(B_to.index) & set(A_t.index) & set(B_t.index))
        d_to_s = (A_to.loc[seeds] - B_to.loc[seeds]).to_numpy(float)
        d_t_s = (A_t.loc[seeds] - B_t.loc[seeds]).to_numpy(float)
        diff_s = d_to_s - d_t_s
        v_to = classify_row_verdict(r)
        # construct namedtuple-like object for T
        class _RT:
            pass
        rt_obj = _RT()
        rt_obj.a, rt_obj.b, rt_obj.metric, rt_obj.var = r.a, r.b, r.metric, r.var
        rt_obj.delta_mean = float(rt["delta_mean"])
        rt_obj.p_a_less_holm = float(rt["p_a_less_holm"]) if pd.notna(rt["p_a_less_holm"]) else np.nan
        rt_obj.p_two_sided_holm = float(rt["p_two_sided_holm"]) if pd.notna(rt["p_two_sided_holm"]) else np.nan
        rt_obj.p_two_sided = float(rt["p_two_sided"])
        v_t = classify_row_verdict(rt_obj)
        is_primary = bool(r.a == "qsvm_b1" and r.b in ("rbf", "linear") and r.metric == "auc_gap" and r.var != "pooled")
        rows.append({
            "encoder": r.encoder, "q": int(r.q), "a": r.a, "b": r.b, "var": r.var, "metric": r.metric,
            "is_primary_auc_gap": int(is_primary), "n_seeds": int(r.n_seeds),
            "to_a_mean": float(r.a_mean), "t_a_mean": float(rt["a_mean"]),
            "to_b_mean": float(r.b_mean), "t_b_mean": float(rt["b_mean"]),
            "to_delta": float(r.delta_mean), "t_delta": float(rt["delta_mean"]),
            "diff_delta_to_minus_t": float(r.delta_mean - float(rt["delta_mean"])),
            "to_seed_delta_min": float(d_to_s.min()), "to_seed_delta_max": float(d_to_s.max()),
            "seed_diff_delta_min": float(diff_s.min()), "seed_diff_delta_max": float(diff_s.max()),
            "to_p_a_less": float(r.p_a_less), "t_p_a_less": float(rt["p_a_less"]),
            "to_p_a_less_holm": float(r.p_a_less_holm) if pd.notna(r.p_a_less_holm) else np.nan,
            "t_p_a_less_holm": float(rt["p_a_less_holm"]) if pd.notna(rt["p_a_less_holm"]) else np.nan,
            "to_p_two_sided_holm": float(r.p_two_sided_holm) if pd.notna(r.p_two_sided_holm) else np.nan,
            "t_p_two_sided_holm": float(rt["p_two_sided_holm"]) if pd.notna(rt["p_two_sided_holm"]) else np.nan,
            "to_verdict": v_to, "t_verdict": v_t,
            "status": "SAME" if v_to == v_t else "CHANGED",
        })
    return pd.DataFrame(rows)


def md(cols, rows):
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def fp(p):
    return "nan" if pd.isna(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def write_summary_md(out_path, df, ps, comp, crit):
    L = [
        "# 2026-11_method_subgroup_behaviour_train_only: summary (N4, post hoc, unclipped train-only MinMax)",
        "",
        f"{len(df)} rows, {df.groupby(['encoder', 'q']).ngroups} (encoder, q) cells, seeds {sorted(int(s) for s in df.seed.unique())}. "
        "Aggregates only. Mean over seeds and surviving subgroup cells (>= 15 pos and >= 15 neg).",
        "",
    ]
    surv = df[(df.model == "rbf") & (df.q == df.q.min()) & (df["var"] != "all")].groupby(["encoder", "var", "group"]).survives.sum().reset_index()
    L += ["## Surviving seeds per cell (of 10)", "", md(["encoder", "variable", "group", "seeds surviving"], surv.values.tolist()), ""]
    d = df[(df["var"] != "all") & (df.survives == 1)]
    allt = df[df["var"] == "all"].groupby(["encoder", "q", "model"])[["f1", "auc"]].mean()
    rows = []
    for (enc, q, mod), g in d.groupby(["encoder", "q", "model"]):
        rows.append([enc, q, mod] + [f"{g[m].mean():.3f}" for m in METRICS] + [f"{allt.loc[(enc, q, mod), 'f1']:.3f}", f"{allt.loc[(enc, q, mod), 'auc']:.3f}"])
    rows.sort(key=lambda r: (r[0], r[1], MODELS.index(r[2])))
    L += ["## Mean subgroup metrics per encoder, q, model", "",
          md(["encoder", "q", "model", "AUC", "F1", "TPR", "FPR", "ECE", "overall F1", "overall AUC"], rows), ""]

    def table(metric, pcol, hcol, title, pairs):
        out = [f"## {title}", ""]
        trows = []
        c = comp[(comp.metric == metric) & comp.apply(lambda r: (r.a, r.b) in pairs, axis=1)].sort_values(["encoder", "q", "a", "b", "var"])
        for r in c.itertuples():
            trows.append([
                r.encoder, r.q, f"{r.a} - {r.b}", r.var, r.n_seeds,
                f"{r.a_mean:.4f}", f"{r.b_mean:.4f}", f"{r.delta_mean:+.4f}",
                fp(getattr(r, pcol)), fp(getattr(r, hcol)) if r.var != "pooled" else "n/a",
            ])
        return out + [md(["encoder", "q", "comparison", "variable", "seeds", "a", "b", "a - b", "p", "p Holm"], trows), ""]

    main_p = [("qsvm_b1", "rbf"), ("qsvm_b1", "linear")]
    L += table("auc_gap", "p_a_less", "p_a_less_holm", "Pre-registered: AUC worst-group gap, QSVM(b1) minus classical", main_p)
    L += table("auc_macro", "p_two_sided", "p_two_sided_holm", "Macro AUC, QSVM(b1) minus classical", main_p)
    L += table("ece_gap", "p_two_sided", "p_two_sided_holm", "ECE gap, QSVM(b1) minus classical", main_p)
    L += table("f1_gap", "p_two_sided", "p_two_sided_holm", "F1 gap, QSVM(b1) minus classical", main_p)

    L += ["## Pre-registered decision", ""]
    crows = []
    nmeet = sum(1 for c in crit if c["meets"])
    for c in crit:
        det = []
        for enc in ENCODERS:
            for b in ["rbf", "linear"]:
                info = c["details"][f"{enc}_vs_{b}"]
                if not info["available"]:
                    det.append("n/a")
                else:
                    det.append(f"{info['delta_mean']:+.3f} (p {fp(info['p_a_less_holm'])})")
        crows.append([c["q"], c["var"], *det, "YES" if c["meets"] else "no"])
    L += [
        md(["q", "variable"] + [f"{e} vs {b}" for e in ENCODERS for b in ["rbf", "linear"]] + ["meets"], crows),
        "",
        f"**Cells meeting the pre-registered question: {nmeet} of {len(crit)}.**",
        "",
    ]
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--stored", default=STORED_DIR)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    df_to = load_parts(a.parts, 60)
    df_t = load_parts(os.path.join(a.stored, "parts"), 6)
    comp_t_disk = pd.read_csv(os.path.join(a.stored, "subgroup_comparison.csv"))

    ps_to = per_seed_stats(df_to)
    ps_t = per_seed_stats(df_t)
    comp_to = compare(ps_to)
    comp_t = compare(ps_t)

    key = ["encoder", "q", "a", "b", "var", "metric"]
    chk_t = comp_t.merge(comp_t_disk, on=key, suffixes=("_re", "_disk"))
    num_cols = ["a_mean", "b_mean", "delta_mean", "p_two_sided", "p_a_less", "p_a_greater", "p_a_less_holm", "p_two_sided_holm"]
    stored_max_diff = 0.0
    for c in num_cols:
        x = chk_t[f"{c}_re"].to_numpy(float)
        y = chk_t[f"{c}_disk"].to_numpy(float)
        ok = ~(np.isnan(x) | np.isnan(y))
        if ok.any():
            stored_max_diff = max(stored_max_diff, float(np.max(np.abs(x[ok] - y[ok]))))
    if stored_max_diff > 1e-12:
        raise RuntimeError(f"Stored T recomputation mismatch: {stored_max_diff:.3e}")

    crit_to = evaluate_criterion_12(comp_to)
    crit_t = evaluate_criterion_12(comp_t)
    vc = build_variant_comparison(comp_to, ps_to, comp_t, ps_t)

    os.makedirs(a.out, exist_ok=True)
    df_to.to_csv(os.path.join(a.out, "all_results.csv"), index=False)
    comp_to.to_csv(os.path.join(a.out, "subgroup_comparison.csv"), index=False)
    vc.to_csv(os.path.join(a.out, "variant_comparison.csv"), index=False)
    write_summary_md(os.path.join(a.out, "summary.md"), df_to, ps_to, comp_to, crit_to)

    # Overall F1/AUC summary (var == 'all')
    all_to = df_to[df_to["var"] == "all"]
    all_t = df_t[df_t["var"] == "all"]
    overall_f1 = {}
    for m in MODELS:
        s_to = all_to[all_to.model == m].sort_values(["encoder", "q", "seed"])["f1"].to_numpy(float)
        s_t = all_t[all_t.model == m].sort_values(["encoder", "q", "seed"])["f1"].to_numpy(float)
        diff = s_to - s_t
        overall_f1[m] = {
            "to_mean_f1": float(s_to.mean()),
            "t_mean_f1": float(s_t.mean()),
            "diff_to_minus_t": float(diff.mean()),
            "seed_diff_min": float(diff.min()),
            "seed_diff_max": float(diff.max()),
        }

    units = df_to.groupby(["encoder", "q", "seed"], as_index=False).first()
    unclipped = {
        "n_units": int(len(units)),
        "units_with_test_rows_outside_range": int((units["test_rows_outside_range"] > 0).sum()),
        "total_test_rows_outside_range": int(units["test_rows_outside_range"].sum()),
        "max_abs_test_angle": float(units["max_abs_test_angle"].max()),
        "max_abs_train_angle": float(units["max_abs_train_angle"].max()),
    }

    n_met_to = sum(1 for c in crit_to if c["meets"])
    n_met_t = sum(1 for c in crit_t if c["meets"])
    exp_verdict = "SAME" if n_met_to == 0 else "CHANGED"
    prim = vc[vc["is_primary_auc_gap"] == 1]

    decision = {
        "gap_id": "GAP-10d",
        "experiment": "2026-11_method_subgroup_behaviour_train_only",
        "role": "post_hoc_unclipped_train_only_minmax_refit",
        "experiment_verdict": exp_verdict,
        "n_criterion_cells": 12,
        "n_criterion_met_to": int(n_met_to),
        "n_criterion_met_t": int(n_met_t),
        "criterion_cells_to": crit_to,
        "n_subgroup_comparison_rows": int(len(comp_to)),
        "n_primary_auc_gap_rows": int(len(prim)),
        "n_primary_auc_gap_changed": int((prim["status"] == "CHANGED").sum()),
        "changed_primary_auc_gap_rows": prim[prim["status"] == "CHANGED"][
            ["encoder", "q", "a", "b", "var", "to_delta", "t_delta",
             "to_p_a_less_holm", "t_p_a_less_holm", "to_verdict", "t_verdict"]
        ].to_dict(orient="records"),
        "n_all_comparison_rows_changed": int((vc["status"] == "CHANGED").sum()),
        "overall_f1_summary": overall_f1,
        "stored_t_recompute_max_diff": stored_max_diff,
        "unclipped_audit": unclipped,
    }
    with open(os.path.join(a.out, "decision.json"), "w", encoding="utf-8") as fh:
        json.dump(decision, fh, indent=2)
    print(
        f"GAP-10d aggregate done: experiment_verdict={exp_verdict} met={n_met_to}/12 "
        f"prim_changed={decision['n_primary_auc_gap_changed']}/{len(prim)} rows={len(comp_to)}"
    )


if __name__ == "__main__":
    main()
