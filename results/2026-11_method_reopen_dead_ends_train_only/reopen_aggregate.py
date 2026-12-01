#!/usr/bin/env python
"""
reopen_aggregate.py -- Aggregate GAP-10b (results/2026-11_method_reopen_dead_ends_train_only).
Produces all_results.csv, comparison.csv, summary.md, group_summary.csv,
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
STORED_DIR = os.path.join(REPO, "results", "2026-11_method_reopen_dead_ends")

MODELS = ["medsiglip-448-v2", "rad-dino"]
QS = [4, 6, 8]
GAMMAS = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0]
EXPERIMENT = {
    "bsp_b1": "ref", "bsp_b0.25": "#8", "bsp_b0.5": "#8", "bsp_b1.5": "#8", "bsp_b2": "#8",
    "bsp_r2": "#12", "bsp_r3": "#12", "projZ_cv": "#13", "projZ_cv_old": "#13",
    "proj_bloch_med": "#13", "dense": "N1-dense", "three_dof": "#16",
}
for _g in GAMMAS:
    EXPERIMENT[f"projZ_g{_g:g}"] = "#13"
GROUPS = ["#8", "#12", "#13", "#16", "N1-dense"]


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps, kind="stable")
    m = len(ps)
    adj = np.empty(m)
    run_max = 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, (m - rank) * ps[i])
        adj[i] = min(1.0, run_max)
    return adj


def paired_summary(a, b, n_iters=10000, seed=42):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    d = a - b
    w, t_, l = int((a > b).sum()), int((a == b).sum()), int((a < b).sum())
    rng = np.random.RandomState(seed)
    boot = d[rng.randint(0, n, size=(n_iters, n))].mean(axis=1)
    obs = d.mean()
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    null = (signs * d[None, :]).mean(axis=1)
    p1 = float(np.mean(null >= obs - 1e-12))
    p2 = float(np.mean(np.abs(null) >= abs(obs) - 1e-12))
    return {
        "wins": w, "ties": t_, "losses": l,
        "delta_mean": float(obs),
        "delta_std": float(np.std(d, ddof=1)) if n > 1 else float("nan"),
        "ci_low_95": float(np.percentile(boot, 2.5)),
        "ci_high_95": float(np.percentile(boot, 97.5)),
        "p_value": float(np.mean(boot <= 0)),
        "p_signflip_one_sided": p1,
        "p_signflip_two_sided": p2,
    }


def load_parts(parts_dir, expected_files):
    files = sorted(glob.glob(os.path.join(parts_dir, "*.csv")))
    if len(files) != expected_files:
        raise RuntimeError(f"Expected {expected_files} CSVs in {parts_dir}, found {len(files)}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df, files


def build_comparison(df):
    out = []
    extra = []
    for (model, q), g in df.groupby(["model", "q"]):
        def piv(v, nf, col="test_f1"):
            return g[(g.variant == v) & (g.n_feat == nf)].sort_values("seed")[col].values
        for v in g.variant.unique():
            if v.startswith("svm_"):
                continue
            nf = int(g[g.variant == v].n_feat.iloc[0])
            a = piv(v, nf)
            lin, rbf, ref = piv("svm_linear_bal", nf), piv("svm_rbf_bal", nf), piv("bsp_b1", q)
            sub = g[g.variant == v].sort_values("seed")
            row = {
                "model": model, "q": int(q), "variant": v, "experiment": EXPERIMENT.get(v),
                "n_feat": nf, "n_seeds": len(a), "f1_mean": float(a.mean()),
                "f1_sd": float(a.std(ddof=1)), "auc_mean": float(sub.test_auc.mean()),
                "collapse_n": int(sub.collapse.sum()), "f1_linear_same_feat": float(lin.mean()),
                "f1_rbf_same_feat": float(rbf.mean()), "g_rbf_to_q": float(sub.g_rbf_to_q.mean()),
                "sq_over_srbf": float(sub.sq_over_srbf.mean()), "eff_rank": float(sub.eff_rank.mean()),
            }
            ex_row = {"model": model, "q": int(q), "variant": v}
            for tag, b in (("lin", lin), ("rbf", rbf), ("bspb1", ref)):
                if tag == "bspb1" and v == "bsp_b1":
                    continue
                s = paired_summary(a, b)
                row.update({
                    f"d_{tag}": s["delta_mean"],
                    f"W_{tag}": f"{s['wins']}/{s['ties']}/{s['losses']}",
                    f"p_boot_{tag}": s["p_value"],
                    f"p_flip_{tag}": s["p_signflip_one_sided"],
                    f"ci_{tag}": f"[{s['ci_low_95']:.3f},{s['ci_high_95']:.3f}]",
                })
                ex_row[f"p_two_{tag}"] = s["p_signflip_two_sided"]
            out.append(row)
            extra.append(ex_row)
    cmp_ = pd.DataFrame(out)
    ex_df = pd.DataFrame(extra)
    merged = cmp_.merge(ex_df, on=["model", "q", "variant"])
    # Holm across the 6 (model, q) cells per variant
    for col_in, col_out in [
        ("p_flip_rbf", "p_holm6_rbf_one"),
        ("p_two_rbf", "p_holm6_rbf_two"),
        ("p_flip_lin", "p_holm6_lin_one"),
        ("p_two_lin", "p_holm6_lin_two"),
    ]:
        merged[col_out] = np.nan
        for _, idx in merged.groupby("variant").groups.items():
            merged.loc[idx, col_out] = holm(merged.loc[idx, col_in].to_numpy(float))
    return cmp_, merged


def classify_cell_vs_rbf(delta, p_holm_two):
    if p_holm_two < 0.05:
        return "ahead" if delta > 0 else "behind"
    return "not separated"


def build_group_summary(merged):
    ref_f1 = float(merged[merged.variant == "bsp_b1"]["f1_mean"].mean())
    rows = []
    for ex in GROUPS:
        s = merged[merged.experiment == ex]
        best_v = s.groupby("variant")["f1_mean"].mean().idxmax()
        bv = s[s.variant == best_v]
        f1_best = float(bv["f1_mean"].mean())
        f1_lin = float(bv["f1_linear_same_feat"].mean())
        f1_rbf = float(bv["f1_rbf_same_feat"].mean())
        delta_best = f1_best - max(f1_lin, f1_rbf)
        wins_one = int((s["p_flip_lin"] < 0.05).sum() + (s["p_flip_rbf"] < 0.05).sum())
        losses_one = int((s["p_flip_lin"] > 0.95).sum() + (s["p_flip_rbf"] > 0.95).sum())
        n_tests = int(2 * len(s))
        ahead_rbf_holm_one = int(((s["d_rbf"] > 0) & (s["p_holm6_rbf_one"] < 0.05)).sum())
        ahead_rbf_holm_two = int(((s["d_rbf"] > 0) & (s["p_holm6_rbf_two"] < 0.05)).sum())
        behind_rbf_holm_two = int(((s["d_rbf"] < 0) & (s["p_holm6_rbf_two"] < 0.05)).sum())
        if ahead_rbf_holm_one > 0 or ahead_rbf_holm_two > 0:
            verdict = "ahead"
        elif ex == "N1-dense" and delta_best < -0.01 and losses_one >= 6:
            verdict = "below baselines"
        elif ex == "#13":
            verdict = "tie (Bloch-vector variant)"
        else:
            verdict = "tie"
        rows.append({
            "experiment": ex,
            "best_variant": best_v,
            "n_cells": 6,
            "f1_best_variant": f1_best,
            "f1_linear_same_feat": f1_lin,
            "f1_rbf_same_feat": f1_rbf,
            "f1_bsp_b1": ref_f1,
            "delta_vs_best_baseline": delta_best,
            "wins_one_sided_005": wins_one,
            "losses_one_sided_005": losses_one,
            "n_tests": n_tests,
            "cells_ahead_rbf_holm6_one": ahead_rbf_holm_one,
            "cells_ahead_rbf_holm6_two": ahead_rbf_holm_two,
            "cells_behind_rbf_holm6_two": behind_rbf_holm_two,
            "verdict": verdict,
        })
    return pd.DataFrame(rows)


def build_variant_comparison(m_to, df_to, m_t, df_t):
    key = ["model", "q", "variant"]
    t_idx = m_t.set_index(key)
    rows = []
    for r in m_to.itertuples(index=False):
        rt = t_idx.loc[(r.model, r.q, r.variant)]
        g_to = df_to[(df_to.model == r.model) & (df_to.q == r.q)]
        g_t = df_t[(df_t.model == r.model) & (df_t.q == r.q)]
        a_to = g_to[(g_to.variant == r.variant) & (g_to.n_feat == r.n_feat)].sort_values("seed")["test_f1"].to_numpy(float)
        a_t = g_t[(g_t.variant == r.variant) & (g_t.n_feat == r.n_feat)].sort_values("seed")["test_f1"].to_numpy(float)
        rbf_to = g_to[(g_to.variant == "svm_rbf_bal") & (g_to.n_feat == r.n_feat)].sort_values("seed")["test_f1"].to_numpy(float)
        rbf_t = g_t[(g_t.variant == "svm_rbf_bal") & (g_t.n_feat == r.n_feat)].sort_values("seed")["test_f1"].to_numpy(float)
        d_rbf_to_s = a_to - rbf_to
        d_rbf_t_s = a_t - rbf_t
        v_to = classify_cell_vs_rbf(float(r.d_rbf), float(r.p_holm6_rbf_two))
        v_t = classify_cell_vs_rbf(float(rt["d_rbf"]), float(rt["p_holm6_rbf_two"]))
        rows.append({
            "model": r.model, "q": int(r.q), "variant": r.variant, "experiment": r.experiment,
            "n_feat": int(r.n_feat), "n_seeds": int(r.n_seeds),
            "to_f1_mean": float(r.f1_mean), "t_f1_mean": float(rt["f1_mean"]),
            "diff_f1_mean": float(r.f1_mean - float(rt["f1_mean"])),
            "seed_diff_f1_min": float((a_to - a_t).min()), "seed_diff_f1_max": float((a_to - a_t).max()),
            "to_d_rbf": float(r.d_rbf), "t_d_rbf": float(rt["d_rbf"]),
            "diff_d_rbf": float(r.d_rbf - float(rt["d_rbf"])),
            "to_seed_d_rbf_min": float(d_rbf_to_s.min()), "to_seed_d_rbf_max": float(d_rbf_to_s.max()),
            "seed_diff_d_rbf_min": float((d_rbf_to_s - d_rbf_t_s).min()),
            "seed_diff_d_rbf_max": float((d_rbf_to_s - d_rbf_t_s).max()),
            "to_d_lin": float(r.d_lin), "t_d_lin": float(rt["d_lin"]),
            "diff_d_lin": float(r.d_lin - float(rt["d_lin"])),
            "to_p_flip_rbf": float(r.p_flip_rbf), "t_p_flip_rbf": float(rt["p_flip_rbf"]),
            "to_p_two_rbf": float(r.p_two_rbf), "t_p_two_rbf": float(rt["p_two_rbf"]),
            "to_p_holm6_rbf_one": float(r.p_holm6_rbf_one), "t_p_holm6_rbf_one": float(rt["p_holm6_rbf_one"]),
            "to_p_holm6_rbf_two": float(r.p_holm6_rbf_two), "t_p_holm6_rbf_two": float(rt["p_holm6_rbf_two"]),
            "to_verdict_rbf_holm6": v_to, "t_verdict_rbf_holm6": v_t,
            "status": "SAME" if v_to == v_t else "CHANGED",
        })
    return pd.DataFrame(rows)


def write_summary_md(out_path, cmp_):
    cols = [
        "model", "q", "variant", "n_feat", "f1_mean", "collapse_n", "f1_linear_same_feat",
        "f1_rbf_same_feat", "d_lin", "W_lin", "p_flip_lin", "d_rbf", "W_rbf", "p_flip_rbf",
        "d_bspb1", "g_rbf_to_q", "sq_over_srbf", "eff_rank",
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(
            "# Reopened dead ends (N1, post hoc, unclipped train-only MinMax): balanced SVC C=1, "
            "raw kernels, seeds 0-9, one-sided sign-flip p (H1: variant > baseline). "
            "d_bspb1 = paired delta vs bsp_b1 at q features.\n\n"
        )
        for ex in ["ref", "#8", "#12", "#13", "#16", "N1-dense"]:
            sub = cmp_[cmp_.experiment == ex]
            if len(sub) == 0:
                continue
            f.write(f"## {ex}\n\n" + sub[cols].round(4).to_markdown(index=False) + "\n\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--stored", default=STORED_DIR)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    df_to, _ = load_parts(a.parts, 60)
    df_t, _ = load_parts(os.path.join(a.stored, "parts"), 6)
    cmp_t_disk = pd.read_csv(os.path.join(a.stored, "comparison.csv"))

    cmp_to, m_to = build_comparison(df_to)
    cmp_t, m_t = build_comparison(df_t)

    # Verify stored T recomputation
    key = ["model", "q", "variant"]
    chk_t = cmp_t.merge(cmp_t_disk, on=key, suffixes=("_re", "_disk"))
    num_cols = ["f1_mean", "f1_sd", "auc_mean", "f1_linear_same_feat", "f1_rbf_same_feat", "d_lin", "p_flip_lin", "d_rbf", "p_flip_rbf"]
    stored_max_diff = max(float(np.max(np.abs(chk_t[f"{c}_re"] - chk_t[f"{c}_disk"]))) for c in num_cols)
    if stored_max_diff > 1e-12:
        raise RuntimeError(f"Stored T recomputation mismatch: {stored_max_diff:.3e}")

    gs_to = build_group_summary(m_to)
    gs_t = build_group_summary(m_t)
    gs = gs_to.merge(gs_t, on="experiment", suffixes=("_to", "_t"))
    gs["diff_f1_best_variant"] = gs["f1_best_variant_to"] - gs["f1_best_variant_t"]
    gs["diff_delta_vs_best_baseline"] = gs["delta_vs_best_baseline_to"] - gs["delta_vs_best_baseline_t"]
    gs["status"] = np.where(gs["verdict_to"] == gs["verdict_t"], "SAME", "CHANGED")

    vc = build_variant_comparison(m_to, df_to, m_t, df_t)

    os.makedirs(a.out, exist_ok=True)
    df_to.to_csv(os.path.join(a.out, "all_results.csv"), index=False)
    cmp_to.to_csv(os.path.join(a.out, "comparison.csv"), index=False)
    gs.to_csv(os.path.join(a.out, "group_summary.csv"), index=False)
    vc.to_csv(os.path.join(a.out, "variant_comparison.csv"), index=False)
    write_summary_md(os.path.join(a.out, "summary.md"), cmp_to)

    # Unclipped audit per (model, q, n_feat, seed)
    u_nf = df_to.groupby(["model", "q", "n_feat", "seed"], as_index=False).first()
    unclipped = {
        "n_units": 60,
        "n_unit_nf_slices": int(len(u_nf)),
        "slices_with_test_rows_outside_range": int((u_nf["test_rows_outside_range"] > 0).sum()),
        "total_test_rows_outside_range": int(u_nf["test_rows_outside_range"].sum()),
        "max_abs_test_angle": float(u_nf["max_abs_test_angle"].max()),
        "max_abs_train_angle": float(u_nf["max_abs_train_angle"].max()),
    }

    any_ahead_to = int(gs["cells_ahead_rbf_holm6_one_to"].sum() + gs["cells_ahead_rbf_holm6_two_to"].sum())
    n_group_changed = int((gs["status"] == "CHANGED").sum())
    exp_verdict = "SAME" if (any_ahead_to == 0 and n_group_changed == 0) else "CHANGED"
    changed_cells = vc[vc["status"] == "CHANGED"]

    decision = {
        "gap_id": "GAP-10b",
        "experiment": "2026-11_method_reopen_dead_ends_train_only",
        "role": "post_hoc_unclipped_train_only_minmax_refit",
        "experiment_verdict": exp_verdict,
        "n_groups": 5,
        "n_group_verdicts_changed": n_group_changed,
        "cells_ahead_rbf_holm6_one_to": int(gs["cells_ahead_rbf_holm6_one_to"].sum()),
        "cells_ahead_rbf_holm6_two_to": int(gs["cells_ahead_rbf_holm6_two_to"].sum()),
        "groups": gs.to_dict(orient="records"),
        "n_comparison_rows": int(len(vc)),
        "n_cell_verdict_same": int((vc["status"] == "SAME").sum()),
        "n_cell_verdict_changed": int(len(changed_cells)),
        "changed_cells": changed_cells[
            ["model", "q", "variant", "experiment", "to_d_rbf", "t_d_rbf",
             "to_p_holm6_rbf_two", "t_p_holm6_rbf_two", "to_verdict_rbf_holm6", "t_verdict_rbf_holm6"]
        ].to_dict(orient="records"),
        "stored_t_recompute_max_diff": stored_max_diff,
        "unclipped_audit": unclipped,
    }
    with open(os.path.join(a.out, "decision.json"), "w", encoding="utf-8") as fh:
        json.dump(decision, fh, indent=2)
    print(
        f"GAP-10b aggregate done: experiment_verdict={exp_verdict} group_changed={n_group_changed}/5 "
        f"cell_changed={len(changed_cells)}/{len(vc)} max_abs_test={unclipped['max_abs_test_angle']:.6f}"
    )


if __name__ == "__main__":
    main()
