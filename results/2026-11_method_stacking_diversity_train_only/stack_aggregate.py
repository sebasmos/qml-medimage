#!/usr/bin/env python
"""
stack_aggregate.py -- Aggregate GAP-10c (results/2026-11_method_stacking_diversity_train_only).
Produces all_results.csv, diversity.csv, comparison.csv, summary.md,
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
STORED_DIR = os.path.join(REPO, "results", "2026-11_method_stacking_diversity")

BASES = ["qsvm_b1", "qsvm_b025", "svm_linear", "svm_rbf", "logreg", "svm_rbf4"]
STACKS = {
    "stack_cl": ["svm_linear", "svm_rbf", "logreg"],
    "stack_q1": ["svm_linear", "svm_rbf", "logreg", "qsvm_b1"],
    "stack_q025": ["svm_linear", "svm_rbf", "logreg", "qsvm_b025"],
    "stack_rbf4": ["svm_linear", "svm_rbf", "logreg", "svm_rbf4"],
}
CONTRASTS = [("stack_q1", "stack_cl"), ("stack_q025", "stack_cl"), ("stack_rbf4", "stack_cl")]
DIV_PAIRS = [
    ("qsvm_b1", "svm_rbf"), ("qsvm_b1", "svm_linear"),
    ("qsvm_b025", "svm_rbf"), ("qsvm_b025", "svm_linear"),
    ("svm_rbf4", "svm_rbf"), ("svm_rbf4", "svm_linear"),
]
DIV_METRICS = ["pearson_scores", "pearson_errors", "kappa", "disagreement", "double_fault"]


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
    return {
        "wins": w, "ties": t_, "losses": l,
        "delta_mean": float(obs),
        "delta_std": float(np.std(d, ddof=1)) if n > 1 else float("nan"),
        "ci_low_95": float(np.percentile(boot, 2.5)),
        "ci_high_95": float(np.percentile(boot, 97.5)),
        "p_value": float(np.mean(boot <= 0)),
        "p_signflip_one_sided": float(np.mean(null >= obs - 1e-12)),
        "p_signflip_two_sided": float(np.mean(np.abs(null) >= abs(obs) - 1e-12)),
    }


def load_parts(parts_dir, expected_each):
    res_files = sorted(glob.glob(os.path.join(parts_dir, "res_*.csv")))
    div_files = sorted(glob.glob(os.path.join(parts_dir, "div_*.csv")))
    if len(res_files) != expected_each or len(div_files) != expected_each:
        raise RuntimeError(
            f"Expected {expected_each} res and div files in {parts_dir}, got {len(res_files)} and {len(div_files)}"
        )
    res = pd.concat([pd.read_csv(f) for f in res_files], ignore_index=True)
    div = pd.concat([pd.read_csv(f) for f in div_files], ignore_index=True)
    div["pair"] = div.a + "|" + div.b
    return res, div


def dpair(g, x, y):
    return g[((g.a == x) & (g.b == y)) | ((g.a == y) & (g.b == x))].set_index("seed")


def build_comparison(res, div):
    comp = []
    for (m, q), g in res.groupby(["model", "q"]):
        for metric in ["test_f1", "test_auc"]:
            piv = g.pivot(index="seed", columns="method", values=metric).sort_index()
            for a, b in CONTRASTS:
                s = paired_summary(piv[a].to_numpy(), piv[b].to_numpy())
                comp.append({
                    "model": m, "q": int(q), "kind": "stack", "metric": metric, "a": a, "b": b,
                    "n_seeds": len(piv), "a_mean": float(piv[a].mean()), "b_mean": float(piv[b].mean()), **s,
                })
    for (m, q), g in div.groupby(["model", "q"]):
        ref = dpair(g, "svm_rbf", "svm_linear").sort_index()
        for x, y in DIV_PAIRS:
            cur = dpair(g, x, y)
            for metric in DIV_METRICS:
                a_v = cur[metric].reindex(ref.index).to_numpy()
                b_v = ref[metric].to_numpy()
                ok = ~(np.isnan(a_v) | np.isnan(b_v))
                if ok.sum() < 3:
                    continue
                s = paired_summary(a_v[ok], b_v[ok])
                comp.append({
                    "model": m, "q": int(q), "kind": "diversity", "metric": metric,
                    "a": f"{x}|{y}", "b": "svm_rbf|svm_linear",
                    "n_seeds": int(ok.sum()), "a_mean": float(a_v[ok].mean()), "b_mean": float(b_v[ok].mean()), **s,
                })
    return pd.DataFrame(comp)


def classify_verdict(delta, p_two):
    if p_two < 0.05:
        return "ahead" if delta > 0 else "behind"
    return "not separated"


def build_variant_comparison(comp_to, res_to, div_to, comp_t, res_t, div_t):
    key = ["model", "q", "kind", "metric", "a", "b"]
    t_idx = comp_t.set_index(key)
    rows = []
    for r in comp_to.itertuples(index=False):
        rt = t_idx.loc[(r.model, r.q, r.kind, r.metric, r.a, r.b)]
        if r.kind == "stack":
            g_to = res_to[(res_to.model == r.model) & (res_to.q == r.q)].pivot(index="seed", columns="method", values=r.metric).sort_index()
            g_t = res_t[(res_t.model == r.model) & (res_t.q == r.q)].pivot(index="seed", columns="method", values=r.metric).sort_index()
            d_to_s = (g_to[r.a] - g_to[r.b]).to_numpy(float)
            d_t_s = (g_t[r.a] - g_t[r.b]).to_numpy(float)
        else:
            x, y = r.a.split("|")
            g_to = div_to[(div_to.model == r.model) & (div_to.q == r.q)]
            g_t = div_t[(div_t.model == r.model) & (div_t.q == r.q)]
            ref_to = dpair(g_to, "svm_rbf", "svm_linear").sort_index()
            cur_to = dpair(g_to, x, y).reindex(ref_to.index)
            ref_t = dpair(g_t, "svm_rbf", "svm_linear").sort_index()
            cur_t = dpair(g_t, x, y).reindex(ref_t.index)
            d_to_s = (cur_to[r.metric] - ref_to[r.metric]).to_numpy(float)
            d_t_s = (cur_t[r.metric] - ref_t[r.metric]).to_numpy(float)
        ok = ~(np.isnan(d_to_s) | np.isnan(d_t_s))
        diff_s = d_to_s[ok] - d_t_s[ok]
        v_to = classify_verdict(float(r.delta_mean), float(r.p_signflip_two_sided))
        v_t = classify_verdict(float(rt["delta_mean"]), float(rt["p_signflip_two_sided"]))
        rows.append({
            "model": r.model, "q": int(r.q), "kind": r.kind, "metric": r.metric, "a": r.a, "b": r.b,
            "n_seeds": int(r.n_seeds),
            "to_a_mean": float(r.a_mean), "t_a_mean": float(rt["a_mean"]),
            "to_b_mean": float(r.b_mean), "t_b_mean": float(rt["b_mean"]),
            "to_delta": float(r.delta_mean), "t_delta": float(rt["delta_mean"]),
            "diff_delta_to_minus_t": float(r.delta_mean - float(rt["delta_mean"])),
            "to_seed_delta_min": float(np.nanmin(d_to_s)), "to_seed_delta_max": float(np.nanmax(d_to_s)),
            "seed_diff_delta_min": float(diff_s.min()) if len(diff_s) else float("nan"),
            "seed_diff_delta_max": float(diff_s.max()) if len(diff_s) else float("nan"),
            "to_p_signflip_two_sided": float(r.p_signflip_two_sided),
            "t_p_signflip_two_sided": float(rt["p_signflip_two_sided"]),
            "to_verdict": v_to, "t_verdict": v_t,
            "status": "SAME" if v_to == v_t else "CHANGED",
        })
    return pd.DataFrame(rows)


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def md_table(cols, rows):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def write_summary_md(out_path, res, div, comp):
    L = [
        "# 2026-11_method_stacking_diversity_train_only: summary (post hoc, unclipped train-only MinMax)",
        "",
        f"{len(res)} result rows, {res.groupby(['model', 'q']).ngroups} cells, seeds {sorted(int(s) for s in res.seed.unique())}. "
        "Test split, positive = Private, all means over seeds; p = two-sided exact sign-flip (nominal, no multiplicity correction).",
        "",
    ]
    cm = res.groupby(["model", "q", "method"]).agg(
        f1=("test_f1", "mean"), sd=("test_f1", lambda s: s.std(ddof=1)), auc=("test_auc", "mean")
    ).reset_index()
    L += ["## Mean test F1 (AUC) per cell: base models and stacks", ""]
    meths = BASES + list(STACKS)
    rows = []
    for (m, q), g in cm.groupby(["model", "q"]):
        g = g.set_index("method")
        rows.append([m, str(q)] + [f"{g.loc[x, 'f1']:.3f} ({g.loc[x, 'auc']:.3f})" for x in meths])
    L += [md_table(["encoder", "q"] + meths, rows), ""]
    L += ["## Stacking contrasts (paired over seeds)", ""]
    st = comp[comp.kind == "stack"]
    for metric in ["test_f1", "test_auc"]:
        L += [f"### {metric}", ""]
        rows = []
        for r in st[st.metric == metric].itertuples():
            rows.append([
                r.model, str(r.q), r.a, f"{r.a_mean:.4f}", f"{r.b_mean:.4f}",
                f"{r.delta_mean:+.4f} [{r.ci_low_95:+.4f}, {r.ci_high_95:+.4f}]",
                f"{r.wins}/{r.ties}/{r.losses}", fmt_p(r.p_signflip_two_sided),
            ])
        L += [md_table(["encoder", "q", "stack vs stack_cl", "stack", "stack_cl", "delta [95% CI]", "W/T/L", "p"], rows), ""]
        for a, _ in CONTRASTS:
            s = st[(st.metric == metric) & (st.a == a)]
            n_pos = int(((s.p_signflip_two_sided < 0.05) & (s.delta_mean > 0)).sum())
            n_neg = int(((s.p_signflip_two_sided < 0.05) & (s.delta_mean < 0)).sum())
            L += [f"- {a} vs stack_cl, {metric}: better at p<0.05 in {n_pos} / {len(s)} cells, worse in {n_neg}; mean delta {s.delta_mean.mean():+.4f}"]
        L += [""]
    L += ["## Diversity: mean over seeds per cell (test split)", ""]
    pairs = [
        "qsvm_b1|svm_rbf", "qsvm_b1|svm_linear", "qsvm_b025|svm_rbf", "qsvm_b025|svm_linear",
        "svm_rbf|svm_rbf4", "svm_linear|svm_rbf", "svm_linear|logreg", "svm_rbf|logreg",
        "qsvm_b1|logreg", "qsvm_b1|qsvm_b025",
    ]
    for metric in DIV_METRICS:
        L += [f"### {metric}", ""]
        gm = div.groupby(["model", "q", "pair"])[metric].mean()
        rows = []
        for m, q in sorted(set(zip(div.model, div.q))):
            rows.append([m, str(q)] + [f"{gm.get((m, q, p), np.nan):.3f}" for p in pairs])
        L += [md_table(["encoder", "q"] + [p.replace("|", " vs ") for p in pairs], rows), ""]
        dc = comp[(comp.kind == "diversity") & (comp.metric == metric)]
        for x in [f"{a}|{b}" for a, b in DIV_PAIRS]:
            s = dc[dc.a == x]
            n_p = int(((s.p_signflip_two_sided < 0.05) & (s.delta_mean > 0)).sum())
            n_n = int(((s.p_signflip_two_sided < 0.05) & (s.delta_mean < 0)).sum())
            L += [f"- {x} minus rbf|linear: mean delta over cells {s.delta_mean.mean():+.4f}; cells p<0.05 with delta>0: {n_p}, delta<0: {n_n} of {len(s)}"]
        L += [""]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--stored", default=STORED_DIR)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    res_to, div_to = load_parts(a.parts, 80)
    res_t, div_t = load_parts(os.path.join(a.stored, "parts"), 8)
    comp_t_disk = pd.read_csv(os.path.join(a.stored, "comparison.csv"))

    comp_to = build_comparison(res_to, div_to)
    comp_t = build_comparison(res_t, div_t)

    key = ["model", "q", "kind", "metric", "a", "b"]
    chk_t = comp_t.merge(comp_t_disk, on=key, suffixes=("_re", "_disk"))
    num_cols = ["a_mean", "b_mean", "delta_mean", "p_signflip_one_sided", "p_signflip_two_sided"]
    stored_max_diff = max(float(np.max(np.abs(chk_t[f"{c}_re"] - chk_t[f"{c}_disk"]))) for c in num_cols)
    if stored_max_diff > 1e-12:
        raise RuntimeError(f"Stored T recomputation mismatch: {stored_max_diff:.3e}")

    vc = build_variant_comparison(comp_to, res_to, div_to, comp_t, res_t, div_t)

    os.makedirs(a.out, exist_ok=True)
    res_to.to_csv(os.path.join(a.out, "all_results.csv"), index=False)
    div_to.to_csv(os.path.join(a.out, "diversity.csv"), index=False)
    comp_to.to_csv(os.path.join(a.out, "comparison.csv"), index=False)
    vc.to_csv(os.path.join(a.out, "variant_comparison.csv"), index=False)
    write_summary_md(os.path.join(a.out, "summary.md"), res_to, div_to, comp_to)

    # Stack summaries
    st_to = comp_to[comp_to.kind == "stack"]
    st_t = comp_t[comp_t.kind == "stack"]
    stack_summary = []
    q_gains = 0
    for metric in ["test_f1", "test_auc"]:
        for s_name, _ in CONTRASTS:
            sub_to = st_to[(st_to.metric == metric) & (st_to.a == s_name)]
            sub_t = st_t[(st_t.metric == metric) & (st_t.a == s_name)]
            w_to = int(((sub_to.delta_mean > 0) & (sub_to.p_signflip_two_sided < 0.05)).sum())
            l_to = int(((sub_to.delta_mean < 0) & (sub_to.p_signflip_two_sided < 0.05)).sum())
            w_t = int(((sub_t.delta_mean > 0) & (sub_t.p_signflip_two_sided < 0.05)).sum())
            l_t = int(((sub_t.delta_mean < 0) & (sub_t.p_signflip_two_sided < 0.05)).sum())
            if s_name in ("stack_q1", "stack_q025"):
                q_gains += w_to
            stack_summary.append({
                "metric": metric, "stack": s_name,
                "to_mean": float(sub_to.a_mean.mean()), "t_mean": float(sub_t.a_mean.mean()),
                "to_mean_delta_vs_stack_cl": float(sub_to.delta_mean.mean()),
                "t_mean_delta_vs_stack_cl": float(sub_t.delta_mean.mean()),
                "to_wins_of_8": w_to, "to_losses_of_8": l_to,
                "t_wins_of_8": w_t, "t_losses_of_8": l_t,
                "to_verdict": "ahead" if w_to > 0 else "tie (vs stack)",
                "t_verdict": "ahead" if w_t > 0 else "tie (vs stack)",
                "status": "SAME" if (w_to == 0) == (w_t == 0) else "CHANGED",
            })

    exp_verdict = "SAME" if q_gains == 0 else "CHANGED"
    vc_stack = vc[vc.kind == "stack"]
    vc_div = vc[vc.kind == "diversity"]
    units = res_to.groupby(["model", "q", "seed"], as_index=False).first()
    unclipped = {
        "n_units": int(len(units)),
        "units_with_test_rows_outside_range": int((units["test_rows_outside_range"] > 0).sum()),
        "total_test_rows_outside_range": int(units["test_rows_outside_range"].sum()),
        "max_abs_test_angle": float(units["max_abs_test_angle"].max()),
        "max_abs_train_angle": float(units["max_abs_train_angle"].max()),
    }

    base_means_to = res_to.groupby("method")["test_f1"].mean().to_dict()
    base_means_t = res_t.groupby("method")["test_f1"].mean().to_dict()

    decision = {
        "gap_id": "GAP-10c",
        "experiment": "2026-11_method_stacking_diversity_train_only",
        "role": "post_hoc_unclipped_train_only_minmax_refit",
        "experiment_verdict": exp_verdict,
        "q_stack_significant_gains_to": int(q_gains),
        "stack_summary": stack_summary,
        "mean_test_f1_by_method_to": {k: float(v) for k, v in base_means_to.items()},
        "mean_test_f1_by_method_t": {k: float(v) for k, v in base_means_t.items()},
        "n_stack_contrasts": int(len(vc_stack)),
        "n_stack_contrast_changed": int((vc_stack["status"] == "CHANGED").sum()),
        "changed_stack_contrasts": vc_stack[vc_stack["status"] == "CHANGED"][
            ["model", "q", "metric", "a", "b", "to_delta", "t_delta",
             "to_p_signflip_two_sided", "t_p_signflip_two_sided", "to_verdict", "t_verdict"]
        ].to_dict(orient="records"),
        "n_diversity_contrasts": int(len(vc_div)),
        "n_diversity_contrast_changed": int((vc_div["status"] == "CHANGED").sum()),
        "stored_t_recompute_max_diff": stored_max_diff,
        "unclipped_audit": unclipped,
    }
    with open(os.path.join(a.out, "decision.json"), "w", encoding="utf-8") as fh:
        json.dump(decision, fh, indent=2)
    print(
        f"GAP-10c aggregate done: experiment_verdict={exp_verdict} q_gains={q_gains} "
        f"stack_changed={decision['n_stack_contrast_changed']}/48 div_changed={decision['n_diversity_contrast_changed']}/240"
    )


if __name__ == "__main__":
    main()
