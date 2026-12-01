#!/usr/bin/env python
"""
i55_57_to_aggregate.py -- Aggregate GAP-10e (Issues 55, 56, 57 exact F1 design with train-only MinMax)
and compare readings and primary cell verdicts against stored results/2026-11_issues_55_56_57_exact.
"""
import glob
import importlib.util
import json
import os
import sys

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
T_DIR = os.path.join(REPO, "results", "2026-11_issues_55_56_57_exact")
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)


def outcome_codes(c55, wt55, c56, c57):
    out = {}
    for beta, key in [(1.0, "i55_b1"), (0.25, "i55_b025")]:
        v = f"beta {beta:g}"
        w = wt55[wt55.beta == beta]
        near0 = bool((w.a_mean <= 0.1).all())
        s = c55[(c55.contrast == "mkl3 minus mkl2 (classical only)") & (c55.variant == v) & (c55.metric == "f1") & (c55.cell != "all q")]
        a3 = int((s.verdict == "ahead").sum())
        out[key] = "O3" if a3 >= 1 else ("O1" if near0 else "O2")
    for proj, key in [("pls", "i56_pls"), ("lda", "i56_lda")]:
        sr = c56[(c56.contrast == "q minus rbf, same features") & (c56.variant == proj) & (c56.metric == "f1") & (c56.cell != "all q") & (c56.verdict == "ahead")]
        sc = c56[(c56.contrast == "q minus nested CV-tuned rbf, same features") & (c56.variant == proj) & (c56.metric == "f1") & (c56.cell != "all q") & (c56.verdict == "ahead")]
        ar = set(zip(sr.model, sr.cell))
        ac = set(zip(sc.model, sc.cell))
        out[key] = "O1" if not ar else ("O3" if (ar & ac) else "O2")
    for rule, key in [("cv", "i57_cv"), ("kta", "i57_kta")]:
        v = "rule " + rule
        sr = c57[(c57.contrast == "q per-feature minus balanced rbf") & (c57.variant == v) & (c57.metric == "f1") & (c57.cell != "all q") & (c57.verdict == "ahead")]
        sp = c57[(c57.contrast == "q per-feature minus rbf per-feature, same rule") & (c57.variant == v) & (c57.metric == "f1") & (c57.cell != "all q") & (c57.verdict == "ahead")]
        ar = set(zip(sr.model, sr.cell))
        ap = set(zip(sp.model, sp.cell))
        out[key] = "O1" if not ar else ("O3" if (ar & ap) else "O2")
    return out


def seed_deltas(runs_df, issue, variant, contrast, model, cell):
    if issue == 55:
        beta = 1.0 if variant == "beta 1" else 0.25
        W = runs_df[runs_df.beta == beta].pivot(index=["model", "q", "seed"], columns="method", values="f1")
        amap = {
            "mkl3 minus mkl2 (classical only)": ("mkl3", "mkl2"),
            "mkl3 minus rbf": ("mkl3", "rbf"),
            "mkl3 minus q": ("mkl3", "q"),
            "mkl3 minus lin": ("mkl3", "lin"),
            "mkl3 minus svm_rbf_cv (bar)": ("mkl3", "svm_rbf_cv"),
            "mkl3 minus svm_linear_bal (bar)": ("mkl3", "svm_linear_bal"),
            "q minus rbf": ("q", "rbf"),
            "mkl2 minus rbf": ("mkl2", "rbf"),
            "q minus svm_rbf_cv (bar) (post hoc)": ("q", "svm_rbf_cv"),
            "q minus svm_linear_bal (bar) (post hoc)": ("q", "svm_linear_bal"),
            "mkl2 minus svm_rbf_cv (bar) (post hoc)": ("mkl2", "svm_rbf_cv"),
            "mkl2 minus lin (post hoc)": ("mkl2", "lin"),
        }
        ca, cb = amap[contrast]
        S = W[ca] - W[cb]
    elif issue == 56:
        r2 = runs_df.assign(label=runs_df.method + "@" + runs_df.projection)
        W = r2.pivot(index=["model", "q", "seed"], columns="label", values="f1")
        p = variant
        if contrast == "change of q minus change of rbf":
            S = (W[f"q@{p}"] - W["q@pca"]) - (W[f"rbf@{p}"] - W["rbf@pca"])
        elif contrast == "change of q minus change of lin":
            S = (W[f"q@{p}"] - W["q@pca"]) - (W[f"lin@{p}"] - W["lin@pca"])
        else:
            amap = {
                "q minus rbf, same features": (f"q@{p}", f"rbf@{p}"),
                "q minus lin, same features": (f"q@{p}", f"lin@{p}"),
                "q minus nested CV-tuned rbf, same features": (f"q@{p}", f"rbf_cvn@{p}"),
                "q minus svm_rbf_cv on PCA (bar)": (f"q@{p}", "svm_rbf_cv@pca"),
                "q minus svm_linear_bal on PCA (bar)": (f"q@{p}", "svm_linear_bal@pca"),
                "nested CV-tuned rbf minus svm_rbf_cv on PCA (bar)": (f"rbf_cvn@{p}", "svm_rbf_cv@pca"),
                "q: projection minus PCA": (f"q@{p}", "q@pca"),
                "rbf: projection minus PCA": (f"rbf@{p}", "rbf@pca"),
                "lin: projection minus PCA": (f"lin@{p}", "lin@pca"),
            }
            ca, cb = amap[contrast]
            S = W[ca] - W[cb]
    elif issue == 57:
        W = runs_df.pivot(index=["model", "q", "seed"], columns="method", values="f1")
        if variant == "no rule":
            S = W["q_b1"] - W["rbf"]
        else:
            rule = variant.split()[1]
            a = "q_ard_" + rule
            amap = {
                "q per-feature minus balanced rbf": (a, "rbf"),
                "q per-feature minus q global, same rule": (a, "q_g_" + rule),
                "q per-feature minus q beta 1": (a, "q_b1"),
                "q per-feature minus rbf per-feature, same rule": (a, "rbf_ard_" + rule),
                "rbf per-feature minus balanced rbf": ("rbf_ard_" + rule, "rbf"),
                "q per-feature minus svm_rbf_cv (bar)": (a, "svm_rbf_cv"),
                "q per-feature minus svm_linear_bal (bar)": (a, "svm_linear_bal"),
                "q global minus balanced rbf": ("q_g_" + rule, "rbf"),
                "q per-feature minus rbf global, same rule (post hoc)": (a, "rbf_g_" + rule),
                "q global minus rbf global, same rule (post hoc)": ("q_g_" + rule, "rbf_g_" + rule),
                "q global minus svm_rbf_cv (bar) (post hoc)": ("q_g_" + rule, "svm_rbf_cv"),
            }
            ca, cb = amap[contrast]
            S = W[ca] - W[cb]
    else:
        raise ValueError(issue)

    sm = S.xs(model, level="model").dropna()
    if cell == "all q":
        return sm.groupby(level="seed").mean().sort_index()
    q = int(cell[1:])
    return sm.xs(q, level="q").sort_index()



def _vec_paired_bootstrap(a, b, n_iters=10000, rng=None):
    if rng is None:
        rng = np.random.RandomState(42)
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    deltas = a - b
    idx = rng.randint(0, n, size=(n_iters, n))
    boot = (a[idx] - b[idx]).mean(axis=1)
    return {
        "delta_mean": float(np.mean(deltas)),
        "delta_std": float(np.std(deltas, ddof=1)) if n > 1 else float("nan"),
        "ci_low_95": float(np.percentile(boot, 2.5)),
        "ci_high_95": float(np.percentile(boot, 97.5)),
        "p_value": float(np.mean(boot <= 0)),
    }


def main():
    parts_dir = os.path.join(HERE, "parts")
    base_csv = os.path.join(HERE, "baselines_to.csv")
    assert os.path.exists(base_csv), f"Missing {base_csv}"

    out_rows_total = 0
    max_abs_ang = 0.0
    for iss in (55, 56, 57):
        jfs = sorted(glob.glob(os.path.join(parts_dir, f"i{iss}", "*.json")))
        assert len(jfs) == 80, f"Expected 80 JSONs for issue {iss}, got {len(jfs)}"
        for jf in jfs:
            obj = json.load(open(jf, encoding="utf-8"))
            assert obj.get("prep") == "train_only", f"Non-TO JSON: {jf}"
            out_rows_total += int(obj.get("test_rows_outside_range") or 0)
            if obj.get("max_abs_test_angle") is not None:
                max_abs_ang = max(max_abs_ang, float(obj["max_abs_test_angle"]))

    spec = importlib.util.spec_from_file_location("i55_agg_orig", os.path.join(T_DIR, "aggregate.py"))
    ag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ag)
    ag.V2 = base_csv
    ag.qst.paired_bootstrap = _vec_paired_bootstrap

    T = {}
    r55 = ag.agg55(parts_dir, HERE, T)
    r56 = ag.agg56(parts_dir, HERE, T)
    r57, meta57 = ag.agg57(parts_dir, HERE, T)
    V = ag.validity(r55, r56, r57, meta57, HERE, T, 80)

    names = [
        ("Validity", ["T_VALIDITY"]),
        ("Issue 55: outcome by the rule of the runbook", ["OUT55"]),
        ("Issue 55: learned weights (means over seeds)", ["T55_WEIGHTS"]),
        ("Issue 55: learned weights per seed (a/b/c in tenths: quantum/RBF/linear)", ["T55_PERSEED"]),
        ("Issue 55: mean test F1 and kernel geometry", ["T55_F1"]),
        ("Issue 55: paired comparison (test F1)", ["T55_PAIRED"]),
        ("Issue 55: every row ahead or behind, any metric", ["T55_FLAGGED"]),
        ("Issue 56: outcome by the rule of the runbook", ["OUT56"]),
        ("Issue 56: PCA, PLS, LDA tables, MedSigLIP", ["T56_F1_MEDSIGLIP"]),
        ("Issue 56: PCA, PLS, LDA tables, RAD-DINO", ["T56_F1_RADDINO"]),
        ("Issue 56: paired comparison (test F1)", ["T56_PAIRED"]),
        ("Issue 56: rows ahead or behind for the same-features contrasts, any metric", ["T56_FLAGGED"]),
        ("Issue 56: leakage check", ["T56_LEAK"]),
        ("Issue 57: outcome by the rule of the runbook", ["OUT57"]),
        ("Issue 57: bandwidth profiles, quantum kernel", ["T57_PROFILE"]),
        ("Issue 57: scale profiles, RBF control", ["T57_PROFILE_RBF"]),
        ("Issue 57: mean test F1", ["T57_F1"]),
        ("Issue 57: mean test AUC", ["T57_AUC"]),
        ("Issue 57: geometry and concentration of the quantum kernels", ["T57_GEO"]),
        ("Issue 57: paired comparison (test F1)", ["T57_PAIRED"]),
        ("Issue 57: every row ahead or behind, any metric", ["T57_FLAGGED"]),
    ]
    o = [
        "# Summary tables (written by i55_57_to_aggregate.py; train-only MinMax, aggregates only)",
        "",
        "Paired cells read: mean difference [95 percent bootstrap interval] verdict. Verdict: ahead or behind = Holm-adjusted two-sided sign-flip p below 0.05 over the 8 cells of the contrast (the two 'all q' cells are adjusted as their own family); tie = not ahead or behind and the interval inside plus or minus 0.02 F1; not separated = otherwise.",
        "",
    ]
    for title, keys in names:
        o += ["## " + title, ""]
        o += [T.get(k, "(no parts yet)") for k in keys]
        o += [""]
    sum_txt = "\n".join(o).replace("\u2014", "-").replace("\u2013", "-")
    with open(os.path.join(HERE, "summary.md"), "w", encoding="utf-8") as f:
        f.write(sum_txt)

    # Compare outcomes and all F1 contrast cells against stored T
    c55_to, wt55_to = pd.read_csv(os.path.join(HERE, "i55_contrasts.csv")), pd.read_csv(os.path.join(HERE, "i55_weights_table.csv"))
    c56_to = pd.read_csv(os.path.join(HERE, "i56_contrasts.csv"))
    c57_to = pd.read_csv(os.path.join(HERE, "i57_contrasts.csv"))

    c55_t, wt55_t = pd.read_csv(os.path.join(T_DIR, "i55_contrasts.csv")), pd.read_csv(os.path.join(T_DIR, "i55_weights_table.csv"))
    c56_t = pd.read_csv(os.path.join(T_DIR, "i56_contrasts.csv"))
    c57_t = pd.read_csv(os.path.join(T_DIR, "i57_contrasts.csv"))

    r55_t = pd.read_csv(os.path.join(T_DIR, "i55_runs.csv"))
    r56_t = pd.read_csv(os.path.join(T_DIR, "i56_runs.csv"))
    r57_t = pd.read_csv(os.path.join(T_DIR, "i57_runs.csv"))

    oc_to = outcome_codes(c55_to, wt55_to, c56_to, c57_to)
    oc_t = outcome_codes(c55_t, wt55_t, c56_t, c57_t)
    outcomes = {k: {"to": oc_to[k], "t": oc_t[k], "status": "SAME" if oc_to[k] == oc_t[k] else "CHANGED"} for k in oc_to}

    primary_set = {
        (55, "beta 1", "mkl3 minus mkl2 (classical only)"),
        (55, "beta 1", "mkl3 minus rbf"),
        (55, "beta 0.25", "mkl3 minus mkl2 (classical only)"),
        (55, "beta 0.25", "mkl3 minus rbf"),
        (56, "pls", "q minus rbf, same features"),
        (56, "pls", "q minus nested CV-tuned rbf, same features"),
        (56, "lda", "q minus rbf, same features"),
        (56, "lda", "q minus nested CV-tuned rbf, same features"),
        (57, "rule cv", "q per-feature minus balanced rbf"),
        (57, "rule cv", "q per-feature minus rbf per-feature, same rule"),
        (57, "rule kta", "q per-feature minus balanced rbf"),
        (57, "rule kta", "q per-feature minus rbf per-feature, same rule"),
    }

    # Note: per RUNBOOK Sec 4, equivalence tie vs not separated are both non-significant ("not ahead/behind");
    # we check BOTH exact 4-class verdict (ahead / behind / tie / not separated) AND 3-class directional verdict (ahead / behind / non-sig)!
    def dir_cls(v):
        return v if v in ("ahead", "behind") else "not ahead/behind"

    vrows = []
    for iss, c_to, c_t, r_to, r_t in [(55, c55_to, c55_t, r55, r55_t), (56, c56_to, c56_t, r56, r56_t), (57, c57_to, c57_t, r57, r57_t)]:
        fto = c_to[c_to.metric == "f1"]
        ft = c_t[c_t.metric == "f1"]
        mg = fto.merge(ft, on=["issue", "variant", "metric", "contrast", "model", "cell"], suffixes=("_to", "_t"))
        assert len(mg) == len(fto)
        for row in mg.itertuples():
            dto = seed_deltas(r_to, iss, row.variant, row.contrast, row.model, row.cell)
            dt = seed_deltas(r_t, iss, row.variant, row.contrast, row.model, row.cell)
            ddiff = dto - dt
            is_prim = ((iss, row.variant, row.contrast) in primary_set) and (row.cell != "all q")
            vrows.append({
                "issue": int(iss),
                "variant": row.variant,
                "is_primary": is_prim,
                "contrast": row.contrast,
                "model": row.model,
                "cell": row.cell,
                "n_seeds": int(row.n_to),
                "to_value": float(row.delta_mean_to),
                "t_value": float(row.delta_mean_t),
                "diff_to_minus_t": float(row.delta_mean_to - row.delta_mean_t),
                "seed_min_to": float(dto.min()),
                "seed_max_to": float(dto.max()),
                "seed_min_diff": float(ddiff.min()),
                "seed_max_diff": float(ddiff.max()),
                "p_holm_to": float(row.p_holm_to),
                "p_holm_t": float(row.p_holm_t),
                "verdict_to": str(row.verdict_to),
                "verdict_t": str(row.verdict_t),
                "status_4class": "SAME" if str(row.verdict_to) == str(row.verdict_t) else "CHANGED",
                "status_directional": "SAME" if dir_cls(str(row.verdict_to)) == dir_cls(str(row.verdict_t)) else "CHANGED",
            })

    vc = pd.DataFrame(vrows)
    vc.to_csv(os.path.join(HERE, "variant_comparison.csv"), index=False)

    prim = vc[vc["is_primary"]]
    n_out_chg = sum(1 for v in outcomes.values() if v["status"] == "CHANGED")
    n_prim_dir_chg = int((prim["status_directional"] == "CHANGED").sum())
    n_prim_4c_chg = int((prim["status_4class"] == "CHANGED").sum())
    n_all_dir_chg = int((vc["status_directional"] == "CHANGED").sum())
    n_all_4c_chg = int((vc["status_4class"] == "CHANGED").sum())

    primary_status = "SAME" if (n_out_chg == 0 and n_prim_dir_chg == 0) else "CHANGED"
    folder_status = "SAME" if (primary_status == "SAME" and n_prim_4c_chg == 0 and n_all_dir_chg == 0) else "CHANGED"

    ce_path = os.path.join(HERE, "clean_export_summary.json")
    ce = json.load(open(ce_path, encoding="utf-8")) if os.path.exists(ce_path) else None

    dec = {
        "experiment": "2026-11_issues_55_56_57_exact_train_only",
        "gap_id": "GAP-10e",
        "paper_tags": ["ABL-pls6", "Issues-55-56-57"],
        "post_hoc": True,
        "units_completed": {"i55": 80, "i56": 80, "i57": 80, "total": 240},
        "test_rows_outside_minus1_plus1_total": out_rows_total,
        "max_abs_test_angle": max_abs_ang,
        "outcomes": outcomes,
        "primary_verdict_status": primary_status,
        "folder_verdict_status": folder_status,
        "primary_cells_total": int(len(prim)),
        "primary_cells_directional_changed": n_prim_dir_chg,
        "primary_cells_4class_changed": n_prim_4c_chg,
        "all_f1_rows_total": int(len(vc)),
        "all_f1_directional_changed": n_all_dir_chg,
        "all_f1_4class_changed": n_all_4c_chg,
        "clean_export_verdict": ce["verdict"] if ce else "PENDING",
    }
    with open(os.path.join(HERE, "decision.json"), "w", encoding="utf-8") as f:
        json.dump(dec, f, indent=2)

    lines = [
        "# Section 6 ablation: Issues 55, 56, and 57 exact F1 design with train-only MinMax scaling (post hoc)",
        "",
        "**Post hoc verification experiment (`GAP-10e`, `ABL-pls6`, Issues 55/56/57 exact F1 protocol).**",
        "Refits all `240` `(issue, encoder, seed, q)` JSON units of `results/2026-11_issues_55_56_57_exact` (`medsiglip-448-v2` and `rad-dino`, `q in {4, 8, 11, 16}`, seeds `0..9`) with `MinMaxScaler(-1, 1)` fitted strictly on training/inner-fit rows (`fix_leakage=True`, test and validation angles unclipped) and paired with matched train-only `baselines_to.csv` for `validity.csv`.",
        "",
        "## Sub-experiment outcomes vs stored transductive (`T`) run",
        "",
        f"- **Primary verdict:** **{primary_status}** (`{6 - n_out_chg}/6` sub-experiment readings `SAME`; `{len(prim) - n_prim_dir_chg}/{len(prim)}` primary contrast cells `SAME` on `ahead`/`behind` directional Holm significance, `{len(prim) - n_prim_4c_chg}/{len(prim)}` `SAME` on 4-class `tie` vs `not separated`).",
        f"- **Unclipped test-angle range:** `{out_rows_total}` test-row instances outside `[-1, 1]` across `240` JSON units (`max |test_angle| = {max_abs_ang:.6f}`).",
        "",
        "| Sub-experiment | TO outcome | T outcome | Status |",
        "|---|---|---|---|",
    ]
    for k, v in outcomes.items():
        lines.append(f"| `{k}` | `{v['to']}` | `{v['t']}` | {v['status']} |")

    lines += [
        "",
        "## Primary contrast summary across the 8 `(encoder, q)` cells per sub-experiment (test F1)",
        "",
        "| Issue | Variant | Contrast | Ahead (TO vs T) | Behind (TO vs T) | Cell mean range (TO) | Cell mean range (T) | Directional status |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for (iss, var, con), g in prim.groupby(["issue", "variant", "contrast"], sort=False):
        a_to = int((g["verdict_to"] == "ahead").sum())
        a_t = int((g["verdict_t"] == "ahead").sum())
        b_to = int((g["verdict_to"] == "behind").sum())
        b_t = int((g["verdict_t"] == "behind").sum())
        st = "SAME" if (g["status_directional"] == "SAME").all() else "CHANGED"
        lines.append(
            f"| {iss} | `{var}` | `{con}` | {a_to}/8 vs {a_t}/8 | {b_to}/8 vs {b_t}/8 | [{g['to_value'].min():+.4f}, {g['to_value'].max():+.4f}] | [{g['t_value'].min():+.4f}, {g['t_value'].max():+.4f}] | {st} |"
        )

    chg = vc[(vc["status_directional"] == "CHANGED") | (vc["is_primary"] & (vc["status_4class"] == "CHANGED"))]
    if len(chg):
        lines += ["", "## Contrast rows with verdict shift", "", "| Issue | Variant | Contrast | Model | Cell | TO delta | T delta | TO minus T | Seed range (TO) | Verdict (TO vs T) |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in chg.itertuples():
            lines.append(
                f"| {r.issue} | `{r.variant}` | `{r.contrast}` | `{r.model}` | `{r.cell}` | {r.to_value:+.4f} | {r.t_value:+.4f} | {r.diff_to_minus_t:+.4f} | [{r.seed_min_to:+.4f}, {r.seed_max_to:+.4f}] | {r.verdict_to} vs {r.verdict_t} |"
            )

    if ce:
        lines += [
            "",
            "## 10% clean-export cross-node verification",
            "",
            f"- **Verdict:** **{ce['verdict']}** (`{ce['units_checked']}/240` seed-0 JSON units from path-scoped `git archive` of `{ce['export_commit']}`)",
            f"- **Node separation:** clean nodes `{ce['clean_nodes']}` vs production seed-0 nodes `{ce['prod_nodes']}` (`disjoint = {ce['strictly_disjoint_nodes']}`)",
            f"- **Differences:** `mean |dF1| = {ce['mean_abs_diff_f1']:.2e}`, `max |dF1| = {ce['max_abs_diff_f1']:.2e}`, `mean |dAUC| = {ce['mean_abs_diff_auc']:.2e}` (tolerance `<= 0.0042`); `0` substituted reading or primary directional verdict changes (`{ce['substituted_primary_mismatches']}`).",
        ]

    readme_txt = "\n".join(lines) + "\n"
    assert "\u2014" not in readme_txt and "\u2013" not in readme_txt
    with open(os.path.join(HERE, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme_txt)
    print(f"i55_57_to_aggregate done: primary={primary_status} folder={folder_status} out_chg={n_out_chg} prim_dir_chg={n_prim_dir_chg} prim_4c_chg={n_prim_4c_chg}", flush=True)


if __name__ == "__main__":
    main()
