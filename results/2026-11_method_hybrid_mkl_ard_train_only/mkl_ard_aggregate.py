#!/usr/bin/env python
"""
mkl_ard_aggregate.py -- Aggregate GAP-10f (L55 learned MKL weights + L57/L57b per-feature ARD
with train-only MinMax paired with matched TO parts_m22b, plus zero-compute L56c best_classical TO check).
"""
import glob
import json
import os
import sys

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
HK_DIR = os.path.join(REPO, "results", "2026-11_method_hybrid_kernels_pqk")
if HK_DIR not in sys.path:
    sys.path.insert(0, HK_DIR)

import aggregate_r4 as A  # noqa: E402
import aggregate_r4b as AB  # noqa: E402


def best_classical_table(parts_dir):
    classical = ["rbf_cv", "bar_cvsel", "rbf_scale", "linear", "lr", "lr_full", "gb", "rf"]
    reg = {"small(4,8,12)": [4, 8, 12], "q64": [64], "q128": [128]}
    out = {}
    for m in A.ENC:
        for rg, qs in reg.items():
            vals = {c: [] for c in classical}
            for q in qs:
                for s in range(20):
                    f = os.path.join(parts_dir, f"res_{m}_q{q}_insurance_none_n0_d0_s{s}.csv")
                    d = pd.read_csv(f)
                    for c in classical:
                        x = d[d.method == c]
                        if len(x):
                            v = x.auc_Ccv.iloc[0] if c == "rbf_cv" else x.auc.iloc[0]
                            vals[c].append(float(v))
            means = {c: float(np.mean(v)) for c, v in vals.items() if v}
            best_c = max(means, key=means.get)
            out[(m, rg)] = (means[best_c], best_c)
    return out


def compute_l56c_ceiling():
    bc_to = best_classical_table(os.path.join(HK_DIR, "parts_m22b"))
    bc_t = best_classical_table(os.path.join(HK_DIR, "parts_b"))
    reg = {"small(4,8,12)": [4, 8, 12], "q64": [64], "q128": [128]}
    arms = [
        ("rand", os.path.join(HK_DIR, "parts_l56c_rand")),
        ("pca", os.path.join(HK_DIR, "parts_l56c_pca")),
        ("pls", os.path.join(HK_DIR, "parts_l56b_fair")),
    ]
    rows = []
    for arm, pdir in arms:
        df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(pdir, "res_*.csv")))], ignore_index=True)
        for m in A.ENC:
            for rg, qs in reg.items():
                x = df[(df.model == m) & df.q.isin(qs)]
                pqk = float(x[x.method == "pqk_cv"]["auc_Ccv"].mean())
                rbf = float(x[x.method == "rbf_cv"]["auc_Ccv"].mean())
                fid = float(x[x.method == "fid_cv"]["auc_Ccv"].mean())
                qmax = max(pqk, fid)
                bto, mto = bc_to[(m, rg)]
                bt, mt = bc_t[(m, rg)]
                ex_to = bool(qmax > bto)
                ex_t = bool(qmax > bt)
                rows.append({
                    "arm": arm,
                    "model": m,
                    "regime": rg,
                    "pqk_cv": pqk,
                    "rbf_cv": rbf,
                    "fid_cv": fid,
                    "max_quantum_auc": qmax,
                    "best_classical_to": bto,
                    "best_classical_method_to": mto,
                    "best_classical_t": bt,
                    "best_classical_method_t": mt,
                    "quantum_minus_best_classical_to": qmax - bto,
                    "quantum_minus_best_classical_t": qmax - bt,
                    "quantum_exceeds_to": ex_to,
                    "quantum_exceeds_t": ex_t,
                    "status": "SAME" if ex_to == ex_t else "CHANGED",
                })
    out_df = pd.DataFrame(rows)
    out_df.to_csv(os.path.join(HERE, "l56c_best_classical_to.csv"), index=False)
    return out_df


def seed_series_map(B_df, l55_df, l57_df, l57b_df):
    out = {}
    # L55
    W55 = A.wide(B_df, l55_df)
    cells55 = {"small(4,8,12)": [4, 8, 12], "q64": [64]}
    con55 = {
        "HB_mkl minus C7t_mkl": A.diff("N:HB_alignf", "N:C7t_alignf"),
        "HB_mkl minus rbf_cv": A.diff("N:HB_alignf", "rbf_cv"),
        "H7_mkl minus C7_mkl": A.diff("N:H7_alignf", "N:C7_alignf"),
        "C7t_mkl minus rbf_cv": A.diff("N:C7t_alignf", "rbf_cv"),
        "HB_mkl minus HB_alignf(NNLS, parts_b)": A.diff("N:HB_alignf", "HB_alignf"),
    }
    for cn, fn in con55.items():
        S = fn(W55)
        for m in A.ENC:
            for cl, qs in cells55.items():
                out[("l55", cn, m, cl)] = A.cell_series(S, m, qs)

    # L57
    W57 = A.wide(B_df, l57_df)
    cells57 = {f"q{q}": [q] for q in (4, 8, 12)}
    con57 = {
        "fid_ard minus fid_cv": A.diff("A:fid_ard", "fid_cv"),
        "pqk_ard minus pqk_cv": A.diff("A:pqk_ard", "pqk_cv"),
        "rbf_ard minus rbf_cv": A.diff("A:rbf_ard", "rbf_cv"),
        "fid_ard minus rbf_ard": A.diff("A:fid_ard", "A:rbf_ard"),
        "pqk_ard minus rbf_ard": A.diff("A:pqk_ard", "A:rbf_ard"),
    }
    for cn, fn in con57.items():
        S = fn(W57)
        for m in A.ENC:
            for cl, qs in cells57.items():
                out[("l57", cn, m, cl)] = A.cell_series(S, m, qs)

    # L57b
    W57b = A.wide(B_df, l57b_df, l57_df)
    con57b = {
        "fid_ard(F1) minus rbf_ard(F1)": A.diff("F:fid_ard", "F:rbf_ard"),
        "pqk_ard(F1) minus rbf_ard(F1)": A.diff("F:pqk_ard", "F:rbf_ard"),
        "fid_ard(F1) minus fid_cv": A.diff("F:fid_ard", "fid_cv"),
        "pqk_ard(F1) minus pqk_cv": A.diff("F:pqk_ard", "pqk_cv"),
        "rbf_ard(F1) minus rbf_cv": A.diff("F:rbf_ard", "rbf_cv"),
        "fid_ard(KTA) minus rbf_ard(KTA)": A.diff("A:fid_ard", "A:rbf_ard"),
        "pqk_ard(KTA) minus rbf_ard(KTA)": A.diff("A:pqk_ard", "A:rbf_ard"),
    }
    for cn, fn in con57b.items():
        S = fn(W57b)
        for m in A.ENC:
            for cl, qs in cells57.items():
                out[("l57b", cn, m, cl)] = A.cell_series(S, m, qs)
    return out


def main():
    os.chdir(HERE)
    f55 = sorted(glob.glob(os.path.join(HERE, "parts_l55", "res_*.csv")))
    f57 = sorted(glob.glob(os.path.join(HERE, "parts_l57", "res_*.csv")))
    f57b = sorted(glob.glob(os.path.join(HERE, "parts_l57b", "res_*.csv")))
    assert len(f55) == 160 and len(f57) == 120 and len(f57b) == 120, (
        f"Expected 160/120/120 part files, got {len(f55)}/{len(f57)}/{len(f57b)}"
    )

    # Audit prep == train_only and test-angle range across all 400 runs
    out_rows_total = 0
    max_abs_ang = 0.0
    for f in f55 + f57 + f57b:
        df = pd.read_csv(f)
        assert (df["prep"] == "train_only").all(), f"Non-TO row in {f}"
        out_rows_total += int(df["test_rows_outside_range"].iloc[0])
        max_abs_ang = max(max_abs_ang, float(df["max_abs_test_angle"].iloc[0]))

    # Bind A.B to matched TO parts_m22b (240 runs)
    B_to = A.load(os.path.join(HK_DIR, "parts_m22b"))
    assert A.nruns(B_to) == 240
    A.B = B_to
    A.row_l55()
    A.row_l57()
    AB.row_l57b()

    l56c_df = compute_l56c_ceiling()

    # Build variant_comparison.csv against stored T
    B_t = A.load(os.path.join(HK_DIR, "parts_b"))
    s_to = seed_series_map(
        B_to,
        A.load(os.path.join(HERE, "parts_l55"), "N:"),
        A.load(os.path.join(HERE, "parts_l57"), "A:"),
        A.load(os.path.join(HERE, "parts_l57b"), "F:"),
    )
    s_t = seed_series_map(
        B_t,
        A.load(os.path.join(HK_DIR, "parts_l55"), "N:"),
        A.load(os.path.join(HK_DIR, "parts_l57"), "A:"),
        A.load(os.path.join(HK_DIR, "parts_l57b"), "F:"),
    )

    primary_contrasts = {
        ("l55", "HB_mkl minus C7t_mkl"),
        ("l55", "HB_mkl minus rbf_cv"),
        ("l57", "fid_ard minus rbf_ard"),
        ("l57", "pqk_ard minus rbf_ard"),
        ("l57b", "fid_ard(F1) minus rbf_ard(F1)"),
        ("l57b", "pqk_ard(F1) minus rbf_ard(F1)"),
    }

    vrows = []
    for sub in ("l55", "l57", "l57b"):
        dto_tab = pd.read_csv(os.path.join(HERE, f"{sub}_cells.csv"))
        dt_tab = pd.read_csv(os.path.join(HK_DIR, f"{sub}_cells.csv"))
        m = dto_tab.merge(dt_tab, on=["contrast", "model", "cell"], suffixes=("_to", "_t"))
        assert len(m) == len(dto_tab)
        for r in m.itertuples():
            ser_to = s_to[(sub, r.contrast, r.model, r.cell)].sort_index()
            ser_t = s_t[(sub, r.contrast, r.model, r.cell)].sort_index()
            ddiff = ser_to - ser_t
            vrows.append({
                "sub_experiment": sub,
                "is_primary": (sub, r.contrast) in primary_contrasts,
                "contrast": r.contrast,
                "model": r.model,
                "cell": r.cell,
                "n_seeds": int(r.n_to),
                "to_value": float(r.mean_to),
                "t_value": float(r.mean_t),
                "diff_to_minus_t": float(r.mean_to - r.mean_t),
                "seed_min_to": float(ser_to.min()),
                "seed_max_to": float(ser_to.max()),
                "seed_min_diff": float(ddiff.min()),
                "seed_max_diff": float(ddiff.max()),
                "lo95_to": float(r.lo_to),
                "hi95_to": float(r.hi_to),
                "p_holm_to": float(r.p_holm_to),
                "p_holm_t": float(r.p_holm_t),
                "verdict_to": str(r.cls_to),
                "verdict_t": str(r.cls_t),
                "status": "SAME" if str(r.cls_to) == str(r.cls_t) else "CHANGED",
            })

    # Append 6 L56c PLS-vs-best-classical ceiling rows
    pls_ceil = l56c_df[l56c_df["arm"] == "pls"]
    for r in pls_ceil.itertuples():
        vrows.append({
            "sub_experiment": "l56c_pls_ceiling",
            "is_primary": True,
            "contrast": "max(pqk_cv,fid_cv) minus best_classical_pca",
            "model": r.model,
            "cell": r.regime,
            "n_seeds": 20,
            "to_value": float(r.quantum_minus_best_classical_to),
            "t_value": float(r.quantum_minus_best_classical_t),
            "diff_to_minus_t": float(r.quantum_minus_best_classical_to - r.quantum_minus_best_classical_t),
            "seed_min_to": np.nan,
            "seed_max_to": np.nan,
            "seed_min_diff": np.nan,
            "seed_max_diff": np.nan,
            "lo95_to": np.nan,
            "hi95_to": np.nan,
            "p_holm_to": np.nan,
            "p_holm_t": np.nan,
            "verdict_to": "exceeds" if r.quantum_exceeds_to else "below_best_classical",
            "verdict_t": "exceeds" if r.quantum_exceeds_t else "below_best_classical",
            "status": r.status,
        })

    vc = pd.DataFrame(vrows)
    vc.to_csv(os.path.join(HERE, "variant_comparison.csv"), index=False)

    # Experiment-level readings
    t55 = pd.read_csv(os.path.join(HERE, "l55_cells.csv"))
    i55 = t55[t55.contrast == "HB_mkl minus C7t_mkl"].set_index(["model", "cell"]).cls
    j55 = t55[t55.contrast == "HB_mkl minus rbf_cv"].set_index(["model", "cell"]).cls
    gain55 = [k for k in i55.index if i55[k] == "ahead" and j55.get(k) == "ahead"]
    mat55 = [k for k in i55.index if i55[k] == "ahead"]
    read_l55_to = "hybrid gain" if gain55 else ("matched-classical gain only" if mat55 else "no learned-weight gain")

    t57 = pd.read_csv(os.path.join(HERE, "l57_cells.csv"))
    lift57 = int(len(t57[t57.contrast.isin(["fid_ard minus rbf_ard", "pqk_ard minus rbf_ard"]) & (t57.cls == "ahead")]))
    read_l57_to = "ARD lifts the quantum kernel above the RBF" if lift57 else "no lift"

    t57b = pd.read_csv(os.path.join(HERE, "l57b_cells.csv"))
    lift57b = int(len(t57b[t57b.contrast.isin(["fid_ard(F1) minus rbf_ard(F1)", "pqk_ard(F1) minus rbf_ard(F1)"]) & (t57b.cls == "ahead")]))
    read_l57b_to = "the F1 rule lifts the quantum kernel above the RBF" if lift57b else "no lift"

    pls_ex_to = int(pls_ceil["quantum_exceeds_to"].sum())
    readings = {
        "L55": {"to": read_l55_to, "t": "no learned-weight gain", "status": "SAME" if read_l55_to == "no learned-weight gain" else "CHANGED"},
        "L57": {"to": read_l57_to, "t": "no lift", "status": "SAME" if read_l57_to == "no lift" else "CHANGED"},
        "L57b": {"to": read_l57b_to, "t": "no lift", "status": "SAME" if read_l57b_to == "no lift" else "CHANGED"},
        "L56c_pls_vs_best_classical": {"to": f"{pls_ex_to}/6 exceed", "t": "0/6 exceed", "status": "SAME" if pls_ex_to == 0 else "CHANGED"},
    }

    prim_vc = vc[vc["is_primary"]]
    n_prim_changed = int((prim_vc["status"] == "CHANGED").sum())
    n_all_changed = int((vc["status"] == "CHANGED").sum())
    readings_same = all(v["status"] == "SAME" for v in readings.values())
    primary_status = "SAME" if (readings_same and n_prim_changed == 0) else "CHANGED"
    folder_status = "SAME" if (primary_status == "SAME" and n_all_changed == 0) else "CHANGED"

    ce_path = os.path.join(HERE, "clean_export_summary.json")
    ce = json.load(open(ce_path, encoding="utf-8")) if os.path.exists(ce_path) else None

    dec = {
        "experiment": "2026-11_method_hybrid_mkl_ard_train_only",
        "gap_id": "GAP-10f",
        "paper_tags": ["ABL-mkl4", "ABL-bw24", "ABL-pls6"],
        "post_hoc": True,
        "runs_completed": {"l55": 160, "l57": 120, "l57b": 120, "total": 400},
        "matched_to_baseline_store": "results/2026-11_method_hybrid_kernels_pqk/parts_m22b (240 runs)",
        "test_rows_outside_minus1_plus1_total": out_rows_total,
        "max_abs_test_angle": max_abs_ang,
        "readings": readings,
        "primary_verdict_status": primary_status,
        "folder_verdict_status": folder_status,
        "primary_cells_total": int(len(prim_vc)),
        "primary_cells_same": int((prim_vc["status"] == "SAME").sum()),
        "primary_cells_changed": n_prim_changed,
        "all_rows_total": int(len(vc)),
        "all_rows_same": int((vc["status"] == "SAME").sum()),
        "all_rows_changed": n_all_changed,
        "clean_export_verdict": ce["verdict"] if ce else "PENDING",
    }
    with open(os.path.join(HERE, "decision.json"), "w", encoding="utf-8") as f:
        json.dump(dec, f, indent=2)

    lines = [
        "# Section 6 ablation: learned kernel weights (L55) and per-feature bandwidths (L57, L57b) with train-only MinMax scaling (post hoc)",
        "",
        "**Post hoc verification experiment (`GAP-10f`, `ABL-mkl4`, `ABL-bw24`, and `ABL-pls6` `L56c` ceiling check).**",
        "Refits Round-4 rows `L55` (`160` runs), `L57` (`120` runs), and `L57b` (`120` runs) = `400` seed-runs (`20` seeds `0..19` per cell) with unclipped train-only `MinMaxScaler(-1, 1)` (`fix_leakage=True`), paired with matched train-only `parts_m22b` (`240` runs), plus the `L56c` `best_classical` ceiling comparison recomputed from `parts_m22b`.",
        "",
        "## Headline readings and verdicts vs stored transductive (`T`) run",
        "",
        f"- **Primary verdict (`ABL-mkl4`, `ABL-bw24`, `L56c` ceiling):** **{primary_status}** (`{dec['primary_cells_same']}/{dec['primary_cells_total']} SAME` primary cells; `{dec['all_rows_same']}/{dec['all_rows_total']} SAME` across all `{dec['all_rows_total']}` rows in `variant_comparison.csv`).",
        f"- **`L55` (`ABL-mkl4`, learned MKL weights):** TO `{read_l55_to}` vs T `no learned-weight gain` (**{readings['L55']['status']}**).",
        f"- **`L57` (`ABL-bw24` KTA per-feature ARD):** TO `{read_l57_to}` (`{lift57}/12` ahead vs `rbf_ard`) vs T `no lift` (**{readings['L57']['status']}**).",
        f"- **`L57b` (`ABL-bw24` CV-F1 per-feature ARD):** TO `{read_l57b_to}` (`{lift57b}/12` ahead vs `rbf_ard(F1)`) vs T `no lift` (**{readings['L57b']['status']}**).",
        f"- **`L56c` PLS ceiling vs best classical PCA (`parts_m22b` TO):** `{pls_ex_to}/6` cells exceed best classical vs T `0/6` (**{readings['L56c_pls_vs_best_classical']['status']}**).",
        f"- **Unclipped test-angle range:** `{out_rows_total}` test-row instances outside `[-1, 1]` across `400` seed-runs (`max |test_angle| = {max_abs_ang:.6f}`).",
        "",
        "## Primary contrast cells (`ABL-mkl4` and `ABL-bw24`, test AUC)",
        "",
        "| Sub-exp | Contrast | Encoder | Cell | TO mean | T mean | TO minus T | Seed range (TO) | Class (TO vs T) | Status |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in vc[vc["is_primary"] & (vc["sub_experiment"] != "l56c_pls_ceiling")].itertuples():
        lines.append(
            f"| `{r.sub_experiment}` | `{r.contrast}` | `{r.model}` | `{r.cell}` | {r.to_value:+.4f} | {r.t_value:+.4f} | {r.diff_to_minus_t:+.4f} | [{r.seed_min_to:+.4f}, {r.seed_max_to:+.4f}] | {r.verdict_to} vs {r.verdict_t} | {r.status} |"
        )

    if n_all_changed:
        lines += ["", "## Rows with status `CHANGED` across all 98 checks", "", "| Sub-exp | Contrast | Encoder | Cell | TO value | T value | TO minus T | Verdict (TO vs T) |", "|---|---|---|---|---|---|---|---|"]
        for r in vc[vc["status"] == "CHANGED"].itertuples():
            lines.append(f"| `{r.sub_experiment}` | `{r.contrast}` | `{r.model}` | `{r.cell}` | {r.to_value:+.4f} | {r.t_value:+.4f} | {r.diff_to_minus_t:+.4f} | {r.verdict_to} vs {r.verdict_t} |")

    if ce:
        lines += [
            "",
            "## 10% clean-export cross-node verification",
            "",
            f"- **Verdict:** **{ce['verdict']}** (`{ce['units_checked']}/400` seed-0 and seed-10 runs from path-scoped `git archive` of `{ce['export_commit']}`)",
            f"- **Node separation:** clean nodes `{ce['clean_nodes']}` vs production nodes `{ce['prod_nodes']}` (`disjoint = {ce['strictly_disjoint_nodes']}`)",
            f"- **Differences:** `mean |dAUC| = {ce['mean_abs_diff_auc']:.2e}`, `max |dAUC| = {ce['max_abs_diff_auc']:.2e}` (tolerance `<= 0.0042`); `0` substituted cell-class or reading changes (`{ce['substituted_cls_mismatches']}`).",
        ]

    readme_txt = "\n".join(lines) + "\n"
    assert "\u2014" not in readme_txt and "\u2013" not in readme_txt
    with open(os.path.join(HERE, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme_txt)
    print(f"mkl_ard_aggregate done: primary={primary_status} folder={folder_status} prim_chg={n_prim_changed} all_chg={n_all_changed}", flush=True)


if __name__ == "__main__":
    main()
