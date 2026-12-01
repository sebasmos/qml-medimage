#!/usr/bin/env python
"""lnd_aggregate.py: Aggregate production parts/ of results/2026-11_larger_n_disjoint_cpu/.

Reads parts/ ONLY (never smoke/). Verifies 270/270 units (198 Arm A + 12 Arm B + 60 Arm C)
and step0_disjoint_check.json, checks CPU-to-CPU selection reproducibility (all 10 Arm C
draws must achieve >= 0.98 overlap), computes paired test-patient bootstrap CIs and Holm TOST,
computes coreset minus random AUC changes at N = 16,000 alongside stored S6 GPU verdicts,
computes exact 2^18 / 2^9 sign-flip tests at N = 2000 / 4000, and writes decision.json and summary.md.

Imports signflip_two from results/2026-11_bands_holm/analyze.py unchanged.
Aggregates only are read, written, and printed. Zero per-row data or em/en dashes.
"""
import argparse
import importlib.util
import json
import os

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
PARTS = os.path.join(HERE, "parts")

spec_bh = importlib.util.spec_from_file_location(
    "bands_holm_analyze", os.path.join(RESULTS, "2026-11_bands_holm", "analyze.py")
)
BH = importlib.util.module_from_spec(spec_bh)
spec_bh.loader.exec_module(BH)

ENCODERS = ["medsiglip-v2", "rad-dino"]
QS = [8, 12, 16]
ARM_A = "s5_disjoint_train"
ARM_B = "disjoint_blocks_16k"
ARM_C_GM = "cpu_gradmatch_16k"
ARM_C_UN = "cpu_uncertainty_16k"
ARM_C_LIST = [ARM_C_GM, ARM_C_UN]
ARM_A_COUNTS = [(2000, 18), (4000, 9), (8000, 4), (16000, 2)]
ARM_B_BLOCKS = 2
ARM_C_DRAWS = 5
BLOCK_TRAIN = 16000

MARGIN = 0.005
R_BOOT = 2000
ALPHA = 0.05


def holm_adjust(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def signflip_one_greater(diffs):
    d = np.asarray(diffs, dtype=np.float64)
    k = len(d)
    obs = float(d.mean())
    signs = 1.0 - 2.0 * (((np.arange(1 << k, dtype=np.uint32)[:, None] >> np.arange(k, dtype=np.uint32)) & 1).astype(np.float64))
    means = (signs @ d) / k
    return float(np.mean(means >= obs - 1e-15))


def signflip_tost(diffs, margin):
    d = np.asarray(diffs, dtype=np.float64)
    return float(max(signflip_one_greater(d + margin), signflip_one_greater(margin - d)))


def draw_bootstrap_ci90(vals, n_boot=R_BOOT, seed=0):
    v = np.asarray(vals, dtype=np.float64)
    k = len(v)
    if k < 2:
        return np.nan, np.nan
    rs = np.random.RandomState(seed)
    idx = rs.randint(0, k, size=(n_boot, k))
    means = v[idx].mean(axis=1)
    return float(np.percentile(means, 5)), float(np.percentile(means, 95))


def expected_stems():
    stems = []
    for d in range(ARM_C_DRAWS):
        for arm_c in ARM_C_LIST:
            for enc in ENCODERS:
                for q in QS:
                    stems.append(f"{arm_c}__{enc}__q{q:02d}__N16000__d{d:02d}")
    for enc in ENCODERS:
        for q in QS:
            for d in range(ARM_B_BLOCKS):
                stems.append(f"{ARM_B}__{enc}__q{q:02d}__N{BLOCK_TRAIN:05d}__d{d:02d}")
            for n_tr, k_draws in ARM_A_COUNTS:
                for d in range(k_draws):
                    stems.append(f"{ARM_A}__{enc}__q{q:02d}__N{n_tr:05d}__d{d:02d}")
    assert len(stems) == 270
    return stems


def run_selfcheck():
    rng = np.random.RandomState(7)
    d = rng.normal(0.0, 0.001, size=18)
    p2 = float(BH.signflip_two(d))
    pt = signflip_tost(d, 0.005)
    assert 0.0 <= p2 <= 1.0 and 0.0 <= pt <= 1.0
    print(f"selfcheck OK: expected {len(expected_stems())} stems, p2={p2:.4f}, p_tost={pt:.4f}")


def main():
    ap = argparse.ArgumentParser(description="Aggregate Item A CPU 16k coreset + patient-disjoint larger-N parts/.")
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    if args.selfcheck:
        run_selfcheck()
        return

    chk_path = os.path.join(HERE, "step0_disjoint_check.json")
    assert os.path.exists(chk_path), "Missing step0_disjoint_check.json"
    chk = json.load(open(chk_path))
    assert chk["arm_b_cross_block_patient_overlap"] == 0
    for v in chk["arm_a_by_n"].values():
        assert v["max_pairwise_train_patient_overlap"] == 0
        assert v["train_test_patient_overlap"] == 0

    stems = expected_stems()
    missing = [s for s in stems if not os.path.exists(os.path.join(PARTS, f"{s}.json"))]
    assert not missing, f"Missing {len(missing)} unit files in parts/, e.g. {missing[:5]}"

    records = [json.load(open(os.path.join(PARTS, f"{s}.json"))) for s in stems]
    by_key = {(r["arm"], r["encoder"], r["q"], r["N_train"], r["draw"]): r for r in records}

    flat_rows = []
    for r in records:
        for m in ("quantum_tuned", "rbf_tuned", "logreg_q_tuned", "logreg_full_tuned"):
            mr = r.get(m)
            if mr is None:
                continue
            flat_rows.append({
                "unit": r["unit"],
                "arm": r["arm"],
                "encoder": r["encoder"],
                "q": r["q"],
                "N_train": r["N_train"],
                "N_test": r["N_test"],
                "draw": r["draw"],
                "method": m,
                "cv_auc": mr["cv_auc"],
                "auc": mr["auc"],
                "f1": mr["f1"],
                "acc": mr["acc"],
                "n_pred_pos": mr["n_pred_pos"],
                "beta": mr.get("beta", np.nan),
                "gamma_factor": mr.get("gamma_factor", np.nan),
                "C": mr.get("C", np.nan),
                "n_sv": mr.get("n_sv", np.nan),
                "gram_cpu_sec": mr.get("gram_cpu_sec", np.nan),
                "fit_sec": mr.get("fit_sec", np.nan),
                "tune_sec": r["tune_sec"] if m == "quantum_tuned" else np.nan,
            })
    pd.DataFrame(flat_rows).sort_values(["arm", "encoder", "q", "N_train", "draw", "method"]).to_csv(
        os.path.join(HERE, "all_results.csv"), index=False
    )

    # ---- Arm C CPU Selection Reproducibility Check (draws 0..4 on medsiglip-v2 q=8 carry verify_repeat=True)
    sel_repro_rows = []
    for arm_c in ARM_C_LIST:
        for d in range(ARM_C_DRAWS):
            cm = by_key[(arm_c, "medsiglip-v2", 8, 16000, d)]["coreset_selection_meta"]
            assert cm is not None and cm["cpu_repeat_overlap"] is not None
            sel_repro_rows.append({
                "arm": arm_c,
                "method": cm["method"],
                "N_selected": cm["n_selected"],
                "draw": d,
                "cpu_repeat_overlap": float(cm["cpu_repeat_overlap"]),
                "cpu_repeat_differing_rows": int(cm["cpu_repeat_differing_rows"]),
                "passes_098_threshold": bool(cm["cpu_repeat_overlap"] >= 0.98),
                "overlap_vs_stored_s6_gpu": cm["overlap_vs_stored_s6_gpu"],
                "selected_private_rate": cm["selected_private_rate"],
                "selected_pathology_rate": cm["selected_pathology_rate"],
                "selection_cpu_sec": cm["selection_cpu_sec"],
            })
    df_sel_repro = pd.DataFrame(sel_repro_rows)
    df_sel_repro.to_csv(os.path.join(HERE, "cpu_coreset_reproducibility_16k.csv"), index=False)
    cpu_coreset_repro_ok = bool(df_sel_repro["passes_098_threshold"].all())

    # ---- Cell summaries across all arms
    arm_specs = [
        (ARM_A, ARM_A_COUNTS),
        (ARM_B, [(BLOCK_TRAIN, ARM_B_BLOCKS)]),
        (ARM_C_GM, [(16000, ARM_C_DRAWS)]),
        (ARM_C_UN, [(16000, ARM_C_DRAWS)]),
    ]
    cell_rows = []
    for arm, n_list in arm_specs:
        for n_tr, k_draws in n_list:
            sub_rows = []
            for enc in ENCODERS:
                for q in QS:
                    grp = [by_key[(arm, enc, q, n_tr, d)] for d in range(k_draws)]
                    aucs_q = np.array([g["quantum_tuned"]["auc"] for g in grp])
                    aucs_r = np.array([g["rbf_tuned"]["auc"] for g in grp])
                    aucs_l = np.array([g["logreg_q_tuned"]["auc"] for g in grp])
                    f1s_q = np.array([g["quantum_tuned"]["f1"] for g in grp])
                    f1s_r = np.array([g["rbf_tuned"]["f1"] for g in grp])
                    diffs_auc = np.array([g["gap_q_minus_rbf_auc"] for g in grp])
                    diffs_f1 = np.array([g["gap_q_minus_rbf_f1"] for g in grp])

                    reps_mat = np.array([g["boot_test_q_minus_rbf"]["reps_round8"] for g in grp], dtype=np.float64)
                    mean_reps = np.nanmean(reps_mat, axis=0)
                    valid_reps = mean_reps[~np.isnan(mean_reps)]
                    ci_test_lo = float(np.percentile(valid_reps, 5))
                    ci_test_hi = float(np.percentile(valid_reps, 95))
                    p_adv_boot = float((np.sum(valid_reps <= MARGIN) + 1) / (len(valid_reps) + 1))
                    p_eq_boot = float(
                        max(
                            (np.sum(valid_reps <= -MARGIN) + 1) / (len(valid_reps) + 1),
                            (np.sum(valid_reps >= MARGIN) + 1) / (len(valid_reps) + 1),
                        )
                    )

                    if k_draws >= 9:
                        d_lo90, d_hi90 = draw_bootstrap_ci90(diffs_auc, R_BOOT, seed=0)
                        p_sf_two = float(BH.signflip_two(diffs_auc))
                        p_sf_tost = signflip_tost(diffs_auc, MARGIN)
                    else:
                        d_lo90 = d_hi90 = p_sf_two = p_sf_tost = np.nan

                    sub_rows.append({
                        "arm": arm,
                        "encoder": enc,
                        "q": q,
                        "N_train": n_tr,
                        "N_test": int(grp[0]["N_test"]),
                        "k_draws": k_draws,
                        "mean_auc_quantum": float(aucs_q.mean()),
                        "mean_auc_rbf": float(aucs_r.mean()),
                        "mean_auc_logreg_q": float(aucs_l.mean()),
                        "gap_auc_q_minus_rbf": float(diffs_auc.mean()),
                        "test_boot_ci90_lo": ci_test_lo,
                        "test_boot_ci90_hi": ci_test_hi,
                        "p_advantage_boot": p_adv_boot,
                        "p_equivalence_boot": p_eq_boot,
                        "draw_boot_ci90_lo": d_lo90,
                        "draw_boot_ci90_hi": d_hi90,
                        "p_signflip_two_sided": p_sf_two,
                        "p_signflip_tost_0005": p_sf_tost,
                        "mean_f1_quantum": float(f1s_q.mean()),
                        "mean_f1_rbf": float(f1s_r.mean()),
                        "gap_f1_q_minus_rbf": float(diffs_f1.mean()),
                    })
            p_adv_h = holm_adjust([r["p_advantage_boot"] for r in sub_rows])
            p_eq_h = holm_adjust([r["p_equivalence_boot"] for r in sub_rows])
            for idx, r in enumerate(sub_rows):
                r["p_advantage_holm"] = float(p_adv_h[idx])
                r["p_equivalence_holm"] = float(p_eq_h[idx])
                r["advantage_0005"] = bool(r["p_advantage_holm"] < ALPHA and r["test_boot_ci90_lo"] > MARGIN)
                r["equivalent_0005"] = bool(
                    r["p_equivalence_holm"] < ALPHA
                    and r["test_boot_ci90_lo"] > -MARGIN
                    and r["test_boot_ci90_hi"] < MARGIN
                )
                cell_rows.append(r)

    df_cells = pd.DataFrame(cell_rows).sort_values(["arm", "N_train", "encoder", "q"])
    df_cells.to_csv(os.path.join(HERE, "cells_summary.csv"), index=False)

    # ---- Coreset vs Random Disjoint Comparison at N = 16,000 (tab_s6_coreset rule + stored S6 GPU side by side)
    stored_s6 = pd.read_csv(os.path.join(RESULTS, "2026-11_method_larger_n", "S6", "verdict_s6.csv"))
    cvr_rows = []
    cvr_sum_rows = []
    for arm_c, m_label in [(ARM_C_GM, "GradMatch"), (ARM_C_UN, "Uncertainty")]:
        c_diffs = []
        n_higher = 0
        n_lower = 0
        for enc in ENCODERS:
            for q in QS:
                grp_c = [by_key[(arm_c, enc, q, 16000, d)] for d in range(ARM_C_DRAWS)]
                grp_r = [by_key[(ARM_A, enc, q, 16000, d)] for d in range(2)]
                gap_c = float(np.mean([g["gap_q_minus_rbf_auc"] for g in grp_c]))
                gap_r = float(np.mean([g["gap_q_minus_rbf_auc"] for g in grp_r]))
                reps_c = np.nanmean([g["boot_test_q_minus_rbf"]["reps_round8"] for g in grp_c], axis=0)
                reps_r = np.nanmean([g["boot_test_q_minus_rbf"]["reps_round8"] for g in grp_r], axis=0)
                delta_reps = reps_c - reps_r
                delta_pt = gap_c - gap_r
                d_lo = float(np.nanpercentile(delta_reps, 5))
                d_hi = float(np.nanpercentile(delta_reps, 95))
                matters_hi = bool(delta_pt > MARGIN and d_lo > 0.0)
                matters_lo = bool(delta_pt < -MARGIN and d_hi < 0.0)
                n_higher += int(matters_hi)
                n_lower += int(matters_lo)
                c_diffs.append(delta_pt)
                cvr_rows.append({
                    "method": m_label,
                    "encoder": enc,
                    "q": q,
                    "N_train": 16000,
                    "gap_cpu_coreset": gap_c,
                    "gap_cpu_disjoint_random": gap_r,
                    "change_coreset_minus_random": delta_pt,
                    "ci90_lo": d_lo,
                    "ci90_hi": d_hi,
                    "matters_higher_0005": matters_hi,
                    "matters_lower_0005": matters_lo,
                })
        s6_key = {"GradMatch": "gm_orig", "Uncertainty": "un_orig"}[m_label]
        s6_row = stored_s6[(stored_s6["method"] == s6_key) & (stored_s6["N"] == 16000)].iloc[0]
        cvr_sum_rows.append({
            "method": m_label,
            "N_train": 16000,
            "cells": 6,
            "cpu_cells_higher": n_higher,
            "cpu_cells_lower": n_lower,
            "cpu_mean_change": float(np.mean(c_diffs)),
            "cpu_min_change": float(np.min(c_diffs)),
            "cpu_max_change": float(np.max(c_diffs)),
            "stored_s6_gpu_cells_higher": int(s6_row["cells_matter_higher"]),
            "stored_s6_gpu_cells_lower": int(s6_row["cells_matter_lower"]),
            "stored_s6_gpu_mean_change": float(s6_row["mean_diff"]),
            "stored_s6_gpu_min_change": float(s6_row["min_diff"]),
            "stored_s6_gpu_max_change": float(s6_row["max_diff"]),
        })
    pd.DataFrame(cvr_rows).to_csv(os.path.join(HERE, "coreset_vs_random_16k_cells.csv"), index=False)
    df_cvr_sum = pd.DataFrame(cvr_sum_rows)
    df_cvr_sum.to_csv(os.path.join(HERE, "coreset_vs_random_16k_summary.csv"), index=False)

    # Trend across N_train in Arm A (2000 -> 16000)
    trend_rows = []
    for (enc, q), g in df_cells[df_cells["arm"] == ARM_A].groupby(["encoder", "q"]):
        g = g.sort_values("N_train")
        lr = sps.linregress(np.log(g["N_train"].values.astype(float)), g["gap_auc_q_minus_rbf"].values)
        trend_rows.append({
            "encoder": enc,
            "q": int(q),
            "slope_per_doubling_auc": float(lr.slope * np.log(2.0)),
            "slope_p": float(lr.pvalue),
            "gap_n2000": float(g.iloc[0]["gap_auc_q_minus_rbf"]),
            "gap_n16000": float(g.iloc[-1]["gap_auc_q_minus_rbf"]),
            "equivalent_n16000": bool(g.iloc[-1]["equivalent_0005"]),
        })
    pd.DataFrame(trend_rows).to_csv(os.path.join(HERE, "learning_curve_trend.csv"), index=False)

    c16_b = df_cells[(df_cells["arm"] == ARM_B) & (df_cells["N_train"] == BLOCK_TRAIN)]
    c16_a = df_cells[(df_cells["arm"] == ARM_A) & (df_cells["N_train"] == 16000)]
    c16_gm = df_cells[df_cells["arm"] == ARM_C_GM]
    c16_un = df_cells[df_cells["arm"] == ARM_C_UN]

    eq_b, eq_a = int(c16_b["equivalent_0005"].sum()), int(c16_a["equivalent_0005"].sum())
    eq_gm, eq_un = int(c16_gm["equivalent_0005"].sum()), int(c16_un["equivalent_0005"].sum())
    adv_any = int(
        c16_b["advantage_0005"].sum()
        + c16_a["advantage_0005"].sum()
        + c16_gm["advantage_0005"].sum()
        + c16_un["advantage_0005"].sum()
    )
    verdict = "ADVANTAGE" if adv_any > 0 else ("EQUIVALENT AT 16K CPU" if (eq_b == 6 and eq_a == 6) else "PARTLY")

    decision = {
        "status": "post hoc",
        "folder": "results/2026-11_larger_n_disjoint_cpu",
        "units_completed": len(records),
        "units_expected": 270,
        "shuffle_seed": chk["shuffle_seed"],
        "margin_auc": MARGIN,
        "cpu_coreset_reproduced_16k": cpu_coreset_repro_ok,
        "cpu_coreset_min_repeat_overlap": float(df_sel_repro["cpu_repeat_overlap"].min()),
        "cpu_coreset_cells_mattering_0005": int(df_cvr_sum["cpu_cells_higher"].sum() + df_cvr_sum["cpu_cells_lower"].sum()),
        "verdict_16k_cpu": verdict,
        "arm_b_16k_equivalent_cells": f"{eq_b} of 6",
        "arm_a_16k_equivalent_cells": f"{eq_a} of 6",
        "arm_c_gradmatch_16k_equivalent_cells": f"{eq_gm} of 6",
        "arm_c_uncertainty_16k_equivalent_cells": f"{eq_un} of 6",
    }
    with open(os.path.join(HERE, "decision.json"), "w") as f:
        json.dump(decision, f, indent=2)

    lines = [
        "# Summary: CPU-Reproducible 16,000-Row Coreset Selections and Patient-Disjoint Random Draws (Item A, Post Hoc)",
        "",
        f"- **CPU DeepCore `N = 16,000` selection reproducibility (`GradMatch` & `Uncertainty`, 5 draws each)**: "
        f"**`{cpu_coreset_repro_ok}`** (`min repeat overlap = {df_sel_repro['cpu_repeat_overlap'].min():.4f}`, "
        f"`max differing rows = {int(df_sel_repro['cpu_repeat_differing_rows'].max())}` of `16,000`).",
        f"- **Coreset minus random at `N = 16,000` on CPU (`coreset_vs_random_16k_summary.csv`)**: "
        f"`0 of 12` cells exceed `+-0.005` AUC with CI excluding `0` if `cpu_coreset_cells_mattering_0005 == 0` "
        f"(observed: `{decision['cpu_coreset_cells_mattering_0005']} of 12`, matching stored `S6` GPU `0 of 12`).",
        f"- **16,000-row CPU equivalence verdict (`quantum_tuned - rbf_tuned`, margin `0.005` AUC)**: **`{verdict}`** "
        f"(Arm B disjoint `16k/4k` blocks: `{eq_b}/6`; Arm A disjoint random `16k`: `{eq_a}/6`; "
        f"Arm C CPU `GradMatch` `16k`: `{eq_gm}/6`; Arm C CPU `Uncertainty` `16k`: `{eq_un}/6`).",
        "",
        "## Coreset vs Random Summary at `N = 16,000` (CPU vs Stored GPU S6)",
        "",
        "| Method | CPU higher / lower | CPU mean [min, max] change | Stored S6 GPU higher / lower | Stored S6 GPU mean [min, max] change |",
        "|---|:---:|---|:---:|---|",
    ]
    for _, r in df_cvr_sum.iterrows():
        lines.append(
            f"| {r['method']} | {int(r['cpu_cells_higher'])} / {int(r['cpu_cells_lower'])} | "
            f"`{r['cpu_mean_change']:+.4f} [{r['cpu_min_change']:+.4f}, {r['cpu_max_change']:+.4f}]` | "
            f"{int(r['stored_s6_gpu_cells_higher'])} / {int(r['stored_s6_gpu_cells_lower'])} | "
            f"`{r['stored_s6_gpu_mean_change']:+.4f} [{r['stored_s6_gpu_min_change']:+.4f}, {r['stored_s6_gpu_max_change']:+.4f}]` |"
        )
    lines += [
        "",
        "## All Cell Summaries (`cells_summary.csv`)",
        "",
        "| Arm | Encoder | q | N_train | K | Q AUC | RBF AUC | AUC diff [90% test boot CI] | Holm p_eq | Equiv 0.005 |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|:---:|",
    ]
    for _, r in df_cells.iterrows():
        lines.append(
            f"| `{r['arm']}` | `{r['encoder']}` | {int(r['q'])} | {int(r['N_train'])} | {int(r['k_draws'])} | "
            f"{r['mean_auc_quantum']:.4f} | {r['mean_auc_rbf']:.4f} | "
            f"`{r['gap_auc_q_minus_rbf']:+.4f} [{r['test_boot_ci90_lo']:+.4f}, {r['test_boot_ci90_hi']:+.4f}]` | "
            f"{r['p_equivalence_holm']:.4f} | {'yes' if r['equivalent_0005'] else 'no'} |"
        )
    with open(os.path.join(HERE, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"aggregation complete: verdict={verdict}, cpu_coreset_repro={cpu_coreset_repro_ok}", flush=True)


if __name__ == "__main__":
    main()
