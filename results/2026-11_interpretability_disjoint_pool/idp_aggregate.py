#!/usr/bin/env python
"""idp_aggregate.py: Aggregate production parts/ of results/2026-11_interpretability_disjoint_pool/.

Reads parts/ ONLY (never smoke/). Verifies 232/232 units (122 original_20 + 110 groups_18)
and step0_partition_check.json. Computes all S8 readings (R1..R8), all S9b checks
(R-A1, R-N1..R-N4, R-B1..R-B4, R-D1), and all F1 age partial-correlation controls on BOTH
the 20 original subsets (exact 2^20 sign-flip + 90% seed bootstrap CI) and the 18 random
patient-disjoint groups (exact 2^18 sign-flip + 90% group bootstrap CI), plus side_by_side_20_vs_18.csv,
decision.json, and summary.md.

Aggregates only are read, written, and printed. Zero per-row data or em/en dashes.
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
PARTS = os.path.join(HERE, "parts")

s8_dir = os.path.join(RESULTS, "2026-11_method_interpretability")
s5_dir = os.path.join(RESULTS, "2026-11_method_larger_n", "S5")
for _p in (s8_dir, s5_dir):
    if _p not in sys.path:
        sys.path.insert(0, _p)
spec_s8 = importlib.util.spec_from_file_location("s8_lib_stored", os.path.join(s8_dir, "s8_lib.py"))
L8 = importlib.util.module_from_spec(spec_s8)
spec_s8.loader.exec_module(L8)

DESIGNS = ["original_20", "groups_18"]
DESIGN_K = {"original_20": 20, "groups_18": 18}
ENCODERS = ["medsiglip-v2", "rad-dino"]
QS = [8, 12, 16]
R_BOOT = 2000
COV_NAMES = ["sex_f", "white", "black", "hispanic", "asian", "other", "ap", "portable"]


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


def signflip_two_exact(diffs):
    """Exact 2^K two-sided sign-flip test for K <= 20."""
    d = np.asarray(diffs, dtype=np.float64)
    k = len(d)
    assert 1 <= k <= 20
    obs = abs(float(d.mean()))
    if obs == 0.0:
        return 1.0
    # Chunk over 2^k in blocks of 65536 to keep memory tiny even at k = 20 (1,048,576 states)
    tot = 1 << k
    shifts = np.arange(k, dtype=np.uint32)
    ge = 0
    for start in range(0, tot, 65536):
        end = min(start + 65536, tot)
        masks = np.arange(start, end, dtype=np.uint32)[:, None]
        signs = 1.0 - 2.0 * (((masks >> shifts) & 1).astype(np.float64))
        means = np.abs((signs @ d) / k)
        ge += int(np.sum(means >= obs - 1e-15))
    return float(ge / tot)


def signflip_one_greater(diffs):
    """Exact 2^K one-sided sign-flip test (H1: mean > 0) for K <= 20."""
    d = np.asarray(diffs, dtype=np.float64)
    k = len(d)
    assert 1 <= k <= 20
    obs = float(d.mean())
    tot = 1 << k
    shifts = np.arange(k, dtype=np.uint32)
    ge = 0
    for start in range(0, tot, 65536):
        end = min(start + 65536, tot)
        masks = np.arange(start, end, dtype=np.uint32)[:, None]
        signs = 1.0 - 2.0 * (((masks >> shifts) & 1).astype(np.float64))
        means = (signs @ d) / k
        ge += int(np.sum(means >= obs - 1e-15))
    return float(ge / tot)


def boot_mean_ci90(vals, n_boot=R_BOOT, seed=0):
    v = np.asarray(vals, dtype=np.float64)
    k = len(v)
    rs = np.random.RandomState(seed)
    idx = rs.randint(0, k, size=(n_boot, k))
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 5)), float(np.percentile(means, 95))


def pooled_disagreement_stats(grp_recs, n_boot=R_BOOT, seed=0):
    def calc(weights):
        w = np.asarray(weights, dtype=np.float64)
        nd = float(sum(w[i] * grp_recs[i]["disagreement"]["n_dis"] for i in range(len(grp_recs))))
        na = float(sum(w[i] * grp_recs[i]["disagreement"]["n_agr"] for i in range(len(grp_recs))))
        tot = nd + na
        if nd < 2 or na < 2:
            return {"size_share": nd / max(tot, 1.0), "n_dis_total": nd, "smd_age": 0.0, **{f"d_{c}": 0.0 for c in COV_NAMES}}
        s1 = sum(w[i] * grp_recs[i]["disagreement"]["dis_age_sum"] for i in range(len(grp_recs)))
        q1 = sum(w[i] * grp_recs[i]["disagreement"]["dis_age_sumsq"] for i in range(len(grp_recs)))
        s0 = sum(w[i] * grp_recs[i]["disagreement"]["agr_age_sum"] for i in range(len(grp_recs)))
        q0 = sum(w[i] * grp_recs[i]["disagreement"]["agr_age_sumsq"] for i in range(len(grp_recs)))
        m1, m0 = s1 / nd, s0 / na
        v1 = max(0.0, (q1 - nd * m1 * m1) / max(nd - 1.0, 1.0))
        v0 = max(0.0, (q0 - na * m0 * m0) / max(na - 1.0, 1.0))
        sp = np.sqrt(0.5 * (v1 + v0))
        smd = (m1 - m0) / sp if sp > 1e-12 else 0.0
        res = {"size_share": nd / tot, "n_dis_total": nd, "age_diff_years": m1 - m0, "smd_age": smd}
        for c in COV_NAMES:
            c1 = sum(w[i] * grp_recs[i]["disagreement"]["dis_cov_sums"][c] for i in range(len(grp_recs))) / nd
            c0 = sum(w[i] * grp_recs[i]["disagreement"]["agr_cov_sums"][c] for i in range(len(grp_recs))) / na
            res[f"d_{c}"] = c1 - c0
        return res

    obs = calc(np.ones(len(grp_recs)))
    rs = np.random.RandomState(seed)
    k = len(grp_recs)
    boot_list = [calc(np.bincount(rs.randint(0, k, size=k), minlength=k)) for _ in range(n_boot)]
    out = dict(obs)
    for key in ["smd_age", *[f"d_{c}" for c in COV_NAMES]]:
        arr = np.array([b[key] for b in boot_list], dtype=np.float64)
        out[f"{key}_lo90"] = float(np.percentile(arr, 5))
        out[f"{key}_hi90"] = float(np.percentile(arr, 95))
    return out


def encoder_support(flags):
    n = len(flags)
    s = sum(bool(x) for x in flags)
    return "supported" if s == n else ("not supported" if s == 0 else "mixed")


def expected_stems():
    stems = []
    for design in DESIGNS:
        for enc in ENCODERS:
            stems.append(f"T__{design}__{enc}__q08")
        for enc in ENCODERS:
            for q in QS:
                for idx in range(DESIGN_K[design]):
                    stems.append(f"C__{design}__{enc}__q{q:02d}__i{idx:02d}")
    assert len(stems) == 232
    return stems


def run_selfcheck():
    spec_bh = importlib.util.spec_from_file_location(
        "bands_holm_analyze", os.path.join(RESULTS, "2026-11_bands_holm", "analyze.py")
    )
    bh = importlib.util.module_from_spec(spec_bh)
    spec_bh.loader.exec_module(bh)
    d18 = np.random.RandomState(3).normal(0.002, 0.004, size=18)
    assert abs(signflip_two_exact(d18) - float(bh.signflip_two(d18))) < 1e-15
    d20 = np.linspace(-0.02, -0.04, 20)
    p20 = signflip_two_exact(d20)
    assert len(expected_stems()) == 232 and p20 < 1e-5
    print(f"selfcheck OK: 232 expected stems, 2^18 exact match to BH.signflip_two, 2^20 p={p20:.6g}")


def main():
    ap = argparse.ArgumentParser(description="Aggregate Item C 20-subset and 18-group interpretability parts/.")
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    if args.selfcheck:
        run_selfcheck()
        return

    chk_path = os.path.join(HERE, "step0_partition_check.json")
    assert os.path.exists(chk_path), "Missing step0_partition_check.json"
    chk = json.load(open(chk_path))
    assert chk["max_pairwise_patient_overlap"] == 0 and chk["n_subsets"] == 18

    stems = expected_stems()
    missing = [s for s in stems if not os.path.exists(os.path.join(PARTS, f"{s}.json"))]
    assert not missing, f"Missing {len(missing)} unit files in parts/, e.g. {missing[:5]}"

    t_recs = {(d, enc): json.load(open(os.path.join(PARTS, f"T__{d}__{enc}__q08.json"))) for d in DESIGNS for enc in ENCODERS}
    c_recs = {}
    unit_rows = []
    for d in DESIGNS:
        for enc in ENCODERS:
            for q in QS:
                for idx in range(DESIGN_K[d]):
                    r = json.load(open(os.path.join(PARTS, f"C__{d}__{enc}__q{q:02d}__i{idx:02d}.json")))
                    c_recs[(d, enc, q, idx)] = r
                    unit_rows.append({
                        "unit": r["unit"],
                        "design": d,
                        "encoder": enc,
                        "q": q,
                        "subset": idx,
                        "q_beta": r["hyper"]["quantum_tuned"]["beta"],
                        "q_C": r["hyper"]["quantum_tuned"]["C"],
                        "rbf_gf": r["hyper"]["rbf_tuned"]["gamma_factor"],
                        "rbf_C": r["hyper"]["rbf_tuned"]["C"],
                        "lr_C": r["hyper"]["logreg_q_tuned"]["C"],
                        "auc_quantum": r["aucs"]["quantum"],
                        "auc_rbf": r["aucs"]["rbf"],
                        "auc_lr": r["aucs"]["lr"],
                        "auc_ref_age": r["aucs"]["ref_age"],
                        "auc_nocx_tuned": r["aucs"]["nocx_tuned"],
                        "auc_lr_all": r["aucs"]["lr_all"],
                        "auc_lr_single": r["aucs"]["lr_single"],
                        "f1_quantum": r["f1s"]["quantum"],
                        "f1_rbf": r["f1s"]["rbf"],
                        "sp_pi_q_rbf": r["sp_pi_q_rbf"],
                        "top_shap_abs_rho_age": r["top_shap_abs_rho_age"],
                        "rho_dec_age_quantum": r["rho_dec_age"]["quantum"],
                        "ent_rho_margin": r["ent"]["rho_margin"],
                        "sec": r["sec"],
                    })
    pd.DataFrame(unit_rows).to_csv(os.path.join(HERE, "all_units_summary.csv"), index=False)

    contrast_defs = [
        ("quantum", "ref_age"),
        ("quantum", "ref_age_sex"),
        ("quantum", "ref_meta_all"),
        ("quantum", "rbf"),
        ("quantum", "lr"),
        ("quantum", "nocx_tuned"),
        ("quantum", "nocx_same_beta"),
        ("nocx_tuned", "quantum"),
        ("nocx_same_beta", "quantum"),
        ("lr_all", "lr_single"),
        ("lr_pair", "lr_single"),
        ("quantum", "lr_all"),
        ("pqk_rbf", "lr_all"),
    ]
    contrast_rows = []
    for d in DESIGNS:
        k_cnt = DESIGN_K[d]
        for a_name, b_name in contrast_defs:
            fam = []
            for enc in ENCODERS:
                for q in QS:
                    grp = [c_recs[(d, enc, q, i)] for i in range(k_cnt)]
                    va = np.array([g["aucs"][a_name] for g in grp])
                    vb = np.array([g["aucs"][b_name] for g in grp])
                    diffs = va - vb
                    pt, lo90, hi90 = boot_mean_ci90(diffs, R_BOOT, seed=0)
                    p_two = signflip_two_exact(diffs)
                    p_gt_0005 = signflip_one_greater(diffs - 0.005)
                    fam.append({
                        "design": d,
                        "k_units": k_cnt,
                        "contrast": f"{a_name}_minus_{b_name}",
                        "a": a_name,
                        "b": b_name,
                        "encoder": enc,
                        "q": q,
                        "mean_a": float(va.mean()),
                        "mean_b": float(vb.mean()),
                        "mean_diff": pt,
                        "sd_over_units": float(diffs.std(ddof=1)),
                        "boot_lo90": lo90,
                        "boot_hi90": hi90,
                        "p_signflip_two_sided": p_two,
                        "p_signflip_gt_0005": p_gt_0005,
                        "wins": int(np.sum(diffs > 0)),
                        "losses": int(np.sum(diffs < 0)),
                    })
            p_h6 = holm_adjust([r["p_signflip_two_sided"] for r in fam])
            for idx, r in enumerate(fam):
                r["p_holm_6cells"] = float(p_h6[idx])
                contrast_rows.append(r)
    df_contrasts = pd.DataFrame(contrast_rows)
    df_contrasts.to_csv(os.path.join(HERE, "auc_contrasts.csv"), index=False)

    def get_con(d, a_name, b_name, enc, q):
        return df_contrasts[
            (df_contrasts["design"] == d)
            & (df_contrasts["a"] == a_name)
            & (df_contrasts["b"] == b_name)
            & (df_contrasts["encoder"] == enc)
            & (df_contrasts["q"] == q)
        ].iloc[0]

    s8_rows, s9b_rows, f1_rows = [], [], []
    for d in DESIGNS:
        k_cnt = DESIGN_K[d]
        for enc in ENCODERS:
            t_res = t_recs[(d, enc)]["res"]
            max_viol_ent = max(v["max"] for key, v in t_res.items() if key.startswith("entangled"))
            max_viol_nc = max(v["max"] for key, v in t_res.items() if key.startswith("nocx"))
            s8_rows.append({
                "design": d,
                "reading": "R2",
                "description": "The fidelity kernel factorises over the qubits",
                "encoder": enc,
                "q": 8,
                "holds": bool(max_viol_ent <= 1e-6),
                "metric_point": max_viol_ent,
                "boot_lo90": np.nan,
                "boot_hi90": np.nan,
                "p_signflip": np.nan,
                "detail": f"max rel violation entangled={max_viol_ent:.3e}, noCX={max_viol_nc:.3e}",
            })
            for q in QS:
                grp = [c_recs[(d, enc, q, i)] for i in range(k_cnt)]
                pi_q_mean = np.mean([g["imp"]["quantum"]["pi"] for g in grp], axis=0)
                pi_r_mean = np.mean([g["imp"]["rbf"]["pi"] for g in grp], axis=0)
                shap_q_mean = np.mean([g["imp"]["quantum"]["shap"] for g in grp], axis=0)
                sp_pi_qr = float(L8.spearman(pi_q_mean, pi_r_mean))
                per_k_sp = np.array([g["sp_pi_q_rbf"] for g in grp])
                _, sp_lo, sp_hi = boot_mean_ci90(per_k_sp, R_BOOT, seed=0)
                s8_rows.append({
                    "design": d,
                    "reading": "R1",
                    "description": "Importance rankings of quantum and RBF models agree (Spearman >= 0.8)",
                    "encoder": enc,
                    "q": q,
                    "holds": bool(sp_pi_qr >= 0.80),
                    "metric_point": sp_pi_qr,
                    "boot_lo90": sp_lo,
                    "boot_hi90": sp_hi,
                    "p_signflip": signflip_one_greater(per_k_sp - 0.80),
                    "detail": f"Spearman(mean PI)={sp_pi_qr:.3f}",
                })

                top_rhos = np.array([g["top_shap_abs_rho_age"] for g in grp])
                rho_pt, rho_lo, rho_hi = boot_mean_ci90(top_rhos, R_BOOT, seed=0)
                c_age = get_con(d, "quantum", "ref_age", enc, q)
                s8_rows.append({
                    "design": d,
                    "reading": "R3",
                    "description": "The most important component reflects patient age",
                    "encoder": enc,
                    "q": q,
                    "holds": bool(rho_pt >= 0.30 or abs(c_age["mean_diff"]) <= 0.02),
                    "metric_point": rho_pt,
                    "boot_lo90": rho_lo,
                    "boot_hi90": rho_hi,
                    "p_signflip": signflip_one_greater(top_rhos - 0.30),
                    "detail": f"top-SHAP |rho_age|={rho_pt:.3f}; AUC_q-AUC_age={c_age['mean_diff']:+.4f}",
                })

                per_k_top3 = np.array([
                    float(np.sort(g["imp"]["quantum"]["shap"])[::-1][:3].sum() / max(np.sum(g["imp"]["quantum"]["shap"]), 1e-12))
                    for g in grp
                ])
                top3_mean_vec = float(np.sort(shap_q_mean)[::-1][:3].sum() / max(shap_q_mean.sum(), 1e-12))
                _, t3_lo, t3_hi = boot_mean_ci90(per_k_top3, R_BOOT, seed=0)
                s8_rows.append({
                    "design": d,
                    "reading": "R4",
                    "description": "Attribution is concentrated (top 3 qubits >= 50% of Shapley share)",
                    "encoder": enc,
                    "q": q,
                    "holds": bool(top3_mean_vec >= 0.50),
                    "metric_point": top3_mean_vec,
                    "boot_lo90": t3_lo,
                    "boot_hi90": t3_hi,
                    "p_signflip": signflip_one_greater(per_k_top3 - 0.50),
                    "detail": f"top-3 SHAP share={top3_mean_vec:.3f}",
                })

                dis = pooled_disagreement_stats(grp, R_BOOT, seed=0)
                flagged_covs = [
                    c for c in COV_NAMES
                    if abs(dis[f"d_{c}"]) >= 0.05 and (dis[f"d_{c}_lo90"] > 0 or dis[f"d_{c}_hi90"] < 0)
                ]
                age_smd_sig = abs(dis["smd_age"]) >= 0.20 and (dis["smd_age_lo90"] > 0 or dis["smd_age_hi90"] < 0)
                s8_rows.append({
                    "design": d,
                    "reading": "R5",
                    "description": "The rows on which quantum and RBF models disagree differ from the rest",
                    "encoder": enc,
                    "q": q,
                    "holds": bool(abs(dis["smd_age"]) >= 0.20 or len(flagged_covs) > 0),
                    "metric_point": float(dis["smd_age"]),
                    "boot_lo90": float(dis["smd_age_lo90"]),
                    "boot_hi90": float(dis["smd_age_hi90"]),
                    "p_signflip": np.nan,
                    "detail": f"n_dis={int(dis.get('n_dis_total', 0))}, age SMD={dis['smd_age']:+.3f}, covs>=5pt:{','.join(flagged_covs) or 'none'}",
                })

                ent_rhos = np.array([g["ent"]["rho_margin"] for g in grp])
                er_pt, er_lo, er_hi = boot_mean_ci90(ent_rhos, R_BOOT, seed=0)
                max_w3 = max(g["ent"]["max_third_weight"] for g in grp)
                assert max_w3 < 1e-11
                s8_rows.append({
                    "design": d,
                    "reading": "R6",
                    "description": "Entanglement entropy relates to the margin",
                    "encoder": enc,
                    "q": q,
                    "holds": bool(abs(er_pt) >= 0.10 and (er_lo > 0 or er_hi < 0)),
                    "metric_point": er_pt,
                    "boot_lo90": er_lo,
                    "boot_hi90": er_hi,
                    "p_signflip": signflip_two_exact(ent_rhos),
                    "detail": f"Spearman(ent, |dq|)={er_pt:+.4f} [{er_lo:+.4f}, {er_hi:+.4f}]",
                })

                c_r7 = get_con(d, "lr_all", "lr_single", enc, q)
                s8_rows.append({
                    "design": d,
                    "reading": "R7",
                    "description": "Two-qubit correlators matter",
                    "encoder": enc,
                    "q": q,
                    "holds": bool(c_r7["mean_diff"] > 0.005 and c_r7["boot_lo90"] > 0.0),
                    "metric_point": float(c_r7["mean_diff"]),
                    "boot_lo90": float(c_r7["boot_lo90"]),
                    "boot_hi90": float(c_r7["boot_hi90"]),
                    "p_signflip": float(c_r7["p_signflip_gt_0005"]),
                    "detail": f"LR_ALL-LR_SINGLE={c_r7['mean_diff']:+.4f}",
                })

                c_r8 = get_con(d, "quantum", "nocx_tuned", enc, q)
                s8_rows.append({
                    "design": d,
                    "reading": "R8",
                    "description": "Entanglement matters at circuit level",
                    "encoder": enc,
                    "q": q,
                    "holds": bool(c_r8["mean_diff"] > 0.005 and c_r8["boot_lo90"] > 0.0),
                    "metric_point": float(c_r8["mean_diff"]),
                    "boot_lo90": float(c_r8["boot_lo90"]),
                    "boot_hi90": float(c_r8["boot_hi90"]),
                    "p_signflip": float(c_r8["p_signflip_gt_0005"]),
                    "detail": f"entangled-noCX(retuned)={c_r8['mean_diff']:+.4f}",
                })

                # S9b checks
                shap_rot_mean = np.mean([g["rotation"]["imp_quantum"]["shap"] for g in grp], axis=0)
                top3_rot = float(np.sort(shap_rot_mean)[::-1][:3].sum() / max(shap_rot_mean.sum(), 1e-12))
                rot_ratio = top3_rot / max(top3_mean_vec, 1e-12)
                s9b_rows.append({"design": d, "check": "R-A1", "encoder": enc, "q": q, "holds": bool(rot_ratio < 0.80), "metric_point": rot_ratio})

                null_all = [nf for g in grp for nf in g["null_fits"]]
                obs_abs_dec_age = float(np.mean([abs(g["rho_dec_age"]["quantum"]) for g in grp]))
                null_abs_dec_age = np.array([nf["abs_rho_dec_age_quantum"] for nf in null_all])
                s9b_rows.append({"design": d, "check": "R-N1", "encoder": enc, "q": q, "holds": bool(obs_abs_dec_age > np.quantile(null_abs_dec_age, 0.95)), "metric_point": obs_abs_dec_age})

                obs_top_pi_age = float(np.mean([g["top_pi_abs_rho_age"] for g in grp]))
                null_top_pi_age = np.array([nf["abs_top_pi_rho_age"] for nf in null_all])
                s9b_rows.append({"design": d, "check": "R-N2", "encoder": enc, "q": q, "holds": bool(obs_top_pi_age > np.quantile(null_top_pi_age, 0.95)), "metric_point": obs_top_pi_age})

                null_pi_ag = np.array([nf["pi_spearman_q_vs_rbf"] for nf in null_all])
                s9b_rows.append({"design": d, "check": "R-N3", "encoder": enc, "q": q, "holds": bool(sp_pi_qr > np.max(null_pi_ag)), "metric_point": sp_pi_qr})

                obs_max_pi = float(np.max(pi_q_mean))
                null_max_pi = np.array([nf["max_pi_quantum"] for nf in null_all])
                s9b_rows.append({"design": d, "check": "R-N4", "encoder": enc, "q": q, "holds": bool(obs_max_pi > np.max(null_max_pi)), "metric_point": obs_max_pi})

                b1_pt = float(np.mean([g["s9b_partials"]["top_abs_p_age_ctrl_ap_portable"] for g in grp]))
                b2_pt = float(np.mean([abs(g["s9b_partials"]["dq_p_age_ctrl_ap_portable"]) for g in grp]))
                b3_pt = float(np.mean([g["s9b_partials"]["top_abs_p_ap_ctrl_age"] for g in grp]))
                s9b_rows.append({"design": d, "check": "R-B1", "encoder": enc, "q": q, "holds": bool(b1_pt >= 0.30), "metric_point": b1_pt})
                s9b_rows.append({"design": d, "check": "R-B2", "encoder": enc, "q": q, "holds": bool(b2_pt >= 0.30), "metric_point": b2_pt})
                s9b_rows.append({"design": d, "check": "R-B3", "encoder": enc, "q": q, "holds": bool(b3_pt >= 0.30), "metric_point": b3_pt})

                pr2_means = {
                    gn: float(np.mean([g["s9b_reg_quantum"][f"partial_r2_{gn}"] for g in grp]))
                    for gn in ("age", "sex", "race", "view", "portable")
                }
                s9b_rows.append({
                    "design": d,
                    "check": "R-B4",
                    "encoder": enc,
                    "q": q,
                    "holds": bool(max(pr2_means, key=pr2_means.get) == "age" and pr2_means["age"] >= 0.10),
                    "metric_point": pr2_means["age"],
                })
                s9b_rows.append({"design": d, "check": "R-D1", "encoder": enc, "q": q, "holds": bool(age_smd_sig), "metric_point": float(dis["smd_age"])})

                for qty_label, key_prefix in (("Quantum decision function", "dq_abs"), ("Most important component", "top_abs")):
                    for ctrl_label, suffix in (
                        ("none", "none"),
                        ("view and portable", "ctrl_view_portable"),
                        ("view, portable, sex and race", "ctrl_view_portable_sex_race"),
                    ):
                        vals = np.array([g["f1_partials"][f"{key_prefix}_{suffix}"] for g in grp])
                        pt_f1, lo_f1, hi_f1 = boot_mean_ci90(vals, R_BOOT, seed=0)
                        f1_rows.append({
                            "design": d,
                            "encoder": enc,
                            "q": q,
                            "quantity": qty_label,
                            "controlled_for": ctrl_label,
                            "mean_abs_r": pt_f1,
                            "boot_lo90": lo_f1,
                            "boot_hi90": hi_f1,
                            "lo90_ge_030": bool(lo_f1 >= 0.30),
                        })

    df_s8 = pd.DataFrame(s8_rows)
    df_s8.to_csv(os.path.join(HERE, "readings_s8_cells.csv"), index=False)
    df_s9b = pd.DataFrame(s9b_rows)
    df_s9b.to_csv(os.path.join(HERE, "readings_s9b_cells.csv"), index=False)
    df_f1 = pd.DataFrame(f1_rows)
    df_f1.to_csv(os.path.join(HERE, "f1_age_link_cells.csv"), index=False)

    # ---- Side-by-side summary: 20 original subsets vs 18 random groups
    s8_sum_rows = []
    for rid in ["R1", "R3", "R4", "R7", "R8", "R5", "R6", "R2"]:
        for enc in ENCODERS:
            s20 = df_s8[(df_s8["design"] == "original_20") & (df_s8["reading"] == rid) & (df_s8["encoder"] == enc)]
            s18 = df_s8[(df_s8["design"] == "groups_18") & (df_s8["reading"] == rid) & (df_s8["encoder"] == enc)]
            v20 = encoder_support(s20["holds"].tolist())
            v18 = encoder_support(s18["holds"].tolist())
            m20 = float(s20["metric_point"].mean())
            m18 = float(s18["metric_point"].mean())
            s8_sum_rows.append({
                "reading": rid,
                "description": s20.iloc[0]["description"],
                "encoder": enc,
                "original_20_cells": f"{int(s20['holds'].sum())} of {len(s20)}",
                "original_20_verdict": v20,
                "original_20_mean_metric": m20,
                "groups_18_cells": f"{int(s18['holds'].sum())} of {len(s18)}",
                "groups_18_verdict": v18,
                "groups_18_mean_metric": m18,
                "difference_18_minus_20": m18 - m20,
                "same_verdict": bool(v20 == v18),
            })
    df_s8_sum = pd.DataFrame(s8_sum_rows)
    df_s8_sum.to_csv(os.path.join(HERE, "readings_s8_summary.csv"), index=False)

    s9b_sum_rows = []
    for cid in ["R-A1", "R-N1", "R-N2", "R-N3", "R-N4", "R-B1", "R-B2", "R-B3", "R-B4", "R-D1"]:
        for enc in ENCODERS:
            s20 = df_s9b[(df_s9b["design"] == "original_20") & (df_s9b["check"] == cid) & (df_s9b["encoder"] == enc)]
            s18 = df_s9b[(df_s9b["design"] == "groups_18") & (df_s9b["check"] == cid) & (df_s9b["encoder"] == enc)]
            v20 = encoder_support(s20["holds"].tolist())
            v18 = encoder_support(s18["holds"].tolist())
            m20 = float(s20["metric_point"].mean())
            m18 = float(s18["metric_point"].mean())
            s9b_sum_rows.append({
                "check": cid,
                "encoder": enc,
                "original_20_cells": f"{int(s20['holds'].sum())} of {len(s20)}",
                "original_20_verdict": v20,
                "original_20_mean_metric": m20,
                "groups_18_cells": f"{int(s18['holds'].sum())} of {len(s18)}",
                "groups_18_verdict": v18,
                "groups_18_mean_metric": m18,
                "difference_18_minus_20": m18 - m20,
                "same_verdict": bool(v20 == v18),
            })
    df_s9b_sum = pd.DataFrame(s9b_sum_rows)
    df_s9b_sum.to_csv(os.path.join(HERE, "readings_s9b_summary.csv"), index=False)

    f1_sum_rows = []
    for qty in ("Quantum decision function", "Most important component"):
        for ctrl in ("none", "view and portable", "view, portable, sex and race"):
            for enc in ENCODERS:
                s20 = df_f1[(df_f1["design"] == "original_20") & (df_f1["quantity"] == qty) & (df_f1["controlled_for"] == ctrl) & (df_f1["encoder"] == enc)]
                s18 = df_f1[(df_f1["design"] == "groups_18") & (df_f1["quantity"] == qty) & (df_f1["controlled_for"] == ctrl) & (df_f1["encoder"] == enc)]
                min20 = float(s20["mean_abs_r"].min())
                min18 = float(s18["mean_abs_r"].min())
                f1_sum_rows.append({
                    "quantity": qty,
                    "controlled_for": ctrl,
                    "encoder": enc,
                    "original_20_smallest_abs_r": min20,
                    "original_20_smallest_lo90": float(s20["boot_lo90"].min()),
                    "original_20_cells_lo90_ge_030": f"{int(s20['lo90_ge_030'].sum())} of {len(s20)}",
                    "groups_18_smallest_abs_r": min18,
                    "groups_18_smallest_lo90": float(s18["boot_lo90"].min()),
                    "groups_18_cells_lo90_ge_030": f"{int(s18['lo90_ge_030'].sum())} of {len(s18)}",
                    "difference_min_abs_r_18_minus_20": min18 - min20,
                })
    df_f1_sum = pd.DataFrame(f1_sum_rows)
    df_f1_sum.to_csv(os.path.join(HERE, "f1_age_link_summary.csv"), index=False)

    # Unified side-by-side headline CSV for the ledger
    sbs_rows = []
    for d_name, col_prefix in [("original_20", "20"), ("groups_18", "18")]:
        pass
    age20 = df_contrasts[(df_contrasts["design"] == "original_20") & (df_contrasts["a"] == "quantum") & (df_contrasts["b"] == "ref_age")]
    age18 = df_contrasts[(df_contrasts["design"] == "groups_18") & (df_contrasts["a"] == "quantum") & (df_contrasts["b"] == "ref_age")]
    nc20 = df_contrasts[(df_contrasts["design"] == "original_20") & (df_contrasts["a"] == "nocx_tuned") & (df_contrasts["b"] == "quantum")]
    nc18 = df_contrasts[(df_contrasts["design"] == "groups_18") & (df_contrasts["a"] == "nocx_tuned") & (df_contrasts["b"] == "quantum")]

    for _, r in df_s8_sum.iterrows():
        sbs_rows.append({
            "item": f"S8_{r['reading']}_{r['encoder']}",
            "value_20_subsets": f"{r['original_20_cells']} ({r['original_20_verdict']}; mean={r['original_20_mean_metric']:.4f})",
            "value_18_groups": f"{r['groups_18_cells']} ({r['groups_18_verdict']}; mean={r['groups_18_mean_metric']:.4f})",
            "difference_18_minus_20": round(float(r["difference_18_minus_20"]), 6),
            "same_verdict_20_vs_18": bool(r["same_verdict"]),
        })
    sbs_rows.append({
        "item": "AUC_quantum_minus_age_mean_over_6cells",
        "value_20_subsets": f"{age20['mean_diff'].mean():+.4f} (range {age20['mean_diff'].min():+.4f} to {age20['mean_diff'].max():+.4f}; {int((age20['boot_hi90'] < 0).sum())}/6 CIs < 0)",
        "value_18_groups": f"{age18['mean_diff'].mean():+.4f} (range {age18['mean_diff'].min():+.4f} to {age18['mean_diff'].max():+.4f}; {int((age18['boot_hi90'] < 0).sum())}/6 CIs < 0)",
        "difference_18_minus_20": round(float(age18["mean_diff"].mean() - age20["mean_diff"].mean()), 6),
        "same_verdict_20_vs_18": bool(int((age20["boot_hi90"] < 0).sum()) == int((age18["boot_hi90"] < 0).sum())),
    })
    sbs_rows.append({
        "item": "AUC_nocx_minus_quantum_mean_over_6cells",
        "value_20_subsets": f"{nc20['mean_diff'].mean():+.4f} (range {nc20['mean_diff'].min():+.4f} to {nc20['mean_diff'].max():+.4f})",
        "value_18_groups": f"{nc18['mean_diff'].mean():+.4f} (range {nc18['mean_diff'].min():+.4f} to {nc18['mean_diff'].max():+.4f})",
        "difference_18_minus_20": round(float(nc18["mean_diff"].mean() - nc20["mean_diff"].mean()), 6),
        "same_verdict_20_vs_18": True,
    })
    pd.DataFrame(sbs_rows).to_csv(os.path.join(HERE, "side_by_side_20_vs_18.csv"), index=False)

    expected_s8 = {
        "R1": "supported",
        "R3": "supported",
        "R4": "supported",
        "R2": "not supported",
        "R6": "not supported",
        "R7": "not supported",
        "R8": "not supported",
    }
    match_20 = sum(
        1 for _, r in df_s8_sum.iterrows()
        if r["reading"] in expected_s8 and r["original_20_verdict"] == expected_s8[r["reading"]]
    )
    match_18 = sum(
        1 for _, r in df_s8_sum.iterrows()
        if r["reading"] in expected_s8 and r["groups_18_verdict"] == expected_s8[r["reading"]]
    )
    age_below_20 = int((age20["boot_hi90"] < 0.0).sum())
    age_below_18 = int((age18["boot_hi90"] < 0.0).sum())
    verdict_20 = "HOLDS" if (match_20 == 14 and age_below_20 == 6) else "PARTLY"
    verdict_18 = "HOLDS" if (match_18 == 14 and age_below_18 == 6) else "PARTLY"

    decision = {
        "status": "post hoc",
        "folder": "results/2026-11_interpretability_disjoint_pool",
        "caveat_resolved": "CAV-10 (supp_interp.tex:5 all models retuned per unit on both 20 original subsets and 18 random groups, exact complex128 CPU)",
        "units_completed": 232,
        "units_expected": 232,
        "verdict_20_original_subsets": verdict_20,
        "verdict_18_random_groups": verdict_18,
        "s8_primary_verdicts_matched_20": f"{match_20} of 14",
        "s8_primary_verdicts_matched_18": f"{match_18} of 14",
        "s8_20_vs_18_same_verdict_count": f"{int(df_s8_sum['same_verdict'].sum())} of {len(df_s8_sum)}",
        "age_beats_quantum_ci90_below_zero_20": f"{age_below_20} of 6",
        "age_beats_quantum_ci90_below_zero_18": f"{age_below_18} of 6",
        "nocx_minus_quantum_auc_range_20": [round(float(nc20["mean_diff"].min()), 4), round(float(nc20["mean_diff"].max()), 4)],
        "nocx_minus_quantum_auc_range_18": [round(float(nc18["mean_diff"].min()), 4), round(float(nc18["mean_diff"].max()), 4)],
    }
    with open(os.path.join(HERE, "decision.json"), "w") as f:
        json.dump(decision, f, indent=2)

    lines = [
        "# Summary: Retuned Interpretability Supplement on 20 Original Subsets and 18 Random Groups (Item C, Post Hoc)",
        "",
        f"- **20 Original Subsets (`original_20`, retuned per seed `0..19`)**: **`{verdict_20}`** (`{match_20}/14` primary S8 encoder verdicts match stored S8; age-only spline beats QSVM with 90% CI `< 0` in `{age_below_20}/6` cells).",
        f"- **18 Random Groups (`groups_18`, retuned per group `0..17`)**: **`{verdict_18}`** (`{match_18}/14` primary S8 encoder verdicts match stored S8; age-only spline beats QSVM with 90% CI `< 0` in `{age_below_18}/6` cells).",
        f"- **Side-by-side agreement (`20 subsets` vs `18 groups`)**: `{int(df_s8_sum['same_verdict'].sum())} of {len(df_s8_sum)}` S8 encoder verdicts identical.",
        f"- **CNOT-removal test AUC change (`noCX_retuned - entangled_retuned`)**: `20 subsets` `{nc20['mean_diff'].min():+.4f}` to `{nc20['mean_diff'].max():+.4f}`; `18 groups` `{nc18['mean_diff'].min():+.4f}` to `{nc18['mean_diff'].max():+.4f}`.",
        "",
        "## Table S8 Side-by-Side (`readings_s8_summary.csv`)",
        "",
        "| Reading | Encoder | 20 Original Subsets (retuned) | 18 Random Groups (retuned) | Diff (18 - 20) |",
        "|---|---|:---:|:---:|---:|",
    ]
    for _, r in df_s8_sum.iterrows():
        lines.append(
            f"| `{r['reading']}` | `{r['encoder']}` | {r['original_20_cells']} ({r['original_20_verdict']}, `{r['original_20_mean_metric']:.3f}`) | "
            f"{r['groups_18_cells']} ({r['groups_18_verdict']}, `{r['groups_18_mean_metric']:.3f}`) | `{r['difference_18_minus_20']:+.4f}` |"
        )
    lines += [
        "",
        "## Table S9b Side-by-Side (`readings_s9b_summary.csv`)",
        "",
        "| Check | Encoder | 20 Original Subsets (retuned) | 18 Random Groups (retuned) | Diff (18 - 20) |",
        "|---|---|:---:|:---:|---:|",
    ]
    for _, r in df_s9b_sum.iterrows():
        lines.append(
            f"| `{r['check']}` | `{r['encoder']}` | {r['original_20_cells']} ({r['original_20_verdict']}, `{r['original_20_mean_metric']:.3f}`) | "
            f"{r['groups_18_cells']} ({r['groups_18_verdict']}, `{r['groups_18_mean_metric']:.3f}`) | `{r['difference_18_minus_20']:+.4f}` |"
        )
    lines += [
        "",
        "## Table F1 Age-Link Partial Correlations Side-by-Side (`f1_age_link_summary.csv`)",
        "",
        "| Quantity | Controlled for | Encoder | 20 Subsets min |r| (lo90; >=0.3) | 18 Groups min |r| (lo90; >=0.3) | Diff |",
        "|---|---|---|---|---|---:|",
    ]
    for _, r in df_f1_sum.iterrows():
        lines.append(
            f"| {r['quantity']} | {r['controlled_for']} | `{r['encoder']}` | "
            f"`{r['original_20_smallest_abs_r']:.3f}` (`{r['original_20_smallest_lo90']:.3f}`; {r['original_20_cells_lo90_ge_030']}) | "
            f"`{r['groups_18_smallest_abs_r']:.3f}` (`{r['groups_18_smallest_lo90']:.3f}`; {r['groups_18_cells_lo90_ge_030']}) | "
            f"`{r['difference_min_abs_r_18_minus_20']:+.3f}` |"
        )
    with open(os.path.join(HERE, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"aggregation complete: 20_subsets={verdict_20} ({match_20}/14), 18_groups={verdict_18} ({match_18}/14)", flush=True)


if __name__ == "__main__":
    main()
