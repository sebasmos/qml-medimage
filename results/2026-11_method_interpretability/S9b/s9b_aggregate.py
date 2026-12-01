#!/usr/bin/env python
"""S9b aggregation: rotation and null tables from parts/, precision check, and the fixed readings of RUNBOOK_S9b.md (including those computed by s9b_cpu.py).
Writes rotation_cells.csv, null_cells.csv, precision_check.csv, readings_S9b.md.  Aggregates only."""
import glob, json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); PAR = os.path.abspath(os.path.join(HERE, ".."))
ENCS = ["rad-dino", "medsiglip"]; QS = [8, 12, 16]; NS = [2000, 8000]; DRAWS = 5
from scipy.stats import spearmanr


def top3(shap):
    s = np.sort(np.asarray(shap))[::-1]
    return float(s[:3].sum() / s.sum())


def sp(a, b):
    return float(spearmanr(a, b)[0])


def verdict(flags):
    flags = list(flags)
    return "supported" if all(flags) else ("not supported" if not any(flags) else "mixed")


def jl(p):
    return json.load(open(p))


def rotation():
    rows = []
    for enc in ENCS:
        for q in QS:
            for N in NS:
                R = [jl(f"{HERE}/parts/R_{enc}_{q}_{N}_{d}.json") for d in range(DRAWS)]; F = [jl(f"{PAR}/parts/F_{enc}_{q}_{N}_{d}.json") for d in range(DRAWS)]
                row = dict(enc=enc, q=q, N=N, uniform_top3=3 / q)
                for m in ("quantum", "rbf"):
                    u = np.mean([top3(f["imp"][m]["shap"]) for f in F]); r = np.mean([top3(x["imp"][m]["shap"]) for x in R])
                    row.update({f"top3_unrot_{m}": u, f"top3_rot_{m}": r, f"ratio_{m}": r / u, f"pca_order_effect_{m}": bool(r < 0.8 * u),
                                f"auc_unrot_{m}": np.mean([x["auc_s8"][m] for x in R]), f"auc_rot_{m}": np.mean([x["auc"][m] for x in R])})
                row["auc_rot_minus_unrot_quantum"] = row["auc_rot_quantum"] - row["auc_unrot_quantum"]
                order = -np.arange(q)
                row["sp_pi_q_vs_rbf_rot"] = float(np.mean([sp(x["imp"]["quantum"]["pi"], x["imp"]["rbf"]["pi"]) for x in R]))
                row["sp_pi_q_vs_rbf_unrot"] = float(np.mean([sp(f["imp"]["quantum"]["pi"], f["imp"]["rbf"]["pi"]) for f in F]))
                row["sp_pi_q_vs_order_rot"] = float(np.mean([sp(x["imp"]["quantum"]["pi"], order) for x in R]))
                row["sp_pi_q_vs_order_unrot"] = float(np.mean([sp(f["imp"]["quantum"]["pi"], order) for f in F]))
                row["max_abs_rho_age_rot_comp"] = float(np.mean([np.max(np.abs(x["comp"]["rho_age"])) for x in R]))
                row["max_share_shap_rot_quantum"] = float(np.mean([np.max(x["imp"]["quantum"]["shap"]) / np.sum(x["imp"]["quantum"]["shap"]) for x in R]))
                row["max_share_shap_unrot_quantum"] = float(np.mean([np.max(f["imp"]["quantum"]["shap"]) / np.sum(f["imp"]["quantum"]["shap"]) for f in F]))
                row["gate_identity_max"] = float(max(x["gate_identity"] for x in R))
                rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(f"{HERE}/rotation_cells.csv", index=False); return df


def null():
    rows = []
    for enc in ENCS:
        for q in QS:
            for N in NS:
                Nn = [jl(f"{HERE}/parts/N_{enc}_{q}_{N}_{d}.json") for d in range(DRAWS)]; F = [jl(f"{PAR}/parts/F_{enc}_{q}_{N}_{d}.json") for d in range(DRAWS)]
                fits = [(n, f) for n in Nn for f in n["fits"]]
                nul_rho = np.array([abs(f["quantum"]["rho_dec_age"]) for _, f in fits])
                nul_rho_r = np.array([abs(f["rbf"]["rho_dec_age"]) for _, f in fits])
                nul_top = np.array([abs(n["rho_age_comp"][f["quantum"]["top_pi"]]) for n, f in fits])
                nul_agr = np.array([sp(f["quantum"]["pi"], f["rbf"]["pi"]) for _, f in fits])
                nul_maxpi = np.array([max(f["quantum"]["pi"]) for _, f in fits])
                nul_auc = np.array([f["quantum"]["auc"] for _, f in fits])
                obs_rho = float(np.mean([abs(f["rho_dec_age"]["quantum"]) for f in F]))
                obs_top = float(np.mean([abs(f["comp"]["rho_age"][int(np.argmax(f["imp"]["quantum"]["pi"]))]) for f in F]))
                obs_agr = float(np.mean([sp(f["imp"]["quantum"]["pi"], f["imp"]["rbf"]["pi"]) for f in F]))
                obs_maxpi = float(np.mean([max(f["imp"]["quantum"]["pi"]) for f in F]))
                row = dict(enc=enc, q=q, N=N, n_null=len(fits), null_auc_mean=float(nul_auc.mean()), null_auc_min=float(nul_auc.min()), null_auc_max=float(nul_auc.max()))
                for nm, ob, nu in (("rho_dec_age", obs_rho, nul_rho), ("top_comp_rho_age", obs_top, nul_top), ("pi_agreement", obs_agr, nul_agr), ("max_pi", obs_maxpi, nul_maxpi)):
                    row.update({f"{nm}_obs": ob, f"{nm}_null_min": float(nu.min()), f"{nm}_null_median": float(np.median(nu)), f"{nm}_null_q95": float(np.quantile(nu, 0.95)), f"{nm}_null_max": float(nu.max())})
                row["rbf_rho_dec_age_null_q95"] = float(np.quantile(nul_rho_r, 0.95))
                row["N1"] = bool(obs_rho > row["rho_dec_age_null_q95"]); row["N2"] = bool(obs_top > row["top_comp_rho_age_null_q95"])
                row["N3"] = bool(obs_agr > row["pi_agreement_null_max"]); row["N4"] = bool(obs_maxpi > row["max_pi_null_max"])
                rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(f"{HERE}/null_cells.csv", index=False); return df


def precision():
    rows = [jl(f) for f in sorted(glob.glob(f"{HERE}/parts/X_*.json"))]
    df = pd.DataFrame(rows).drop(columns=["stage"]); df["ok"] = (df.auc_diff.abs() <= 5e-4) & (df.sign_flip_share <= 0.005)
    df.to_csv(f"{HERE}/precision_check.csv", index=False); return df


def cells_verdict(df, col):
    return {enc: verdict(df[df.enc == enc][col]) for enc in ENCS}


def main():
    out = ["# S9b readings (fixed in RUNBOOK_S9b.md)", "", "supported = holds in all 6 (q, N) cells of an encoder, mixed = some, not supported = none.", ""]
    rot = rotation(); nl = null(); px = precision()
    out += ["## R-A1 random rotation: concentration of Shapley share (top 3 qubits) is a PCA-order effect if rotated < 0.80 x unrotated", ""]
    for m in ("quantum", "rbf"):
        out.append(f"* {m}: " + "; ".join(f"{e} {v}" for e, v in cells_verdict(rot, f"pca_order_effect_{m}").items()) + ("  (primary)" if m == "quantum" else "  (A1b, not part of the verdict)"))
    for _, r in rot.iterrows():
        out.append(f"  - {r.enc} q={r.q} N={r.N}: top-3 share unrotated {r.top3_unrot_quantum:.3f}, rotated {r.top3_rot_quantum:.3f}, ratio {r.ratio_quantum:.2f} ({'EFFECT' if r.pca_order_effect_quantum else 'no'}); RBF {r.top3_unrot_rbf:.3f} to {r.top3_rot_rbf:.3f}; "
                   f"AUC unrotated {r.auc_unrot_quantum:.4f} rotated {r.auc_rot_quantum:.4f}; Spearman PI quantum vs RBF rotated {r.sp_pi_q_vs_rbf_rot:.3f} (unrotated {r.sp_pi_q_vs_rbf_unrot:.3f}); PI vs component order rotated {r.sp_pi_q_vs_order_rot:+.2f} (unrotated {r.sp_pi_q_vs_order_unrot:+.2f}); "
                   f"largest component Shapley share {r.max_share_shap_unrot_quantum:.3f} to {r.max_share_shap_rot_quantum:.3f}")
    out += ["", "## R-N label-permutation null (20 null fits per cell; observed = draw mean of S8)", ""]
    for k, lab in (("N1", "|rho(decision, age)| above null 95th percentile"), ("N2", "top-PI component |rho_age| above null 95th percentile"), ("N3", "PI agreement quantum vs RBF above null maximum"), ("N4", "max PI above null maximum")):
        out.append(f"* R-{k} ({lab}): " + "; ".join(f"{e} {v}" for e, v in cells_verdict(nl, k).items()))
    for _, r in nl.iterrows():
        out.append(f"  - {r.enc} q={r.q} N={r.N}: null AUC {r.null_auc_min:.3f} to {r.null_auc_max:.3f}; |rho dec-age| obs {r.rho_dec_age_obs:.3f} vs null median {r.rho_dec_age_null_median:.3f}, q95 {r.rho_dec_age_null_q95:.3f}, max {r.rho_dec_age_null_max:.3f} ({r.N1}); "
                   f"top comp |rho_age| obs {r.top_comp_rho_age_obs:.3f} vs null q95 {r.top_comp_rho_age_null_q95:.3f} ({r.N2}); PI agreement obs {r.pi_agreement_obs:.3f} vs null median {r.pi_agreement_null_median:.3f}, max {r.pi_agreement_null_max:.3f} ({r.N3}); max PI obs {r.max_pi_obs:.4f} vs null max {r.max_pi_null_max:.4f} ({r.N4})")
    out += ["", "## R-X1 precision: complex64 adequate if every task has |AUC diff| <= 5e-4 and sign flips <= 0.5 percent", ""]
    out.append(f"* all {len(px)} tasks ok: {bool(px.ok.all())}")
    for _, r in px.iterrows():
        out.append(f"  - {r.enc} q={r.q} N={r.N}: AUC c128 {r.auc_c128:.5f} c64 {r.auc_c64:.5f} diff {r.auc_diff:+.2e}; sign flips {r.sign_flip_share:.4f}; max |dec diff| {r.max_abs_dec_diff:.2e} (sd {r.dec_sd:.2f}); disagreement set c64 {r.set_c64} c128 {r.set_c128} overlap {r.set_overlap}; c128 vs S5 AUC {r.gate_c128_vs_s5:.1e}; {'ok' if r.ok else 'NOT ok'}")
    # (b)
    pc = pd.read_csv(f"{HERE}/partial_cells.csv"); rg = pd.read_csv(f"{HERE}/regression_cells.csv")
    def pick(x, s):
        d = pc[(pc.x == x) & (pc.stat == s)].set_index(["enc", "q", "N"]); return d
    b1, b2, b3 = pick("top_component", "p_age_ctrl_ap_portable"), pick("decision_quantum", "p_age_ctrl_ap_portable"), pick("top_component", "p_ap_ctrl_age")
    cells = [(e, q, N) for e in ENCS for q in QS for N in NS]
    tab = pd.DataFrame(index=pd.MultiIndex.from_tuples(cells, names=["enc", "q", "N"]))
    tab["B1"] = b1.point.abs() >= 0.3; tab["B2"] = b2.point.abs() >= 0.3; tab["B3"] = b3.point.abs() >= 0.3
    g = rg[(rg.score == "quantum") & (rg.age_term == "linear") & rg.stat.str.startswith("partial_r2_")].pivot_table(index=["enc", "q", "N"], columns="stat", values="point")
    tab["B4"] = (g.idxmax(axis=1) == "partial_r2_age") & (g["partial_r2_age"] >= 0.10); tab = tab.reset_index()
    out += ["", "## (b) partial correlations and regression", ""]
    for k, lab in (("B1", "top component age link survives control of AP and portable: |partial| >= 0.3"), ("B2", "decision function age link survives control: |partial| >= 0.3"), ("B3", "top component carried by view: |partial(AP | age)| >= 0.3"), ("B4", "age has the largest partial R2 and >= 0.10")):
        out.append(f"* R-{k} ({lab}): " + "; ".join(f"{e} {v}" for e, v in cells_verdict(tab, k).items()))
    claim = {e: all(verdict(tab[tab.enc == e][k]) == "supported" for k in ("B1", "B2", "B4")) for e in ENCS}
    out.append("* 'The model mostly reads age' (R-B1 and R-B2 and R-B4 all supported): " + "; ".join(f"{e} {'supported' if v else 'not supported'}" for e, v in claim.items()))
    for e, q, N in cells:
        t = tab[(tab.enc == e) & (tab.q == q) & (tab.N == N)].iloc[0]
        def f(d, s, who):
            r = d.loc[(e, q, N)]; return f"{r.point:+.3f} [{r.lo90:+.3f}, {r.hi90:+.3f}]"
        z = lambda x, s: pc[(pc.enc == e) & (pc.q == q) & (pc.N == N) & (pc.x == x) & (pc.stat == s)].iloc[0]
        def zz(x, s):
            r = z(x, s); return f"{r.point:+.3f} [{r.lo90:+.3f}, {r.hi90:+.3f}]"
        pr = rg[(rg.enc == e) & (rg.q == q) & (rg.N == N) & (rg.score == "quantum") & (rg.age_term == "linear")].set_index("stat")
        pr_txt = ", ".join(f"{v} {pr.loc['partial_r2_' + v].point:.3f}" for v in ("age", "sex", "race", "view", "portable"))
        out.append(f"  - {e} q={q} N={N}: top comp |zero-order age| {zz('top_component', 'zero_age')}, partial age|AP,portable {zz('top_component', 'p_age_ctrl_ap_portable')}, partial AP|age {zz('top_component', 'p_ap_ctrl_age')}; "
                   f"decision zero-order age {zz('decision_quantum', 'zero_age')}, partial age|AP,portable {zz('decision_quantum', 'p_age_ctrl_ap_portable')}, partial AP|age {zz('decision_quantum', 'p_ap_ctrl_age')}; "
                   f"regression R2 {pr.loc['r2_full'].point:.3f}, partial R2: {pr_txt}; B1 {t.B1} B2 {t.B2} B3 {t.B3} B4 {t.B4}")
    # (c)
    rc = pd.read_csv(f"{HERE}/ref_contrasts.csv"); rt = pd.read_csv(f"{HERE}/ref_table.csv")
    out += ["", "## (c) age-only against full-embedding fairness, N = 36,837, same 6,000 test rows", ""]
    for e in ENCS:
        c1 = rc[(rc.enc == e) & (rc.a == "quantum_S7") & (rc.b == "age_only")].iloc[0]; c2 = rc[(rc.enc == e) & (rc.a == "quantum_S7") & (rc.b == "age_sex_view")].iloc[0]
        out.append(f"* {e}: R-C1 (S7 quantum beats age only) {'supported' if c1.lo90 > 0 else 'not supported'}: {c1.auc_a:.4f} - {c1.auc_b:.4f} = {c1.gap:+.4f} [{c1.lo90:+.4f}, {c1.hi90:+.4f}]; R-C2 (beats age + sex + view) {'supported' if c2.lo90 > 0 else 'not supported'}: {c2.auc_b:.4f}, gap {c2.gap:+.4f} [{c2.lo90:+.4f}, {c2.hi90:+.4f}]")
    out += ["", "| encoder | model | AUC | source |", "|---|---|---|---|"] + [f"| {r.enc} | {r.model} | {r.auc:.4f} | {r.source} |" for _, r in rt.iterrows()]
    out += ["", "| encoder | a minus b | AUC a | AUC b | gap | 90% interval |", "|---|---|---|---|---|---|"] + [f"| {r.enc} | {r.a} - {r.b} | {r.auc_a:.4f} | {r.auc_b:.4f} | {r.gap:+.4f} | [{r.lo90:+.4f}, {r.hi90:+.4f}] |" for _, r in rc.iterrows()]
    # (d)
    dg = pd.read_csv(f"{HERE}/disagree_cells.csv")
    dg["D1"] = (dg.pooled_size >= 300) & (dg.smd_age.abs() >= 0.2) & ((dg.smd_age_lo90 > 0) | (dg.smd_age_hi90 < 0)) & (dg.ks_age > dg.ks_null95)
    out += ["", "## (d) R-D1 stricter disagreement test (pooled over 5 draws)", "", "* " + "; ".join(f"{e} {v}" for e, v in cells_verdict(dg, "D1").items())]
    for _, r in dg.iterrows():
        out.append(f"  - {r.enc} q={r.q} N={r.N}: pooled size {r.pooled_size} ({r.unique_patients} patients); age SMD {r.smd_age:+.3f} [{r.smd_age_lo90:+.3f}, {r.smd_age_hi90:+.3f}]; KS {r.ks_age:.3f} [{r.ks_age_lo90:.3f}, {r.ks_age_hi90:.3f}] vs null q95 {r.ks_null95:.3f}; "
                   f"mean age set {r.age_mean_set:.1f} vs complement {r.age_mean_comp:.1f}; SMD sex {r.smd_sex_f:+.3f}, AP {r.smd_ap:+.3f}, portable {r.smd_portable:+.3f}; {'MEETS' if r.D1 else 'does not meet'}")
    open(f"{HERE}/readings_S9b.md", "w").write("\n".join(out) + "\n"); tab.to_csv(f"{HERE}/partial_readings_cells.csv", index=False); dg.to_csv(f"{HERE}/disagree_cells.csv", index=False)
    print("\n".join(out[:12]))


if __name__ == "__main__":
    main()
