#!/usr/bin/env python
"""
nz_to_aggregate.py -- results/2026-11_noise_v3_train_only: aggregate all 60 tasks (60 M_ + 60 K_
CSVs) into the exact tables of results/2026-11_noise_v3 (including Amendment 2 follow-up tables),
and compare every N1 and N2 verdict against stored T.
"""
import argparse
import glob
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
STORED = os.path.join(REPO, "results", "2026-11_noise_v3")
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

_spec = importlib.util.spec_from_file_location("nz_agg_orig", os.path.join(STORED, "nz_aggregate.py"))
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)
from qml_exact import svm  # noqa: E402


def load_parts(parts_dir):
    m_files = sorted(glob.glob(os.path.join(parts_dir, "M_*.csv")))
    k_files = sorted(glob.glob(os.path.join(parts_dir, "K_*.csv")))
    if not m_files or not k_files:
        raise SystemExit(f"Missing M_ or K_ parts in {parts_dir}")
    M = pd.concat([pd.read_csv(f) for f in m_files], ignore_index=True)
    K = pd.concat([pd.read_csv(f) for f in k_files], ignore_index=True)
    return M, K


def compute_all_tables(M, K):
    # Replicates (exclude gate rows)
    rep = M[M["level"] != "gate"].copy()
    rep["key"] = rep["arm"] + "|" + rep["level"] + "|" + rep["mode"] + "|" + rep["proj"]

    # Per-seed mean over replicates
    grp = ["model", "q", "seed", "arm", "level", "mode", "proj", "key"]
    ps = rep.groupby(grp, as_index=False).agg(
        n_rep=("rep", "count"),
        test_f1=("test_f1", "mean"),
        test_auc=("test_auc", "mean"),
        test_f1_rep_sd=("test_f1", lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
        test_auc_rep_sd=("test_auc", lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
        collapse_share=("collapse", "mean"),
        capped_share=("capped", "mean") if "capped" in rep else ("collapse", lambda s: 0.0),
        n_train=("n_train", "first"),
        n_test=("n_test", "first"),
        train_pos=("train_pos", "first"),
        test_pos=("test_pos", "first"),
        hyperparams=("hyperparams", "first"),
    )

    # Cell summary
    cs = ps.groupby(["model", "q", "arm", "level", "mode", "proj", "key"], as_index=False).agg(
        n_seeds=("seed", "count"),
        f1_mean=("test_f1", "mean"),
        f1_sd=("test_f1", "std"),
        auc_mean=("test_auc", "mean"),
        auc_sd=("test_auc", "std"),
        collapse_share=("collapse_share", "mean"),
        capped_share=("capped_share", "mean"),
    )

    # Contrasts: A (vs noiseless exact q|noiseless|exp|raw) and B (vs rbf_cv)
    q_arms = sorted(ps[ps["arm"] == "q"]["key"].unique())
    rbf_key = "rbf_cv|classical|features|none"
    cells = [(m, q) for m in A.ENCODERS for q in A.QS]
    crows = []
    for metric in A.METRICS:
        for contrast, ref_key in [("vs_noiseless", A.REF), ("vs_rbf_cv", rbf_key)]:
            for k in q_arms:
                if contrast == "vs_noiseless" and k == A.REF:
                    continue
                arm, lv, md, pj = k.split("|")
                fam_rows = []
                for m, q in cells:
                    a = ps[(ps["model"] == m) & (ps["q"] == q) & (ps["key"] == k)].set_index("seed")[metric].sort_index()
                    b = ps[(ps["model"] == m) & (ps["q"] == q) & (ps["key"] == ref_key)].set_index("seed")[metric].sort_index()
                    idx = a.index.intersection(b.index)
                    pr = A.paired_row(a.loc[idx], b.loc[idx])
                    d = (a.loc[idx] - b.loc[idx]).values
                    fam_rows.append(dict(
                        contrast=contrast, metric=metric, model=m, q=int(q),
                        level=lv, mode=md, proj=pj, arm_key=k, ref_key=ref_key,
                        delta_min=float(d.min()), delta_max=float(d.max()),
                        **pr,
                    ))
                ph = A.holm([r["p_signflip"] for r in fam_rows])
                for r, p in zip(fam_rows, ph):
                    r["p_holm"] = float(p)
                    r["reading"] = A.n1_label(r) if contrast == "vs_noiseless" else A.n2_label(r)
                    crows.append(r)
    con = pd.DataFrame(crows)

    # Reading N1 summary
    n1_rows = []
    for (metric, lv, md, pj), g in con[con["contrast"] == "vs_noiseless"].groupby(["metric", "level", "mode", "proj"]):
        def names(lbl):
            return "; ".join(f"{A.ENC_NAME[r.model]} q {int(r.q)}" for r in g[g["reading"] == lbl].itertuples())
        n1_rows.append(dict(
            metric=metric, level=lv, mode=md, proj=pj, n_cells=len(g),
            delta_mean_over_cells=float(g["delta_mean"].mean()),
            delta_min_cell=float(g["delta_mean"].min()),
            delta_max_cell=float(g["delta_mean"].max()),
            p_holm_min=float(g["p_holm"].min()),
            n_degraded=int((g["reading"] == "degraded").sum()), cells_degraded=names("degraded"),
            n_improved=int((g["reading"] == "improved").sum()), cells_improved=names("improved"),
            n_unchanged_within_002=int((g["reading"] == "unchanged within 0.02").sum()), cells_unchanged_within_002=names("unchanged within 0.02"),
            n_not_resolved=int((g["reading"] == "not resolved").sum()), cells_not_resolved=names("not resolved"),
        ))
    rN1 = pd.DataFrame(n1_rows)

    # Reading N2 summary
    n2_rows = []
    for (metric, lv, md, pj), g in con[con["contrast"] == "vs_rbf_cv"].groupby(["metric", "level", "mode", "proj"]):
        def names(lbl):
            return "; ".join(f"{A.ENC_NAME[r.model]} q {int(r.q)}" for r in g[g["reading"] == lbl].itertuples())
        n2_rows.append(dict(
            metric=metric, level=lv, mode=md, proj=pj, n_cells=len(g),
            delta_mean_over_cells=float(g["delta_mean"].mean()),
            delta_min_cell=float(g["delta_mean"].min()),
            delta_max_cell=float(g["delta_mean"].max()),
            p_holm_min=float(g["p_holm"].min()),
            n_behind=int((g["reading"] == "behind").sum()), cells_behind=names("behind"),
            n_ahead=int((g["reading"] == "ahead").sum()), cells_ahead=names("ahead"),
            n_no_diff=int((g["reading"] == "no detectable difference").sum()),
        ))
    rN2 = pd.DataFrame(n2_rows)

    # Reading N3 kernel change
    kcols = [
        "train_offdiag_mean", "train_diag_mean", "train_offdiag_mean_abs_diff", "train_offdiag_max_abs_diff",
        "train_offdiag_mean_signed_diff", "test_mean_abs_diff", "gate_only_train_offdiag_mean_abs_diff",
        "gate_only_train_diag_mean", "affine_slope", "affine_intercept", "affine_r2",
        "shots_mean_abs_err_offdiag", "min_eig_exp", "eff_rank_exp", "sim_sec_per_1000_pairs",
    ]
    n3_rows = []
    for grp_m in [A.ENCODERS[0], A.ENCODERS[1], "both"]:
        sub = K if grp_m == "both" else K[K["model"] == grp_m]
        for (q, lv), g in sub.groupby(["q", "level"]):
            r = dict(model=grp_m, q=int(q), level=lv, n_seeds=len(g))
            for c in kcols:
                r[c] = float(g[c].mean()) if (c in g and g[c].notna().any()) else np.nan
            n3_rows.append(r)
    rN3 = pd.DataFrame(n3_rows)

    # Followup Amendment 2 tables (exact nz_followup.py logic)
    sd_rows = []
    for metric in A.METRICS:
        for lv in ["noiseless", "half", "base", "double"]:
            d = rep[(rep["arm"] == "q") & (rep["level"] == lv) & (rep["mode"] == "shots") & (rep["proj"] == "psd")]
            diffs, per_idx = [], []
            for m, q in cells:
                ref = ps[(ps["model"] == m) & (ps["q"] == q) & (ps["key"] == A.REF)].set_index("seed")[metric].sort_index()
                g = d[(d["model"] == m) & (d["q"] == q)]
                diffs.append(g[metric].to_numpy() - ref.reindex(g["seed"]).to_numpy())
            diffs = np.concatenate(diffs)
            for r_i in sorted(d["rep"].unique()):
                fam = []
                for m, q in cells:
                    ref = ps[(ps["model"] == m) & (ps["q"] == q) & (ps["key"] == A.REF)].set_index("seed")[metric].sort_index()
                    a = d[(d["model"] == m) & (d["q"] == q) & (d["rep"] == r_i)].set_index("seed")[metric].sort_index()
                    idx = a.index.intersection(ref.index)
                    fam.append(A.paired_row(a.loc[idx], ref.loc[idx]))
                ph = A.holm([f["p_signflip"] for f in fam])
                per_idx.append([A.n1_label({**f, "p_holm": p}) for f, p in zip(fam, ph)])
            lab = [x for row in per_idx for x in row]
            sd_rows.append(dict(
                metric=metric, level=lv, mode="shots", proj="psd", n_cells=len(cells),
                n_seed_draws=int(len(diffs)), mean_abs_change=float(np.abs(diffs).mean()),
                sd_change=float(diffs.std(ddof=1)), max_abs_change=float(np.abs(diffs).max()),
                share_abs_change_above_002=float((np.abs(diffs) > A.MARGIN).mean()),
                n_draw_indices=len(per_idx),
                n_draw_indices_all_cells_unchanged=int(sum(all(x == "unchanged within 0.02" for x in row) for row in per_idx)),
                cell_readings_unchanged=int(sum(x == "unchanged within 0.02" for x in lab)),
                cell_readings_not_resolved=int(sum(x == "not resolved" for x in lab)),
                cell_readings_degraded=int(sum(x == "degraded" for x in lab)),
                cell_readings_improved=int(sum(x == "improved" for x in lab)),
            ))
    fu_sd = pd.DataFrame(sd_rows)

    lin_key = "linear_bal|classical|features|none"
    qkeys = [("noiseless", "exp", "raw")] + [(lv, md, "psd") for lv in A.LEVELS for md in ("exp", "shots")]
    lin_rows = []
    for metric in A.METRICS:
        for lv, md, pj in qkeys:
            k = f"q|{lv}|{md}|{pj}"
            fam = []
            for m, q in cells:
                a = ps[(ps["model"] == m) & (ps["q"] == q) & (ps["key"] == k)].set_index("seed")[metric].sort_index()
                b = ps[(ps["model"] == m) & (ps["q"] == q) & (ps["key"] == lin_key)].set_index("seed")[metric].sort_index()
                idx = a.index.intersection(b.index)
                fam.append(dict(metric=metric, model=m, q=int(q), level=lv, mode=md, proj=pj, **A.paired_row(a.loc[idx], b.loc[idx])))
            ph = A.holm([f["p_signflip"] for f in fam])
            for f, p in zip(fam, ph):
                f["p_holm"] = float(p)
                f["reading"] = A.n2_label(f)
                lin_rows.append(f)
    fu_lin = pd.DataFrame(lin_rows)

    # RBF grid edge shares + operating level facts
    rbf_rows = ps[ps["key"] == rbf_key]
    c_max = max(svm.RBF_GRID["C"])
    g_nums = [g for g in svm.RBF_GRID["gamma"] if isinstance(g, (int, float))]
    g_min = min(g_nums)
    n_cmax = n_gmin = n_corner = n_any = 0
    for hp in rbf_rows["hyperparams"].astype(str):
        parts_hp = dict(kv.split("=") for kv in hp.split(";") if "=" in kv)
        c_val = float(parts_hp["C"])
        g_raw = parts_hp["gamma"]
        is_cmax = abs(c_val - c_max) < 1e-12
        is_gmin = (g_raw != "scale") and (abs(float(g_raw) - g_min) < 1e-12)
        n_cmax += int(is_cmax)
        n_gmin += int(is_gmin)
        n_corner += int(is_cmax and is_gmin)
        n_any += int(is_cmax or is_gmin)
    prev = float((rbf_rows["test_pos"] / rbf_rows["n_test"]).mean())
    fu_facts = pd.DataFrame([
        {"item": "test_prevalence", "value": prev},
        {"item": "all_positive_f1", "value": 2 * prev / (1 + prev)},
        {"item": "rbf_cv_n_tasks", "value": int(len(rbf_rows))},
        {"item": "rbf_cv_n_cmax", "value": n_cmax},
        {"item": "rbf_cv_n_gmin", "value": n_gmin},
        {"item": "rbf_cv_n_corner", "value": n_corner},
        {"item": "rbf_cv_n_any_edge", "value": n_any},
    ])

    return rep, ps, cs, con, K, rN1, rN2, rN3, fu_sd, fu_lin, fu_facts


def evaluate(M, K, out_dir=None):
    rep, ps, cs, con, K_df, rN1, rN2, rN3, fu_sd, fu_lin, fu_facts = compute_all_tables(M, K)

    con_t = pd.read_csv(os.path.join(STORED, "contrasts.csv"))
    # Align contrast names between stored contrasts.csv and ours
    # Inspect stored contrast labels to match cleanly
    cmap = {}
    for cval in con_t["contrast"].unique():
        if "noise" in str(cval) or "noiseless" in str(cval) or cval == "A":
            cmap[cval] = "vs_noiseless"
        elif "rbf" in str(cval) or cval == "B":
            cmap[cval] = "vs_rbf_cv"
    con_t2 = con_t.copy()
    if cmap:
        con_t2["contrast_norm"] = con_t2["contrast"].map(lambda x: cmap.get(x, x))
    else:
        con_t2["contrast_norm"] = con_t2["contrast"]

    m = con.merge(
        con_t2[["contrast_norm", "metric", "model", "q", "level", "mode", "proj", "delta_mean", "p_holm", "reading"]],
        left_on=["contrast", "metric", "model", "q", "level", "mode", "proj"],
        right_on=["contrast_norm", "metric", "model", "q", "level", "mode", "proj"],
        suffixes=("_to", "_t"),
    )
    vrows = []
    for _, r in m.iterrows():
        vrows.append(dict(
            contrast=r["contrast"], metric=r["metric"], model=r["model"], q=int(r["q"]),
            level=r["level"], mode=r["mode"], proj=r["proj"],
            value_to=float(r["delta_mean_to"]), value_t=float(r["delta_mean_t"]),
            diff_to_minus_t=float(r["delta_mean_to"] - r["delta_mean_t"]),
            seed_min_to=float(r["delta_min"]), seed_max_to=float(r["delta_max"]),
            p_holm_to=float(r["p_holm_to"]), p_holm_t=float(r["p_holm_t"]),
            verdict_to=str(r["reading_to"]), verdict_t=str(r["reading_t"]),
            same_or_changed="SAME" if str(r["reading_to"]) == str(r["reading_t"]) else "CHANGED",
        ))
    VC = pd.DataFrame(vrows)
    changed_df = VC[VC["same_or_changed"] == "CHANGED"]

    # Primary headline checks (N1 device arm F1 at half/base/double; N2 device arm F1 at noiseless/half/base/double)
    n1_dev = rN1[(rN1["metric"] == "test_f1") & (rN1["mode"] == "shots") & (rN1["proj"] == "psd")]
    n2_dev = rN2[(rN2["metric"] == "test_f1") & (((rN2["level"] == "noiseless") & (rN2["mode"] == "exp")) | ((rN2["mode"] == "shots") & (rN2["proj"] == "psd")))]
    n3_min_r2 = float(rN3[rN3["level"].isin(A.LEVELS)]["affine_r2"].min())

    decision = dict(
        n_tasks=int(K_df.groupby(["model", "q", "seed"]).ngroups),
        n_contrasts_compared=int(len(VC)),
        n1_device_f1_unchanged_counts={r.level: int(r.n_unchanged_within_002) for r in n1_dev.itertuples()},
        n2_device_f1_behind_counts={f"{r.level}_{r.mode}": int(r.n_behind) for r in n2_dev.itertuples()},
        n3_min_affine_r2=n3_min_r2,
        total_test_rows_outside_range=int(K_df[K_df["level"] == "noiseless"]["test_rows_outside_range"].sum()),
        max_abs_test_angle=float(K_df[K_df["level"] == "noiseless"]["max_abs_test_angle"].max()),
        n_changed=int(len(changed_df)),
        overall_status="SAME" if len(changed_df) == 0 else "CHANGED",
        changed_items=changed_df[["contrast", "metric", "model", "q", "level", "mode", "proj", "verdict_t", "verdict_to", "value_t", "value_to"]].to_dict("records"),
    )

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        rep.to_csv(os.path.join(out_dir, "all_replicates.csv"), index=False)
        ps.to_csv(os.path.join(out_dir, "per_seed.csv"), index=False)
        cs.to_csv(os.path.join(out_dir, "cell_summary.csv"), index=False)
        con.to_csv(os.path.join(out_dir, "contrasts.csv"), index=False)
        K_df.to_csv(os.path.join(out_dir, "kernel_per_seed.csv"), index=False)
        rN1.to_csv(os.path.join(out_dir, "reading_N1_noise_effect.csv"), index=False)
        rN2.to_csv(os.path.join(out_dir, "reading_N2_parity.csv"), index=False)
        rN3.to_csv(os.path.join(out_dir, "reading_N3_kernel_change.csv"), index=False)
        fu_sd.to_csv(os.path.join(out_dir, "followup_single_draw.csv"), index=False)
        fu_lin.to_csv(os.path.join(out_dir, "followup_linear_contrasts.csv"), index=False)
        fu_facts.to_csv(os.path.join(out_dir, "followup_facts.csv"), index=False)
        VC.to_csv(os.path.join(out_dir, "variant_comparison.csv"), index=False)
        with open(os.path.join(out_dir, "decision.json"), "w", encoding="utf-8") as fh:
            json.dump(decision, fh, indent=2)

        L = [
            "# Noise model v3 summary (train-only MinMax, post hoc)",
            "",
            f"Tasks: {decision['n_tasks']} of 60. Overall verdict comparison vs T: {decision['overall_status']} (changed: {decision['n_changed']}/{decision['n_contrasts_compared']}).",
            "",
            "## Reading N1 (test F1, 4,096 shots, psd)",
            "",
            rN1[(rN1["metric"] == "test_f1") & (rN1["mode"] == "shots") & (rN1["proj"] == "psd")][
                ["level", "delta_mean_over_cells", "n_degraded", "n_improved", "n_unchanged_within_002", "n_not_resolved"]
            ].to_markdown(index=False),
            "",
            "## Reading N2 (test F1, quantum minus tuned RBF)",
            "",
            n2_dev[["level", "mode", "delta_mean_over_cells", "n_behind", "n_ahead", "n_no_diff"]].to_markdown(index=False),
            "",
            "## Reading N3 (kernel contraction, both encoders)",
            "",
            rN3[(rN3["model"] == "both") & (rN3["level"].isin(A.LEVELS))][
                ["q", "level", "train_offdiag_mean_abs_diff", "train_diag_mean", "affine_slope", "affine_r2"]
            ].round(4).to_markdown(index=False),
            "",
        ]
        txt = "\n".join(L) + "\n"
        assert "\u2014" not in txt and "\u2013" not in txt
        with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as fh:
            fh.write(txt)

    return con, VC, decision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    M, K = load_parts(a.parts)
    n_t = int(K.groupby(["model", "q", "seed"]).ngroups)
    if n_t != 60:
        raise SystemExit(f"Expected 60 tasks, got {n_t}")
    _con, _VC, dec = evaluate(M, K, a.out)
    print(f"aggregated n_tasks={dec['n_tasks']} n1_dev={dec['n1_device_f1_unchanged_counts']} n_changed={dec['n_changed']} status={dec['overall_status']}", flush=True)
    if dec["changed_items"]:
        print("CHANGED ITEMS:", json.dumps(dec["changed_items"], indent=2), flush=True)


if __name__ == "__main__":
    main()
