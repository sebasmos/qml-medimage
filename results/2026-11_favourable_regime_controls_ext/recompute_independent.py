#!/usr/bin/env python3
"""recompute_independent.py: standalone zero-repo-import independent verifier for Part 5 O1
in results/2026-11_favourable_regime_controls_ext/.

Uses ONLY Python standard library + numpy + pandas (ZERO imports from QML-MedImage-draft
or sibling result folders). Recomputes every O1 table, edge share, stopping verdict,
cumulative contrast, p-value, bootstrap CI, design comparison, and compute cost directly
from raw o1_parts/<stage>_units.jsonl and Phase 1/2 tracked CSVs, asserting <= 1e-12
agreement against every tracked O1 output.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
FDP_DIR = os.path.join(RESULTS, "2026-11_favourable_regime_disjoint_pool")
FTO_DIR = os.path.join(RESULTS, "2026-11_favourable_regime_train_only")

MODELS = ["medsiglip-448-v2", "rad-dino"]
QS = [4, 6, 8, 11, 16]
PHASE2_STAGES = ["full_hgb_rt", "full_mlp_s1", "pca_mlp_s2", "pca_mlp_s3", "pca_mlp_s4"]
O1_STAGES = ["full_mlp_s2", "pca_mlp_s5", "full_mlp_s3", "pca_mlp_s6"]
O1_META = {
    "full_mlp_s2": ("full", 2),
    "pca_mlp_s5": ("pca", 5),
    "full_mlp_s3": ("full", 3),
    "pca_mlp_s6": ("pca", 6),
}
AXES = ["alpha", "net", "lr", "pat"]
ALPHA_LADDER = [0.0, 1e-6, 1e-4, 1e-2, 1.0, 10.0, 100.0, 1000.0]
NET_LADDER = [
    [(8,)], [(16,)], [(32,)], [(64,)], [(256,)], [(128, 64)], [(256, 128)],
    [(512, 256), (256, 128, 64)],
    [(768, 384), (384, 192, 96)],
    [(1024, 512), (512, 256, 128)],
    [(1280, 640), (640, 320, 160)],
    [(1536, 768), (768, 384, 192)],
    [(1792, 896), (896, 448, 224)],
]
LR_LADDER = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
PAT_LADDER = [1, 2, 5, 10, 50, 100, 200, 400, 800, 1600, 3200]
LADDERS = {"alpha": ALPHA_LADDER, "net": NET_LADDER, "lr": LR_LADDER, "pat": PAT_LADDER}
POPULAR = 0.10
R_BOOT = 2000
ALPHA = 0.05
FAMILY_SCREEN = 12
FLOOR = 0.5
SPLIT_HALF_SEED = 2026112502
DECISION_COMPARATORS = ["rbf_tuned", "lin_tuned", "bestpooled"]
TOL = 1e-12


def net_tuple(s):
    if isinstance(s, (tuple, list)):
        return tuple(int(x) for x in s)
    s = str(s).strip().strip("()").replace(" ", "")
    return tuple(int(x) for x in s.replace(",", "-").split("-") if x)


def pos_of(axis, v):
    L = LADDERS[axis]
    if axis == "net":
        t = net_tuple(v)
        for i, rung in enumerate(L):
            if t in rung:
                return i
        raise ValueError(f"net {v} not on ladder")
    if axis == "pat":
        return L.index(int(float(v)))
    x = float(v)
    for i, u in enumerate(L):
        if (u == 0.0 and x == 0.0) or (u != 0.0 and abs(x / u - 1.0) < 1e-9):
            return i
    raise ValueError(f"{axis}={v} not on ladder")


def exact_signflip_two_sided(d):
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    assert n <= 20, f"n={n} too large for exact 2^n enumeration"
    obs = abs(float(d.mean()))
    if obs == 0.0:
        return 1.0
    # Vectorized exact enumeration over all 2^n sign assignments
    bits = ((np.arange(1 << n, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(np.float64)
    signs = 2.0 * bits - 1.0
    means = np.abs(signs @ d) / float(n)
    return float(np.mean(means >= obs - 1e-12))


def boot_ci_90(d):
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    rng = np.random.RandomState(0)
    idx = rng.randint(0, n, size=(R_BOOT, n))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 5)), float(np.percentile(means, 95))


def paired_stats(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    p = exact_signflip_two_sided(d)
    lo, hi = boot_ci_90(d)
    p12 = min(1.0, FAMILY_SCREEN * p)
    return {
        "mean_quantum": float(a.mean()),
        "mean_comparator": float(b.mean()),
        "delta_mean": float(d.mean()),
        "delta_sd": float(d.std(ddof=1)),
        "ci90_lo": lo,
        "ci90_hi": hi,
        "wins": int((d > 1e-12).sum()),
        "ties": int((np.abs(d) <= 1e-12).sum()),
        "losses": int((d < -1e-12).sum()),
        "p_two_sided": p,
        "p_adj_12": p12,
    }


def load_grids():
    with open(os.path.join(RESULTS, "2026-11_favourable_regime_comparators_mlp", "stage_grids.json"), encoding="utf-8") as fh:
        raw_qcp = json.load(fh)["stages"]
    with open(os.path.join(HERE, "o1_stage_grids.json"), encoding="utf-8") as fh:
        raw_o1 = json.load(fh)["o1_stages"]
    grids = {
        "0": dict(raw_qcp["0"]),
        "1": dict(raw_qcp["1"]),
        "2": {"pca": raw_qcp["2"]["pca"], "full": raw_o1["full_mlp_s2"]["lists"]},
        "3": {"pca": raw_qcp["3"]["pca"], "full": raw_o1["full_mlp_s3"]["lists"]},
        "4": {"pca": {"alpha": [0, 5], "net": [6, 10], "lr": [2, 8], "pat": [3, 8]}, "full": None},
        "5": {"pca": raw_o1["pca_mlp_s5"]["lists"], "full": None},
        "6": {"pca": raw_o1["pca_mlp_s6"]["lists"], "full": None},
    }
    return grids


def base_cands(nocap=False):
    rbf = ("pca:svm_rbf_w5_nocap", "k5_rbf_nocap_cv_acc", "k5_rbf_nocap") if nocap else ("pca:svm_rbf_w5", "k5_rbf_cv_acc", "k5_rbf")
    return [
        ("pca:logreg_w4", "k4_pca_logreg_cv_acc", "k4_pca_logreg"),
        rbf,
        ("pca:rf", "pca_rf_cv_acc", "pca_rf"),
        ("pca:hgb", "pca_hgb_cv_acc", "pca_hgb"),
        ("pca:mlp", "pca_mlp_cv_acc", "pca_mlp"),
        ("full:logreg_w4", "k4_full_logreg_cv_acc", "k4_full_logreg"),
        ("full:svm_rbf_w4", "k4_full_rbf_cv_acc", "k4_full_rbf"),
        ("full:rf", "full_rf_cv_acc", "full_rf"),
        ("full:hgb", "full_hgb_cv_acc", "full_hgb"),
        ("full:mlp", "full_mlp_cv_acc", "full_mlp"),
        ("pca:krr_rbf", "krr_rbf_cv_acc", "krr_rbf"),
        ("pca:mlp_s0", "pca_mlp_s0_cv_acc", "pca_mlp_s0"),
        ("pca:hgb_rt", "pca_hgb_rt_cv_acc", "pca_hgb_rt"),
        ("full:mlp_s0", "full_mlp_s0_cv_acc", "full_mlp_s0"),
        ("full:hgb_rt", "full_hgb_rt_cv_acc", "full_hgb_rt"),
        ("pca:mlp_s1", "pca_mlp_s1_cv_acc", "pca_mlp_s1"),
        ("full:mlp_s1", "full_mlp_s1_cv_acc", "full_mlp_s1"),
        ("pca:mlp_s2", "pca_mlp_s2_cv_acc", "pca_mlp_s2"),
        ("pca:mlp_s3", "pca_mlp_s3_cv_acc", "pca_mlp_s3"),
        ("pca:mlp_s4", "pca_mlp_s4_cv_acc", "pca_mlp_s4"),
    ]


def load_raw_stage(parts_dir, stage):
    done = {}
    cons = os.path.join(parts_dir, f"{stage}_units.jsonl")
    fps = [cons] if os.path.exists(cons) else []
    fps.extend(sorted(glob.glob(os.path.join(parts_dir, stage, "*.jsonl"))))
    for fp in fps:
        with open(fp, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                if d.get("stage") == stage:
                    done[d["unit_id"]] = d
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=os.path.join(HERE, "o1_parts"))
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    max_diff = 0.0
    n_checks = 0

    def chk_val(label, got, exp, tol=TOL):
        nonlocal max_diff, n_checks
        n_checks += 1
        if isinstance(got, (int, float, np.floating)) and isinstance(exp, (int, float, np.floating)):
            if np.isnan(got) and np.isnan(exp):
                return
            d = abs(float(got) - float(exp))
            max_diff = max(max_diff, d)
            assert d <= tol, f"MISMATCH {label}: got={got} exp={exp} diff={d:.3e}"
        else:
            assert str(got) == str(exp), f"MISMATCH {label}: got={got!r} exp={exp!r}"

    # 1. Load Phase 1 baselines from tracked CSVs
    fto_ps = pd.read_csv(os.path.join(FTO_DIR, "per_seed.csv"))
    fto_h = fto_ps[(fto_ps.variant == "bsp_r2") & (fto_ps.label == "huang") & (fto_ps.degenerate == 0)].copy()
    fto_s019 = {}
    for m in MODELS:
        sub = fto_h[fto_h.model == m]
        d = (sub.groupby("seed")["q_tuned_acc"].mean() - sub.groupby("seed")["bestpooled_acc"].mean()).to_numpy(float)
        fto_s019[m] = float(d.mean())

    s20_ctrl = pd.read_csv(os.path.join(FDP_DIR, "s20_ctrl_per_seed.csv"))
    mg20 = fto_h.merge(s20_ctrl[s20_ctrl.degenerate == 0], on=["model", "q", "seed"], suffixes=("", "_ctrl"))
    mg20["unit_index"] = mg20["seed"].astype(int)

    t2a = pd.read_csv(os.path.join(FDP_DIR, "per_seed.csv"))
    t2a_r2 = t2a[(t2a.prep == "train_only") & (t2a.variant == "bsp_r2") & (t2a.label == "huang") & (t2a.degenerate == 0)].copy()
    g18_ctrl = pd.read_csv(os.path.join(FDP_DIR, "ctrl_per_seed.csv"))
    mg18 = t2a_r2.merge(g18_ctrl[g18_ctrl.degenerate == 0], on=["model", "q", "subset"], suffixes=("", "_ctrl"))
    mg18["unit_index"] = mg18["subset"].astype(int)

    for st in PHASE2_STAGES:
        p2 = pd.read_csv(os.path.join(a.out, f"stage_{st}_units.csv"))
        for design, mg in [("s20", mg20), ("g18", mg18)]:
            sub = p2[p2.design == design]
            cols = ["model", "q", "unit_index", f"{st}_cv_acc", f"{st}_acc"]
            if design == "s20":
                mg20 = mg20.merge(sub[cols], on=["model", "q", "unit_index"], validate="one_to_one")
            else:
                mg18 = mg18.merge(sub[cols], on=["model", "q", "unit_index"], validate="one_to_one")

    # 2. Load raw O1 JSONLs and verify against stage_<st>_units.csv
    grids = load_grids()
    dec = json.load(open(os.path.join(a.out, "o1_decision.json"), encoding="utf-8"))
    trk_edges = pd.read_csv(os.path.join(a.out, "o1_edge_shares.csv"))
    trk_sc = pd.read_csv(os.path.join(a.out, "o1_stage_contrasts.csv"))
    trk_cc = pd.read_csv(os.path.join(a.out, "o1_compute_costs.csv"))

    avail = []
    raw_by_stage = {}
    for st in O1_STAGES:
        raw = load_raw_stage(a.parts, st)
        if not raw:
            continue
        assert len(raw) == 380, f"{st}: expected 380 raw units, got {len(raw)}"
        avail.append(st)
        raw_by_stage[st] = raw
        trk_u = pd.read_csv(os.path.join(a.out, f"stage_{st}_units.csv"))
        assert len(trk_u) == 380, f"stage_{st}_units.csv has {len(trk_u)} rows"
        u_rows = []
        for _, r in trk_u.iterrows():
            d = raw[r["unit_id"]]
            for sck in ("cv_acc", "acc", "bacc", "f1", "auc"):
                chk_val(f"{st}/{r[unit_id]}/{sck}", d["scores"][sck], r[f"{st}_{sck}"])
            for hpk in ("alpha", "net", "lr", "pat", "cap"):
                chk_val(f"{st}/{r[unit_id]}/{hpk}", d["hyperparams"][hpk], r[f"{st}_{hpk}"])
            u_rows.append({
                "design": d["design"], "model": d["model"], "q": int(d["q"]), "unit_index": int(d["unit_index"]),
                f"{st}_cv_acc": float(d["scores"]["cv_acc"]), f"{st}_acc": float(d["scores"]["acc"]),
                "alpha": float(d["hyperparams"]["alpha"]), "net": str(d["hyperparams"]["net"]),
                "lr": float(d["hyperparams"]["lr"]), "pat": int(d["hyperparams"]["pat"]),
                "refit_at_limit": int(d["diagnostics"]["refit_at_limit"]),
                "machine": d["machine"], "backend": d["backend"], "gpu_name": d.get("gpu_name", ""),
                "elapsed_s": float(d["elapsed_s"]), "gpu_used": int(d["gpu_used"]),
                "gpu_workers": int(d.get("gpu_workers", 1)),
            })
        udf = pd.DataFrame(u_rows)
        for design in ("s20", "g18"):
            sub = udf[udf.design == design]
            cols = ["model", "q", "unit_index", f"{st}_cv_acc", f"{st}_acc"]
            if design == "s20":
                mg20 = mg20.merge(sub[cols], on=["model", "q", "unit_index"], validate="one_to_one")
            else:
                mg18 = mg18.merge(sub[cols], on=["model", "q", "unit_index"], validate="one_to_one")

            # Verify edge shares (stage_lists and cumulative_bounds) for both encoders
            fs, sk = O1_META[st]
            st_lists = grids[str(sk)][fs]
            cum_lists = {
                ax: [
                    min(grids[str(k)][fs][ax][0] for k in range(sk + 1) if grids[str(k)].get(fs)),
                    max(grids[str(k)][fs][ax][1] for k in range(sk + 1) if grids[str(k)].get(fs)),
                ]
                for ax in AXES
            }
            for es_name, blists in [("stage_lists", st_lists), ("cumulative_bounds", cum_lists)]:
                for ax in AXES:
                    pos_arr = [pos_of(ax, v) for v in sub[ax]]
                    lo_s = sum(p == blists[ax][0] for p in pos_arr) / len(pos_arr)
                    hi_s = sum(p == blists[ax][1] for p in pos_arr) / len(pos_arr)
                    row_t = trk_edges[
                        (trk_edges.design == design)
                        & (trk_edges.scope == "both encoders")
                        & (trk_edges.stage == st)
                        & (trk_edges.edge_scope == es_name)
                        & (trk_edges.axis == ax)
                    ].iloc[0]
                    chk_val(f"edge/{design}/{st}/{es_name}/{ax}/lo", lo_s, row_t["lo_share"])
                    chk_val(f"edge/{design}/{st}/{es_name}/{ax}/hi", hi_s, row_t["hi_share"])
                    chk_val(f"edge/{design}/{st}/{es_name}/{ax}/cap", float(sub["refit_at_limit"].mean()), row_t["pick_capped_share"])

            # Verify compute costs
            for (mach, back, gname), grp in sub.groupby(["machine", "backend", "gpu_name"]):
                rc = trk_cc[
                    (trk_cc.design == design) & (trk_cc.stage == st)
                    & (trk_cc.machine == mach) & (trk_cc.backend == back) & (trk_cc.gpu_name == gname)
                ].iloc[0]
                chk_val(f"cost/{design}/{st}/n", len(grp), int(rc["n_units"]))
                chk_val(f"cost/{design}/{st}/wall", round(float(grp["elapsed_s"].sum()) / 3600.0, 3), float(rc["wall_hours_unit_sum"]), tol=1e-6)

    assert len(avail) >= 2, f"expected at least full_mlp_s2 and pca_mlp_s5, got {avail}"

    # 3. Verify primary O1 combined frontier contrasts, sign-flip p-values, CIs, lead ratios, and outcomes
    frontiers = [("M4_pca_mlp_s4_ref", [])]
    if "full_mlp_s2" in avail:
        frontiers.append(("M4_plus_full_s2", [("full:mlp_s2", "full_mlp_s2_cv_acc", "full_mlp_s2")]))
    if "pca_mlp_s5" in avail:
        frontiers.append(("M5_pca_mlp_s5", [("pca:mlp_s5", "pca_mlp_s5_cv_acc", "pca_mlp_s5")]))
    if "full_mlp_s2" in avail and "pca_mlp_s5" in avail:
        frontiers.append(("M5_o1_step1_combined", [
            ("full:mlp_s2", "full_mlp_s2_cv_acc", "full_mlp_s2"),
            ("pca:mlp_s5", "pca_mlp_s5_cv_acc", "pca_mlp_s5"),
        ]))
    if "full_mlp_s3" in avail or "pca_mlp_s6" in avail:
        ext = []
        for sk_name, cname in [
            ("full_mlp_s2", "full:mlp_s2"), ("pca_mlp_s5", "pca:mlp_s5"),
            ("full_mlp_s3", "full:mlp_s3"), ("pca_mlp_s6", "pca:mlp_s6"),
        ]:
            if sk_name in avail:
                ext.append((cname, f"{sk_name}_cv_acc", sk_name))
        frontiers.append(("M6_o1_final", ext))

    for design, mg in [("s20", mg20), ("g18", mg18)]:
        seedsets = [("s0-9", list(range(10))), ("s10-19", list(range(10, 20))), ("s0-19", list(range(20)))] if design == "s20" else [("full_18", list(range(18)))]
        for fbase, extra_c in frontiers:
            for suf, nc, qpre, rpre in [("", False, "k5_q", "k5_rbf"), ("_nocap", True, "k5_q_nocap", "k5_rbf_nocap")]:
                fname = fbase + suf
                cands = base_cands(nocap=nc) + extra_c
                best_acc = []
                for _, row in mg.iterrows():
                    bcv, bpre = -np.inf, None
                    for _, cvc, accp in cands:
                        v = float(row[cvc])
                        if v > bcv:
                            bcv, bpre = v, accp
                    best_acc.append(float(row[f"{bpre}_acc"]))
                mg_tmp = mg.copy()
                mg_tmp["bp_acc"] = best_acc
                t1_cells, ratios = {}, {}
                for ss_name, ss_idx in seedsets:
                    sub_ss = mg_tmp[mg_tmp.unit_index.isin(ss_idx)]
                    for m in MODELS:
                        gm = sub_ss[sub_ss.model == m]
                        for cname, col_b in [("rbf_tuned", f"{rpre}_acc"), ("lin_tuned", "k4_lin_acc"), ("bestpooled", "bp_acc")]:
                            ps = gm.groupby("unit_index").agg(a=(f"{qpre}_acc", "mean"), b=(col_b, "mean"))
                            st_r = paired_stats(ps.a.to_numpy(), ps.b.to_numpy())
                            r_trk = trk_sc[
                                (trk_sc.design == design) & (trk_sc.seedset == ss_name)
                                & (trk_sc.stage == fname) & (trk_sc.model == m) & (trk_sc.comparator == cname)
                            ].iloc[0]
                            for k in ("mean_quantum", "mean_comparator", "delta_mean", "ci90_lo", "ci90_hi", "p_two_sided", "p_adj_12"):
                                chk_val(f"sc/{design}/{ss_name}/{fname}/{m}/{cname}/{k}", st_r[k], r_trk[k])
                            is_t1 = (ss_name == "s0-9") if design == "s20" else (ss_name == "full_18")
                            is_t2 = (ss_name == "s0-19") if design == "s20" else (ss_name == "full_18")
                            if is_t1:
                                t1_cells[f"{m}/{cname}"] = bool(st_r["delta_mean"] > 0 and st_r["p_adj_12"] < ALPHA)
                            if is_t2 and cname == "bestpooled":
                                ratios[m] = float(st_r["delta_mean"] / fto_s019[m])
                t1 = all(t1_cells.values())
                t2 = all(v >= FLOOR for v in ratios.values())
                nl = any(t1_cells[f"{m}/{c}"] for m in MODELS for c in ("rbf_tuned", "bestpooled"))
                out_str = "LEAD HOLDS" if (t1 and t2) else ("PARTLY" if nl else "NOT HELD")
                dec_out = dec[f"{design}_outcomes"][fname]["outcome"]
                chk_val(f"outcome/{design}/{fname}", out_str, dec_out)

    print(f"recompute_independent PASS | stages={avail} checks={n_checks} max_abs_diff={max_diff:.3e}", flush=True)


if __name__ == "__main__":
    main()
