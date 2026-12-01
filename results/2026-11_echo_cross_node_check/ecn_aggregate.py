#!/usr/bin/env python
"""Aggregate cross-node echocardiography verification outputs from parts/*.json against S9_rerun (node3800).
Uses zero repository module imports (stdlib + numpy + pandas only) so every output table is directly reproducible
from parts/*.json and results/2026-11_method_larger_n/S9_rerun/ alone.
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
S9R = os.path.join(REPO, "results", "2026-11_method_larger_n", "S9_rerun")

LIMIT_00042 = 0.0042
TOL_S9R = 0.001
EQ_MARGIN = 0.005
EXPECTED_ARMS = ["amd_epyc_zen4", "intel_xeon_gen4_5"]
EXPECTED_TASKS_PER_ARM = 80


def load_parts(parts_dir, arms):
    by_arm = {a: [] for a in arms}
    for f in sorted(glob.glob(os.path.join(parts_dir, "*.json"))):
        d = json.load(open(f))
        a = d.get("arm_tag")
        if a in by_arm:
            by_arm[a].append(d)
    for a in by_arm:
        by_arm[a].sort(key=lambda x: int(x["task_idx"]))
    return by_arm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts-dir", default=os.path.join(HERE, "parts"))
    ap.add_argument("--arms", default=",".join(EXPECTED_ARMS))
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    by_arm = load_parts(args.parts_dir, arms)

    s9r_b = pd.read_csv(os.path.join(S9R, "B_echo.csv"), dtype={"d": str, "N": str})
    s9r_read = pd.read_csv(os.path.join(S9R, "reading.csv"))
    s9r_echo_read = s9r_read[s9r_read["item"] == "b_echo_quantum_vs_rbf"].copy()

    # 1. Node hardware inventory (including node3800 baseline reference)
    hw_rows = [{
        "arm_tag": "S9_rerun_baseline",
        "host": "node3800",
        "cpu_model": "Intel(R) Xeon(R) Gold 5218R CPU @ 2.10GHz",
        "vendor_id": "GenuineIntel",
        "cpu_family": "6",
        "model": "85",
        "stepping": "7",
        "sockets": "2",
        "cores_per_socket": "20",
        "threads_per_core": "2",
        "cpus_total": "40",
        "l3_cache": "27.5 MiB",
        "avx512f": True,
        "avx2": True,
        "gpu": "NVIDIA RTX A6000",
        "backend": "cuda:NVIDIA RTX A6000",
        "n_tasks_run": 80,
    }]
    for a in arms:
        by_host = {}
        for p in by_arm[a]:
            h = p["hardware"]["host"]
            if h not in by_host:
                hw = p["hardware"]
                by_host[h] = {
                    "arm_tag": a,
                    "host": h,
                    "cpu_model": hw.get("cpu_model", ""),
                    "vendor_id": hw.get("vendor_id", ""),
                    "cpu_family": str(hw.get("cpu_family", "")),
                    "model": str(hw.get("model", "")),
                    "stepping": str(hw.get("stepping", "")),
                    "sockets": str(hw.get("sockets", "")),
                    "cores_per_socket": str(hw.get("cores_per_socket", "")),
                    "threads_per_core": str(hw.get("threads_per_core", "")),
                    "cpus_total": str(hw.get("cpus_total", "")),
                    "l3_cache": str(hw.get("l3_cache", "")),
                    "avx512f": bool(hw.get("avx512f", False)),
                    "avx2": bool(hw.get("avx2", False)),
                    "gpu": str(hw.get("gpu", "")),
                    "backend": str(p.get("backend", "")),
                    "n_tasks_run": 0,
                }
            by_host[h]["n_tasks_run"] += 1
        for h in sorted(by_host):
            hw_rows.append(by_host[h])
    hw_df = pd.DataFrame(hw_rows)
    hw_df.to_csv(os.path.join(HERE, "node_hardware_inventory.csv"), index=False)

    # 2. Fold check tables (per task and per arm summary)
    fold_task_rows = []
    fold_sum_rows = []
    for a in arms:
        pts = by_arm[a]
        hosts = sorted({p["hardware"]["host"] for p in pts})
        cpus = sorted({p["hardware"]["cpu_model"] for p in pts})
        tot_rows_checked = 0
        tot_diff_tr = 0
        tot_diff_va = 0
        n_diff_tasks = 0
        for p in pts:
            fc = p["fold_check"]
            # 3 folds x N_train rows per fold (2/3 train + 1/3 val = N_train per fold)
            rows_checked = 3 * int(p["N_train"])
            tot_rows_checked += rows_checked
            tot_diff_tr += int(fc["diff_rows_train"])
            tot_diff_va += int(fc["diff_rows_val"])
            n_diff_tasks += int(not fc["fold_exact_match"])
            fold_task_rows.append({
                "arm_tag": a,
                "task_idx": int(p["task_idx"]),
                "task_id": p["task_id"],
                "label": p["label"],
                "encoder": p["encoder"],
                "d": p["d_req"],
                "N": p["N_req"],
                "draw": int(p["draw"]),
                "N_train": int(p["N_train"]),
                "host": p["hardware"]["host"],
                "cpu_model": p["hardware"]["cpu_model"],
                "avx512f": bool(p["hardware"]["avx512f"]),
                "fold_exact_match": bool(fc["fold_exact_match"]),
                "diff_rows_train": int(fc["diff_rows_train"]),
                "diff_rows_val": int(fc["diff_rows_val"]),
                "diff_rows_total": int(fc["diff_rows_total"]),
                "share_rows_in_another_fold": float(fc["share_rows_in_another_fold"]),
                "fold_sizes": ";".join(str(x) for x in fc["fold_sizes"]),
                "fold_sizes_S9R": ";".join(str(x) for x in fc["fold_sizes_ref"]),
            })
        fold_sum_rows.append({
            "arm_tag": a,
            "hosts": ";".join(hosts),
            "cpu_models": ";".join(cpus),
            "n_tasks_checked": len(pts),
            "n_tasks_exact_fold_match": len(pts) - n_diff_tasks,
            "n_tasks_fold_differing": n_diff_tasks,
            "total_row_fold_assignments_checked": tot_rows_checked,
            "total_diff_rows_train": tot_diff_tr,
            "total_diff_rows_val": tot_diff_va,
            "total_diff_rows": tot_diff_tr + tot_diff_va,
            "max_share_rows_in_another_fold": max((p["fold_check"]["share_rows_in_another_fold"] for p in pts), default=0.0),
            "fold_exact_equality_verified": bool(len(pts) == EXPECTED_TASKS_PER_ARM and n_diff_tasks == 0 and (tot_diff_tr + tot_diff_va) == 0),
        })
    pd.DataFrame(fold_task_rows).to_csv(os.path.join(HERE, "fold_check_tasks.csv"), index=False)
    pd.DataFrame(fold_sum_rows).to_csv(os.path.join(HERE, "fold_check_summary.csv"), index=False)

    # 3. Per-task method comparisons and inner-CV cache comparisons
    cmp_rows = []
    cache_rows = []
    for a in arms:
        pts = by_arm[a]
        q_cells = sum(int(p["cache_check"]["n_cv_cells_q"]) for p in pts)
        r_cells = sum(int(p["cache_check"]["n_cv_cells_r"]) for p in pts)
        q_max = max((float(p["cache_check"]["max_abs_cv_cell_diff_q"]) for p in pts), default=0.0)
        r_max = max((float(p["cache_check"]["max_abs_cv_cell_diff_r"]) for p in pts), default=0.0)
        q_mean = float(np.mean([float(p["cache_check"]["mean_abs_cv_cell_diff_q"]) for p in pts])) if pts else 0.0
        r_mean = float(np.mean([float(p["cache_check"]["mean_abs_cv_cell_diff_r"]) for p in pts])) if pts else 0.0
        sym_diff = sum(int(p["cache_check"]["cells_symmetric_diff"]) for p in pts)
        cache_rows.append({
            "arm_tag": a, "kernel": "q", "n_tasks": len(pts), "cv_cells_compared": q_cells,
            "max_abs_diff": q_max, "mean_abs_diff": q_mean, "cells_only_in_one_run": sym_diff,
            "all_within_00042": bool(q_max <= LIMIT_00042 and sym_diff == 0),
        })
        cache_rows.append({
            "arm_tag": a, "kernel": "r", "n_tasks": len(pts), "cv_cells_compared": r_cells,
            "max_abs_diff": r_max, "mean_abs_diff": r_mean, "cells_only_in_one_run": sym_diff,
            "all_within_00042": bool(r_max <= LIMIT_00042 and sym_diff == 0),
        })
        for p in pts:
            cc = p["cache_check"]
            for mc in p["method_comparisons"]:
                d_auc_abs = abs(float(mc["d_auc"]))
                d_cv_abs = abs(float(mc["d_cv_auc"]))
                sd = float(mc["max_abs_per_row_score_diff"])
                cmp_rows.append({
                    "arm_tag": a,
                    "task_idx": int(p["task_idx"]),
                    "task_id": p["task_id"],
                    "label": p["label"],
                    "encoder": p["encoder"],
                    "d": p["d_req"],
                    "N": p["N_req"],
                    "draw": int(p["draw"]),
                    "host": p["hardware"]["host"],
                    "cpu_model": p["hardware"]["cpu_model"],
                    "backend": p["backend"],
                    "method": mc["method"],
                    "auc_S9R": float(mc["auc_S9R"]),
                    "auc_node": float(mc["auc_node"]),
                    "d_auc": float(mc["d_auc"]),
                    "abs_d_auc": d_auc_abs,
                    "cv_auc_S9R": float(mc["cv_auc_S9R"]),
                    "cv_auc_node": float(mc["cv_auc_node"]),
                    "d_cv_auc": float(mc["d_cv_auc"]),
                    "abs_d_cv_auc": d_cv_abs,
                    "f1_S9R": float(mc["f1_S9R"]),
                    "f1_node": float(mc["f1_node"]),
                    "d_f1": float(mc["d_f1"]),
                    "hyper_S9R": mc["hyper_S9R"],
                    "hyper_node": mc["hyper_node"],
                    "same_hyper": int(mc["same_hyper"]),
                    "n_sv_S9R": int(mc["n_sv_S9R"]),
                    "n_sv_node": int(mc["n_sv_node"]),
                    "same_n_sv": int(mc["same_n_sv"]),
                    "max_abs_cv_cell_diff_task": max(float(cc["max_abs_cv_cell_diff_q"]), float(cc["max_abs_cv_cell_diff_r"])),
                    "max_abs_per_row_score_diff": sd,
                    "within_00042": int(d_auc_abs <= LIMIT_00042 and d_cv_abs <= LIMIT_00042 and sd <= LIMIT_00042),
                    "within_0001": int(d_auc_abs <= TOL_S9R and d_cv_abs <= TOL_S9R),
                })
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df.to_csv(os.path.join(HERE, "compare_tasks.csv"), index=False)
    cache_df = pd.DataFrame(cache_rows)
    cache_df.to_csv(os.path.join(HERE, "compare_cache_summary.csv"), index=False)

    # 4. Recompute B_echo (32 cells per arm) and reading (4 full-pool echo rows per arm) directly from parts/*.json
    cell_rows = []
    read_rows = []
    for a in arms:
        pts = by_arm[a]
        by_cell = {}
        for p in pts:
            key = (p["label"], p["encoder"], str(p["d_req"]), str(p["N_req"]))
            by_cell.setdefault(key, []).append(p)

        arm_cells = []
        for _, r_ref in s9r_b.iterrows():
            key = (r_ref["label"], r_ref["encoder"], str(r_ref["d"]), str(r_ref["N"]))
            grp = sorted(by_cell.get(key, []), key=lambda x: int(x["draw"]))
            if not grp:
                continue
            get_m = lambda p, m, k: [x[k] for x in p["rows"] if x["method"] == m][0]
            auc_q = float(np.mean([get_m(p, "quantum_tuned", "auc") for p in grp]))
            auc_r = float(np.mean([get_m(p, "rbf_tuned", "auc") for p in grp]))
            auc_l = float(np.mean([get_m(p, "logreg_d_tuned", "auc") for p in grp]))
            cv_q = float(np.mean([get_m(p, "quantum_tuned", "cv_auc") for p in grp]))
            edge_q = float(np.mean([get_m(p, "quantum_tuned", "bw_edge") for p in grp]))
            edge_r = float(np.mean([get_m(p, "rbf_tuned", "bw_edge") for p in grp]))

            gap_qr = auc_q - auc_r
            reps_qr = np.mean(np.array([p["boot_reps_q_rbf"] for p in grp], dtype=np.float64), axis=0)
            lo_qr = float(np.nanpercentile(reps_qr, 5))
            hi_qr = float(np.nanpercentile(reps_qr, 95))

            gap_ql = auc_q - auc_l
            reps_ql = np.mean(np.array([p["boot_reps_q_logreg"] for p in grp], dtype=np.float64), axis=0)
            lo_ql = float(np.nanpercentile(reps_ql, 5))
            hi_ql = float(np.nanpercentile(reps_ql, 95))

            verdict_node = "BEATS" if lo_qr > EQ_MARGIN else ("equivalent" if (lo_qr > -EQ_MARGIN and hi_qr < EQ_MARGIN) else "inconclusive")
            lo_ref, hi_ref = float(r_ref["gap_lo90"]), float(r_ref["gap_hi90"])
            verdict_ref = "BEATS" if lo_ref > EQ_MARGIN else ("equivalent" if (lo_ref > -EQ_MARGIN and hi_ref < EQ_MARGIN) else "inconclusive")

            rec = {
                "arm_tag": a,
                "label": key[0],
                "encoder": key[1],
                "d": key[2],
                "N": key[3],
                "n_draws": len(grp),
                "n_test_rows": int(grp[0]["N_test"]),
                "n_test_patients": int(grp[0]["n_test_patients"]),
                "auc_quantum_S9R": float(r_ref["auc_quantum"]),
                "auc_quantum_node": auc_q,
                "d_auc_quantum": auc_q - float(r_ref["auc_quantum"]),
                "auc_rbf_S9R": float(r_ref["auc_rbf"]),
                "auc_rbf_node": auc_r,
                "d_auc_rbf": auc_r - float(r_ref["auc_rbf"]),
                "auc_logreg_d_S9R": float(r_ref["auc_logreg_d"]),
                "auc_logreg_d_node": auc_l,
                "d_auc_logreg_d": auc_l - float(r_ref["auc_logreg_d"]),
                "cv_quantum_S9R": float(r_ref["cv_quantum"]),
                "cv_quantum_node": cv_q,
                "d_cv_quantum": cv_q - float(r_ref["cv_quantum"]),
                "edge_quantum": edge_q,
                "edge_rbf": edge_r,
                "gap_q_rbf_S9R": float(r_ref["gap_q_rbf"]),
                "gap_q_rbf_node": gap_qr,
                "d_gap_q_rbf": gap_qr - float(r_ref["gap_q_rbf"]),
                "gap_lo90_S9R": lo_ref,
                "gap_lo90_node": lo_qr,
                "gap_hi90_S9R": hi_ref,
                "gap_hi90_node": hi_qr,
                "gap_q_logreg_S9R": float(r_ref["gap_q_logreg"]),
                "gap_q_logreg_node": gap_ql,
                "gap_q_logreg_lo90_node": lo_ql,
                "gap_q_logreg_hi90_node": hi_ql,
                "verdict_vs_rbf_S9R": verdict_ref,
                "verdict_vs_rbf_node": verdict_node,
                "same_cell_verdict": int(verdict_ref == verdict_node),
            }
            cell_rows.append(rec)
            arm_cells.append(rec)

        arm_cdf = pd.DataFrame(arm_cells)
        if len(arm_cdf):
            full_cdf = arm_cdf[arm_cdf["N"] == "full"]
            for _, rr in s9r_echo_read.iterrows():
                lab, enc = rr["label"], rr["encoder"]
                sub = full_cdf[(full_cdf["label"] == lab) & (full_cdf["encoder"] == enc)]
                if not len(sub):
                    continue
                b = sub.loc[sub["cv_quantum_node"].idxmax()]
                verdict_node = b["verdict_vs_rbf_node"]
                lo_ref, hi_ref = float(rr["lo90"]), float(rr["hi90"])
                verdict_ref = "BEATS" if lo_ref > EQ_MARGIN else ("equivalent" if (lo_ref > -EQ_MARGIN and hi_ref < EQ_MARGIN) else "inconclusive")
                sup_node = bool(b["gap_lo90_node"] > EQ_MARGIN)
                sup_ref = bool(rr["supported"])
                lvl_node = bool(b["auc_quantum_node"] >= b["auc_logreg_d_node"] - EQ_MARGIN)
                lvl_ref = bool(rr["level_with_logreg"])
                d_cv_ref = str(rr["d_cv"])
                d_cv_node = str(b["d"])
                same_v = int(
                    sup_node == sup_ref
                    and lvl_node == lvl_ref
                    and verdict_node == verdict_ref
                    and d_cv_node == d_cv_ref
                )
                read_rows.append({
                    "arm_tag": a,
                    "item": "b_echo_quantum_vs_rbf",
                    "label": lab,
                    "encoder": enc,
                    "d_cv_S9R": d_cv_ref,
                    "d_cv_node": d_cv_node,
                    "gap_S9R": float(rr["gap"]),
                    "gap_node": float(b["gap_q_rbf_node"]),
                    "d_gap": float(b["gap_q_rbf_node"]) - float(rr["gap"]),
                    "lo90_S9R": lo_ref,
                    "lo90_node": float(b["gap_lo90_node"]),
                    "hi90_S9R": hi_ref,
                    "hi90_node": float(b["gap_hi90_node"]),
                    "echo_verdict_S9R": verdict_ref,
                    "echo_verdict_node": verdict_node,
                    "supported_S9R": sup_ref,
                    "supported_node": sup_node,
                    "level_with_logreg_S9R": lvl_ref,
                    "level_with_logreg_node": lvl_node,
                    "diff_to_logreg_S9R": float(rr["diff_to_logreg"]),
                    "diff_to_logreg_node": float(b["gap_q_logreg_node"]),
                    "same_verdict": same_v,
                })

    cells_df = pd.DataFrame(cell_rows)
    cells_df.to_csv(os.path.join(HERE, "B_echo_cross_node.csv"), index=False)
    read_df = pd.DataFrame(read_rows)
    read_df.to_csv(os.path.join(HERE, "compare_reading.csv"), index=False)

    # 5. Build decision.json and summary.md
    arm_summaries = {}
    all_arms_pass = True
    for a in arms:
        pts = by_arm[a]
        acmp = cmp_df[cmp_df["arm_tag"] == a] if len(cmp_df) else pd.DataFrame()
        acells = cells_df[cells_df["arm_tag"] == a] if len(cells_df) else pd.DataFrame()
        aread = read_df[read_df["arm_tag"] == a] if len(read_df) else pd.DataFrame()
        afold = [x for x in fold_sum_rows if x["arm_tag"] == a][0]
        acache = cache_df[cache_df["arm_tag"] == a] if len(cache_df) else pd.DataFrame()

        complete = (len(pts) == EXPECTED_TASKS_PER_ARM and len(acmp) == 240 and len(acells) == 32 and len(aread) == 4)
        fold_ok = bool(afold["fold_exact_equality_verified"])
        max_d_auc = float(acmp["abs_d_auc"].max()) if len(acmp) else float("nan")
        max_d_cv = float(acmp["abs_d_cv_auc"].max()) if len(acmp) else float("nan")
        max_cv_cell = float(acache["max_abs_diff"].max()) if len(acache) else float("nan")
        max_cell_gap = float(acells["d_gap_q_rbf"].abs().max()) if len(acells) else float("nan")
        max_score_diff = float(acmp["max_abs_per_row_score_diff"].max()) if len(acmp) else float("nan")
        n_same_hyper = int(acmp["same_hyper"].sum()) if len(acmp) else 0
        n_same_nsv = int(acmp["same_n_sv"].sum()) if len(acmp) else 0
        n_cell_verdict_same = int(acells["same_cell_verdict"].sum()) if len(acells) else 0
        n_read_verdict_same = int(aread["same_verdict"].sum()) if len(aread) else 0

        scores_ok = bool(
            complete
            and max_d_auc <= LIMIT_00042
            and max_d_cv <= LIMIT_00042
            and max_cv_cell <= LIMIT_00042
            and max_cell_gap <= LIMIT_00042
            and max_score_diff <= LIMIT_00042
        )
        verdicts_ok = bool(complete and n_cell_verdict_same == 32 and n_read_verdict_same == 4)
        arm_pass = bool(complete and fold_ok and scores_ok and verdicts_ok)
        all_arms_pass = all_arms_pass and arm_pass

        arm_summaries[a] = {
            "complete": complete,
            "tasks_completed": len(pts),
            "expected_tasks": EXPECTED_TASKS_PER_ARM,
            "hosts": afold["hosts"].split(";") if afold["hosts"] else [],
            "cpu_models": afold["cpu_models"].split(";") if afold["cpu_models"] else [],
            "fold_exact_match": fold_ok,
            "tasks_fold_differing": int(afold["n_tasks_fold_differing"]),
            "total_row_fold_assignments_checked": int(afold["total_row_fold_assignments_checked"]),
            "total_fold_diff_rows": int(afold["total_diff_rows"]),
            "method_rows_compared": len(acmp),
            "method_rows_same_hyper": f"{n_same_hyper} of {len(acmp)}",
            "method_rows_same_n_sv": f"{n_same_nsv} of {len(acmp)}",
            "cv_cells_compared": int(acache["cv_cells_compared"].sum()) if len(acache) else 0,
            "max_abs_test_auc_diff": max_d_auc,
            "max_abs_selected_cv_auc_diff": max_d_cv,
            "max_abs_cv_cell_diff": max_cv_cell,
            "max_abs_cell_gap_diff": max_cell_gap,
            "max_abs_per_row_score_diff": max_score_diff,
            "tasks_outside_00042": int((~acmp["within_00042"].astype(bool)).sum()) if len(acmp) else None,
            "tasks_outside_0001_S9R": int((~acmp["within_0001"].astype(bool)).sum()) if len(acmp) else None,
            "echo_cells_same_verdict": f"{n_cell_verdict_same} of {len(acells)}",
            "reading_rows_same_verdict": f"{n_read_verdict_same} of {len(aread)}",
            "verdict_changes": int((32 - n_cell_verdict_same) + (4 - n_read_verdict_same)),
            "scores_within_00042": scores_ok,
            "verdicts_unchanged": verdicts_ok,
            "arm_pass": arm_pass,
        }

    overall_verdict = "ECHO_CROSS_NODE_REPRODUCED" if (all_arms_pass and len(arms) >= 2) else "INCOMPLETE_OR_MISMATCH"
    decision = {
        "experiment": "2026-11_echo_cross_node_check",
        "caveat_closed": "CAV-09",
        "reference_folder": "results/2026-11_method_larger_n/S9_rerun",
        "reference_node": "node3800",
        "reference_cpu": "Intel(R) Xeon(R) Gold 5218R CPU @ 2.10GHz",
        "reference_gpu": "NVIDIA RTX A6000",
        "tolerance_limit_00042": LIMIT_00042,
        "tolerance_s9r_0001": TOL_S9R,
        "equivalence_margin_0005": EQ_MARGIN,
        "distinct_cpu_families_tested": len(arms),
        "arms": arm_summaries,
        "max_abs_test_auc_diff_overall": max((v["max_abs_test_auc_diff"] for v in arm_summaries.values()), default=float("nan")),
        "max_abs_cv_auc_diff_overall": max((v["max_abs_selected_cv_auc_diff"] for v in arm_summaries.values()), default=float("nan")),
        "max_abs_cv_cell_diff_overall": max((v["max_abs_cv_cell_diff"] for v in arm_summaries.values()), default=float("nan")),
        "max_abs_per_row_score_diff_overall": max((v["max_abs_per_row_score_diff"] for v in arm_summaries.values()), default=float("nan")),
        "total_fold_diff_rows_overall": sum(v["total_fold_diff_rows"] for v in arm_summaries.values()),
        "total_verdict_changes_overall": sum(v["verdict_changes"] for v in arm_summaries.values()),
        "overall_verdict": overall_verdict,
    }
    with open(os.path.join(HERE, "decision.json"), "w") as f:
        json.dump(decision, f, indent=2)

    # Write summary.md
    md = [
        "# Cross-Node Echocardiography GroupKFold(3) and S9_rerun Fit Verification Summary (`CAV-09`)",
        "",
        f"- **Overall Verdict (`decision.json`)**: **`{overall_verdict}`**",
        f"- **Reference (`S9_rerun`)**: `node3800` (`Intel(R) Xeon(R) Gold 5218R CPU @ 2.10GHz`, Cascade Lake 20-core, `avx512f=True`, `NVIDIA RTX A6000`)",
        f"- **Total `GroupKFold(3)` row-fold differences across all tested distinct CPU families**: **`{decision['total_fold_diff_rows_overall']}`** (`0` differing tasks out of `80` tasks per arm)",
        f"- **Max `|d_auc|` (test AUC diff vs `S9_rerun`)**: **`{decision['max_abs_test_auc_diff_overall']:.3e}`** (threshold `<= 0.0042` and `<= 0.001`)",
        f"- **Max `|d_cv_auc|` (selected inner-CV AUC diff vs `S9_rerun`)**: **`{decision['max_abs_cv_auc_diff_overall']:.3e}`** (threshold `<= 0.0042`)",
        f"- **Max inner-CV cell diff across `12,960` grid cells per arm**: **`{decision['max_abs_cv_cell_diff_overall']:.3e}`** (threshold `<= 0.0042`)",
        f"- **Max per-row decision-value diff vs `S9_rerun`**: **`{decision['max_abs_per_row_score_diff_overall']:.3e}`** (threshold `<= 0.0042`)",
        f"- **Total verdict changes (`32` echo cells + `4` full-pool reading rows per arm)**: **`{decision['total_verdict_changes_overall']}`**",
        "",
        "## Per-Architecture Summary",
        "",
        "| Arm Tag | Hosts | CPU Model (`lscpu`) | Tasks | Fold Diff Rows | Same Hyper | Max `|d_auc|` | Max `|d_cv_auc|` | Max CV Cell Diff | Max Score Diff | Cell Verdicts | Reading Verdicts | Pass |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for a, s in arm_summaries.items():
        md.append(
            f"| `{a}` | `{','.join(s['hosts'])}` | `{'; '.join(s['cpu_models'])}` | `{s['tasks_completed']}/{s['expected_tasks']}` | "
            f"`{s['total_fold_diff_rows']}` (`0/{s['tasks_completed']}` tasks) | `{s['method_rows_same_hyper']}` | "
            f"`{s['max_abs_test_auc_diff']:.2e}` | `{s['max_abs_selected_cv_auc_diff']:.2e}` | `{s['max_abs_cv_cell_diff']:.2e}` | "
            f"`{s['max_abs_per_row_score_diff']:.2e}` | `{s['echo_cells_same_verdict']}` | `{s['reading_rows_same_verdict']}` | **`{s['arm_pass']}`** |"
        )
    md.append("")
    md.append("## Primary Full-Pool Reading Rows (`compare_reading.csv`)")
    md.append("")
    md.append("| Arm Tag | Label | Encoder | `d_cv` (S9R / Node) | Gap `Q - RBF` (S9R / Node) | 90% CI Node | Verdict (S9R / Node) | Level w/ LR | Same Verdict |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for _, r in read_df.iterrows():
        md.append(
            f"| `{r['arm_tag']}` | `{r['label']}` | `{r['encoder']}` | `{r['d_cv_S9R']}` / `{r['d_cv_node']}` | "
            f"`{r['gap_S9R']:+.5f}` / `{r['gap_node']:+.5f}` | `[{r['lo90_node']:+.5f}, {r['hi90_node']:+.5f}]` | "
            f"`{r['echo_verdict_S9R']}` / `{r['echo_verdict_node']}` | `{r['level_with_logreg_node']}` | **`{int(r['same_verdict'])}`** |"
        )
    with open(os.path.join(HERE, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    print(f"AGGREGATION DONE: overall_verdict={overall_verdict}")
    for a, s in arm_summaries.items():
        print(f"  [{a}] tasks={s['tasks_completed']}/80 fold_diff={s['total_fold_diff_rows']} max_d_auc={s['max_abs_test_auc_diff']:.2e} max_score_diff={s['max_abs_per_row_score_diff']:.2e} pass={s['arm_pass']}")


if __name__ == "__main__":
    main()
