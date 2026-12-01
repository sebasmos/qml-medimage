#!/usr/bin/env python
"""S9R comparison of the rerun with the stored S9 (aggregates only; per-row scores are read on the cluster and reduced to one maximum difference per task).
Applies the decision rule of RUNBOOK_S9R.md.  Writes compare_tasks.csv, compare_cache.csv, compare_reading.csv, echo_cells.csv, echo_edge_shares.csv, compare_summary.json.
  python s9r_compare.py            (after s9r_aggregate.py)"""
import glob, json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); S9 = os.path.abspath(os.path.join(HERE, "..", "S9"))
SMOKE = os.environ.get("S9R_SMOKE", "") == "1"
WORK = "/orcd/pool/005/sebasmos/s9r_smoke" if SMOKE else "/orcd/pool/005/sebasmos/s9r_scale"
OUT = os.path.join(WORK, "out") if SMOKE else HERE
OLD = os.path.expanduser("~/orcd/pool/s9_scale")
TOL = 0.001; EQ = 0.005
EXPECT = {"cov": 80, "echo": 80, "fair": 2, "lr": 2, "covtune": 5}


def cval(h):
    for s in h.split(";"):
        if s.startswith("C="):
            return float(s[2:])
    return np.nan


def main():
    G = json.load(open(os.path.join(S9, "grids.json")))
    dom = {"cov": "cov", "covtune": "cov", "echo": "echo", "fair": "fair"}
    old = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(S9, "parts", "*.json"))}
    new = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(OUT, "parts", "*.json"))}
    rows = []
    for k in sorted(old):
        if k not in new:
            continue
        so = os.path.join(OLD, "scores", k + ".npz"); sn = os.path.join(WORK, "scores", k + ".npz")
        zo = np.load(so) if os.path.exists(so) else None; zn = np.load(sn) if os.path.exists(sn) else None
        for a in old[k]:
            b = [r for r in new[k] if r["method"] == a["method"]][0]; m = a["method"]
            sd = float(np.max(np.abs(zo[m] - zn[m]))) if (zo is not None and zn is not None and zo[m].shape == zn[m].shape) else np.nan
            rec = dict(task=k, arm=a["arm"], label=a["label"], encoder=a["encoder"], d=a["d"], N=a["N"], draw=a["draw"], method=m, auc_S9=a["auc"], auc_rerun=b["auc"], d_auc=b["auc"] - a["auc"],
                       cv_auc_S9=a["cv_auc"], cv_auc_rerun=b["cv_auc"], d_cv_auc=b["cv_auc"] - a["cv_auc"], f1_S9=a["f1"], f1_rerun=b["f1"], hyper_S9=a["hyper"], hyper_rerun=b["hyper"], same_hyper=int(a["hyper"] == b["hyper"]),
                       same_N=int(a["N_train"] == b["N_train"] and a["N_test"] == b["N_test"] and a["pos_train"] == b["pos_train"]), max_abs_score_diff=sd, C_edge_S9=a.get("C_edge", np.nan), C_edge_rerun=b.get("C_edge", np.nan),
                       bw_edge_S9=a["bw_edge"], bw_edge_rerun=b["bw_edge"])
            rec["auc_within_tol"] = int(abs(rec["d_auc"]) <= TOL)
            rows.append(rec)
    T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "compare_tasks.csv"), index=False)
    per_task = T.groupby("task").agg(arm=("arm", "first"), max_abs_d_auc=("d_auc", lambda x: float(np.abs(x).max())), max_abs_d_cv=("d_cv_auc", lambda x: float(np.abs(x).max())), same_hyper=("same_hyper", "min")).reset_index() if len(T) else pd.DataFrame()
    n_arm = {a: int((per_task.arm == a).sum()) if len(per_task) else 0 for a in EXPECT}
    # inner-CV cache, cell by cell (task, kernel, bandwidth, C)
    crow = []
    for f in sorted(glob.glob(os.path.join(WORK, "cache", "*.json"))):
        k = os.path.basename(f); g = os.path.join(OLD, "cache", k)
        if not os.path.exists(g):
            continue
        a = json.load(open(g)); b = json.load(open(f)); arm = k.split("_")[0]
        for key in set(a) & set(b):
            crow.append((arm, key.split("|")[0], abs(a[key] - b[key])))
        crow.append((arm, "cells_only_in_one", float(len(set(a) ^ set(b)))))
    Cc = pd.DataFrame(crow, columns=["arm", "kernel", "absdiff"])
    if len(Cc):
        only = Cc[Cc.kernel == "cells_only_in_one"].groupby("arm").absdiff.sum(); Cc = Cc[Cc.kernel != "cells_only_in_one"]
        cs = Cc.groupby(["arm", "kernel"]).absdiff.agg(cells="size", max_abs_diff="max", mean_abs_diff="mean", share_above_1e6=lambda x: float((x > 1e-6).mean()), share_above_0001=lambda x: float((x > 1e-3).mean()),
                                                      share_above_0005=lambda x: float((x > 5e-3).mean())).reset_index()
        cs["cells_only_in_one_run"] = cs.arm.map(only).fillna(0).astype(int)
    else:
        cs = pd.DataFrame()
    cs.to_csv(os.path.join(OUT, "compare_cache.csv"), index=False)
    # echo cells with C edge shares (the F4 fallback table)
    def echo_tables(parts, bfile, tag):
        E = pd.DataFrame([r for rs in parts.values() for r in rs if r["arm"] == "echo" and r["method"] in ("quantum_tuned", "rbf_tuned")])
        if not len(E):
            return pd.DataFrame(), pd.DataFrame()
        E["C"] = E.hyper.map(cval); E["kern"] = E.method.map({"quantum_tuned": "q", "rbf_tuned": "r"})
        E["C_top"] = [int(c == G["echo"]["C_" + k][-1]) for c, k in zip(E.C, E.kern)]; E["C_bottom"] = [int(c == G["echo"]["C_" + k][0]) for c, k in zip(E.C, E.kern)]
        E["Ns"] = E.N.astype(str); E["ds"] = np.where(E.d.astype(int) == 128, "128", "full")
        cell = E.groupby(["label", "encoder", "ds", "Ns", "kern"]).agg(n=("C_edge", "size"), C_edge=("C_edge", "mean"), C_top=("C_top", "mean"), C_bottom=("C_bottom", "mean"), bw_edge=("bw_edge", "mean")).unstack("kern")
        cell.columns = [f"{a}_{'quantum' if b == 'q' else 'rbf'}" for a, b in cell.columns]; cell = cell.reset_index().rename(columns={"ds": "d", "Ns": "N", "n_quantum": "n_draws"}).drop(columns=["n_rbf"])
        if os.path.exists(bfile):
            B = pd.read_csv(bfile, dtype={"d": str, "N": str})
            cell = B[["label", "encoder", "d", "N", "n_test_rows", "n_test_patients", "auc_quantum", "auc_rbf", "auc_logreg_d", "cv_quantum", "gap_q_rbf", "gap_lo90", "gap_hi90", "gap_q_logreg", "gap_q_logreg_lo90", "gap_q_logreg_hi90"]].merge(cell, on=["label", "encoder", "d", "N"], how="outer")
            cell["verdict_vs_rbf"] = np.where(cell.gap_lo90 > EQ, "BEATS", np.where((cell.gap_lo90 > -EQ) & (cell.gap_hi90 < EQ), "equivalent", "inconclusive"))
        cell.insert(0, "run", tag)
        tot = []
        for scope, S in (("all 80 tasks", E), ("full pool, 8 tasks", E[E.Ns == "full"])):
            for kk, nm in (("q", "quantum"), ("r", "rbf")):
                s = S[S.kern == kk]
                tot.append(dict(run=tag, scope=scope, kernel=nm, tasks=len(s), C_edge_share=s.C_edge.mean(), C_top_share=s.C_top.mean(), C_bottom_share=s.C_bottom.mean(), bw_edge_share=s.bw_edge.mean(), C_grid=f"{G['echo']['C_' + kk][0]}..{G['echo']['C_' + kk][-1]}"))
        return cell, pd.DataFrame(tot)
    c1, t1 = echo_tables(new, os.path.join(OUT, "B_echo.csv"), "rerun"); c0, t0 = echo_tables(old, os.path.join(S9, "B_echo.csv"), "S9_stored")
    pd.concat([c1, c0]).to_csv(os.path.join(OUT, "echo_cells.csv"), index=False); pd.concat([t1, t0]).to_csv(os.path.join(OUT, "echo_edge_shares.csv"), index=False)
    # reading rows
    def reading(folder):
        f = os.path.join(folder, "reading.csv")
        if not os.path.exists(f):
            return None
        Rd = pd.read_csv(f); Rd["key"] = Rd.item + "|" + Rd.get("label", pd.Series([""] * len(Rd))).fillna("").astype(str) + "|" + Rd.get("encoder", pd.Series([""] * len(Rd))).fillna("").astype(str)
        if "lo90" in Rd and "hi90" in Rd:
            isb = Rd.item == "b_echo_quantum_vs_rbf"
            Rd["echo_verdict"] = np.where(~isb, "", np.where(Rd.lo90 > EQ, "BEATS", np.where((Rd.lo90 > -EQ) & (Rd.hi90 < EQ), "equivalent", "inconclusive")))
        return Rd.set_index("key")
    r0, r1 = reading(S9), reading(OUT); rr = []; RULE = ["supported", "matches", "level_with_logreg", "echo_verdict", "q_cv", "d_cv"]; INFO = ["best_classical"]
    if r0 is not None and r1 is not None:
        for key in r0.index:
            rec = dict(reading_row=key, in_rerun=int(key in r1.index)); same = key in r1.index
            for c in RULE + INFO + ["gap", "diff", "lo90", "hi90", "lo90_testrows", "lo90_two_level"]:
                a = r0.loc[key, c] if c in r0 else np.nan; b = r1.loc[key, c] if (key in r1.index and c in r1) else np.nan
                rec[c + "_S9"] = a; rec[c + "_rerun"] = b
                if c in RULE and not (pd.isna(a) and pd.isna(b)) and str(a) != str(b):
                    same = False
            rec["same_verdict"] = int(same); rr.append(rec)
    Rc = pd.DataFrame(rr); Rc.to_csv(os.path.join(OUT, "compare_reading.csv"), index=False)
    # decision
    complete = (n_arm == EXPECT) and len(new) == 169
    n_fail_auc = int((per_task.max_abs_d_auc > TOL).sum()) if len(per_task) else None
    all_auc = bool(complete and n_fail_auc == 0); all_verdict = bool(len(Rc) == 7 and Rc.same_verdict.all())
    max_cv = float(per_task.max_abs_d_cv.max()) if len(per_task) else None
    max_cell = float(cs.max_abs_diff.max()) if len(cs) else None
    if not complete:
        dec = "INCOMPLETE: no decision"
    elif all_auc and all_verdict:
        dec = "S9 STANDS" + (" (inner-CV values also reproduce: the F4 amendment 2 mismatch is not in the S9 production path)" if (max_cell is not None and max_cell <= TOL and max_cv <= TOL) else " (test AUC and verdicts reproduce; mismatch is inner-CV only)")
    else:
        dec = "PAPER USES THE RERUN; stored S9 kept as reported"
    summ = dict(decision=dec, complete=bool(complete), tasks_compared=int(len(per_task)), tasks_per_arm=n_arm, expected_per_arm=EXPECT, tolerance_test_auc=TOL, tasks_test_auc_outside_tolerance=n_fail_auc,
                max_abs_test_auc_diff=float(per_task.max_abs_d_auc.max()) if len(per_task) else None, max_abs_test_auc_diff_by_arm={a: float(per_task[per_task.arm == a].max_abs_d_auc.max()) for a in EXPECT if n_arm[a]},
                max_abs_selected_cv_auc_diff=max_cv, tasks_selected_cv_outside_tolerance=int((per_task.max_abs_d_cv > TOL).sum()) if len(per_task) else None, max_abs_cv_cell_diff=max_cell, cv_cells_compared=int(cs.cells.sum()) if len(cs) else 0,
                method_rows_same_hyper=f"{int(T.same_hyper.sum())} of {len(T)}" if len(T) else None, method_rows_same_split_sizes=f"{int(T.same_N.sum())} of {len(T)}" if len(T) else None,
                max_abs_per_row_score_diff=float(T.max_abs_score_diff.max()) if len(T) else None, reading_rows=int(len(Rc)), reading_rows_same_verdict=int(Rc.same_verdict.sum()) if len(Rc) else 0,
                failed_claims=sorted(os.path.basename(f) for f in glob.glob(os.path.join(WORK, "claims", "*.failed"))))
    json.dump(summ, open(os.path.join(OUT, "compare_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
