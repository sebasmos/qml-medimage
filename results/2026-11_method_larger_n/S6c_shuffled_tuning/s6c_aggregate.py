#!/usr/bin/env python
"""S6c aggregation with the reading fixed in RUNBOOK_S6c.md (same rule and same bootstrap as ../S6/s6_aggregate.py and ../S6b_medsiglip/s6b_aggregate.py).
Reads S6c/parts, the S5/S6/S6b parts of the same cells, the stored gaps_s6.csv and gaps_s6b.csv, and the per-row test scores on the cluster (never
committed).  Writes all_results.csv, gaps_s6c.csv, verdict_s6c.csv, levels_s6c.csv, tuning_edges.csv, s6c_facts.csv, README_S6c.md.
Usage: python s6c_aggregate.py [B]"""
import glob, json, os, sys
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); S5 = os.path.join(HERE, "..", "S5"); S6 = os.path.join(HERE, "..", "S6"); S6B = os.path.join(HERE, "..", "S6b_medsiglip"); sys.path.insert(0, S5)
import s5_lib as L
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000; MARGIN = 0.005; NEED = 4
SC5 = os.path.join(L.WORK, "scores"); SC6C = os.path.join(L.WORK, "scores_s6c")
ENCS = ["rad-dino", "medsiglip"]; QS = [8, 12, 16]; NS = [8000, 16000]; TOTAL = 240
SEL = {"rsel": dict(name="rad-dino (S6)", orig={"gm": "gm_orig", "un": "un_orig"}, sc=os.path.join(L.WORK, "scores_s6"), gaps=f"{S6}/gaps_s6.csv"),
       "msel": dict(name="medsiglip-v2 (S6b)", orig={"gm": "gm_msel", "un": "un_msel"}, sc=os.path.join(L.WORK, "scores_s6b"), gaps=f"{S6B}/gaps_s6b.csv")}
MNAME = {"gm": "GradMatch", "un": "Uncertainty"}
BETA_GRID = [0.25, 0.5, 1.0, 2.0]; GAMMA_FACTORS = [0.1, 0.3, 1, 3, 10]; C_GRID = [0.1, 0.3, 1, 3, 10, 30, 100]      # ../S6/s6_run.py
KEYS = ("cq", "cr", "oq", "or", "rq", "rr")            # c = S6c (random tuning subset), o = stored S6/S6b (first 4,000), r = random rows; q = quantum tuned, r = tuned RBF


def rows_of(d):
    return [r for f in sorted(glob.glob(f"{d}/parts/*.json")) for r in json.load(open(f))]


def cell_task(a):
    s, m, N, enc, q = a
    arm = f"{m}_{s}_sh"; oarm = SEL[s]["orig"][m]; osc = SEL[s]["sc"]
    src = {"c": (SC6C, arm), "o": (osc, oarm), "r": (SC5, "large")}
    def fn(k, d): return f"{src[k][0]}/{src[k][1]}_ins_{enc}_{q}_{N}_{d}.npz"
    dr = [d for d in range(5) if all(os.path.exists(fn(k, d)) for k in "cor")]
    if not dr: return None
    _, y, _, te = L.load(enc, "ins"); y = y[te]; n = len(y)
    S = {k: np.stack([np.load(fn(k[0], d))["quantum_tuned" if k[1] == "q" else "rbf_tuned"] for d in dr]) for k in KEYS}
    def stats(ix):
        A = {k: np.mean([L.auc_fast(y[ix], p[ix]) for p in S[k]]) for k in KEYS}
        gc, go, gr = A["cq"] - A["cr"], A["oq"] - A["or"], A["rq"] - A["rr"]
        return np.array([gc - gr, go - gr, gc - go, A["cq"] - A["rq"], A["cr"] - A["rr"], A["oq"] - A["rq"], A["or"] - A["rr"], A["cq"] - A["oq"], A["cr"] - A["or"],
                         gc, go, gr, A["cq"], A["cr"], A["oq"], A["or"], A["rq"], A["rr"]])
    pt = stats(np.arange(n))
    rs = np.random.RandomState(7 * q + N % 97); reps = np.full((B, len(pt)), np.nan)                 # same resamples as S6 and S6b
    for i in range(B):
        ix = rs.randint(0, n, n)
        if 0 < y[ix].sum() < n: reps[i] = stats(ix)
    lo, hi = np.nanpercentile(reps, 5, axis=0), np.nanpercentile(reps, 95, axis=0)
    pd_ = [L.auc_fast(y, p) - L.auc_fast(y, r) for p, r in zip(S["cq"], S["cr"])]
    return dict(selection=s, selection_encoder=SEL[s]["name"], method=m, N=N, encoder=enc, q=q, n_draws=len(dr),
                auc_quantum_coreset=pt[12], auc_rbf_coreset=pt[13], auc_quantum_coreset_first4000=pt[14], auc_rbf_coreset_first4000=pt[15], auc_quantum_random=pt[16], auc_rbf_random=pt[17],
                gap_coreset=pt[9], gap_coreset_first4000=pt[10], gap_random=pt[11], diff=pt[0], ci90_low=lo[0], ci90_high=hi[0],
                matters=bool(abs(pt[0]) > MARGIN and (lo[0] > 0 or hi[0] < 0)), sign=int(np.sign(pt[0])),
                gap_coreset_min_draw=float(np.min(pd_)), gap_coreset_max_draw=float(np.max(pd_)),
                diff_first4000_recomputed=pt[1], diff_first4000_ci90_low=lo[1], diff_first4000_ci90_high=hi[1],
                diff_change=pt[2], diff_change_ci90_low=lo[2], diff_change_ci90_high=hi[2],
                level_quantum_vs_random=pt[3], level_quantum_vs_random_ci90_low=lo[3], level_quantum_vs_random_ci90_high=hi[3],
                level_rbf_vs_random=pt[4], level_rbf_vs_random_ci90_low=lo[4], level_rbf_vs_random_ci90_high=hi[4],
                level_quantum_vs_random_first4000=pt[5], level_rbf_vs_random_first4000=pt[6],
                level_quantum_change=pt[7], level_quantum_change_ci90_low=lo[7], level_quantum_change_ci90_high=hi[7],
                level_rbf_change=pt[8], level_rbf_change_ci90_low=lo[8], level_rbf_change_ci90_high=hi[8])


def edges(df, group):
    out = []
    for meth, pat, grid, kname in (("quantum_tuned", r"beta=([^;]+)", BETA_GRID, "quantum"), ("rbf_tuned", r"gamma_factor=([^;]+)", GAMMA_FACTORS, "rbf")):
        x = df[df.method == meth]; bw = x.hyper.str.extract(pat)[0].astype(float); C = x.hyper.str.extract(r"C=([^;]+)")[0].astype(float)
        out.append(dict(arms=group, kernel=kname, tasks=len(x), bandwidth_lower_edge=int((bw == grid[0]).sum()), bandwidth_upper_edge=int((bw == grid[-1]).sum()),
                        C_lower_edge=int((C == C_GRID[0]).sum()), C_upper_edge=int((C == C_GRID[-1]).sum()), inner_cv_auc_mean=float(x.cv_auc.mean()), test_auc_mean=float(x.auc.mean())))
    return out


if __name__ == "__main__":
    rc = pd.DataFrame(rows_of(HERE)); r5 = pd.DataFrame(rows_of(S5)); r6 = pd.DataFrame(rows_of(S6)); r6b = pd.DataFrame(rows_of(S6B))
    for x in (rc, r5, r6, r6b): x["N"] = x["N"].astype(str)
    sN = [str(n) for n in NS]
    r5 = r5[(r5.arm == "large") & (r5.label == "ins") & r5.N.isin(sN)]; r6 = r6[r6.arm.isin(["gm_orig", "un_orig"]) & r6.N.isin(sN)]; r6b = r6b[r6b.arm.isin(["gm_msel", "un_msel"]) & r6b.N.isin(sN)]
    allr = pd.concat([rc, r6, r6b, r5]); allr.to_csv(f"{HERE}/all_results.csv", index=False)
    done = len(set(zip(rc.arm, rc.encoder, rc.q, rc.N, rc.draw))) if len(rc) else 0
    cells = [(s, m, N, e, q) for s in SEL for m in MNAME for N in NS for e in ENCS for q in QS]
    with ProcessPoolExecutor(4) as ex: res = [r for r in ex.map(cell_task, cells) if r]
    G = pd.DataFrame(res)
    st = []
    for s in SEL:
        g = pd.read_csv(SEL[s]["gaps"])[["method", "N", "encoder", "q", "diff", "ci90_low", "ci90_high"]].rename(columns={"diff": "diff_first4000_stored", "ci90_low": "stored_ci90_low", "ci90_high": "stored_ci90_high"})
        g["method"] = g.method.map({v: k for k, v in SEL[s]["orig"].items()}); g["selection"] = s; st.append(g.dropna(subset=["method"]))
    G = G.merge(pd.concat(st), on=["selection", "method", "N", "encoder", "q"], how="left")
    G["stored_mismatch"] = np.maximum.reduce([(G.diff_first4000_recomputed - G.diff_first4000_stored).abs(), (G.diff_first4000_ci90_low - G.stored_ci90_low).abs(), (G.diff_first4000_ci90_high - G.stored_ci90_high).abs()])
    G.to_csv(f"{HERE}/gaps_s6c.csv", index=False)
    V, LV = [], []
    for (s, m, N), g in G.groupby(["selection", "method", "N"], sort=False):
        pos, neg = int(((g.matters) & (g.sign > 0)).sum()), int(((g.matters) & (g.sign < 0)).sum()); comp = bool(len(g) == 6 and (g.n_draws == 5).all()); rm = bool(comp and max(pos, neg) >= NEED)
        V.append(dict(selection_encoder=SEL[s]["name"], method=MNAME[m], N=N, cells=len(g), complete=comp, cells_matter_higher=pos, cells_matter_lower=neg, rows_matter=rm,
                      rows_matter_sign=(0 if not rm else (1 if pos >= NEED else -1)), mean_diff=g["diff"].mean(), min_diff=g["diff"].min(), max_diff=g["diff"].max(),
                      mean_diff_first4000_stored=g.diff_first4000_stored.mean(), min_diff_first4000_stored=g.diff_first4000_stored.min(), max_diff_first4000_stored=g.diff_first4000_stored.max()))
        LV.append(dict(selection_encoder=SEL[s]["name"], method=MNAME[m], N=N, cells=len(g),
                       quantum_coreset_minus_random_first4000=g.level_quantum_vs_random_first4000.mean(), quantum_coreset_minus_random_shuffled=g.level_quantum_vs_random.mean(), quantum_change=g.level_quantum_change.mean(),
                       quantum_change_cells_interval_above_zero=int((g.level_quantum_change_ci90_low > 0).sum()), quantum_change_cells_interval_below_zero=int((g.level_quantum_change_ci90_high < 0).sum()),
                       rbf_coreset_minus_random_first4000=g.level_rbf_vs_random_first4000.mean(), rbf_coreset_minus_random_shuffled=g.level_rbf_vs_random.mean(), rbf_change=g.level_rbf_change.mean(),
                       rbf_change_cells_interval_above_zero=int((g.level_rbf_change_ci90_low > 0).sum()), rbf_change_cells_interval_below_zero=int((g.level_rbf_change_ci90_high < 0).sum())))
    V = pd.DataFrame(V); V.to_csv(f"{HERE}/verdict_s6c.csv", index=False); LV = pd.DataFrame(LV); LV.to_csv(f"{HERE}/levels_s6c.csv", index=False)
    E = pd.DataFrame(edges(rc, "S6c: coreset rows, random tuning subset") + edges(pd.concat([r6, r6b]), "S6 and S6b: same coreset rows, first 4,000 tuning") + edges(r5, "S5: random rows (stored)")) if len(rc) else pd.DataFrame()
    E.to_csv(f"{HERE}/tuning_edges.csv", index=False)
    SH = pd.read_csv(f"{HERE}/shuffle_stats.csv") if os.path.exists(f"{HERE}/shuffle_stats.csv") else pd.DataFrame()
    complete = done >= TOTAL and len(G) == 48 and bool((G.n_draws == 5).all())
    status = f"complete: {done} of {TOTAL} downstream tasks" if done >= TOTAL else f"incomplete: {done} of {TOTAL} downstream tasks"
    Vc = V[V.complete]; nm = int(Vc.rows_matter.sum()); cm = G[G.matters]
    F = []
    def fact(k, v, note): F.append(dict(key=k, value=v, note=note))
    t = []
    t.append("# README_S6c: coreset arms at 8,000 and 16,000 rows with a seeded random tuning subset\n")
    t.append(f"Status: **{status}.** Design and fixed reading: `RUNBOOK_S6c.md` (committed and pushed before any job). This is a **dated post hoc robustness check** (designed 14 Nov 2026, after the S6 and S6b results and the tuning-subset finding were known); the decision rule is the one fixed for S6 and S6b before their results. S6 (`../S6/README_S6.md`) and S6b (`../S6b_medsiglip/README_S6b.md`) tuned every model on the first 4,000 selected rows, which hold no study with a pathology finding; here the same selected rows are used, the tuning subset is a seeded random 4,000 of them, and nothing else changes. Nothing of S5, S6 or S6b was changed.\n")
    t.append("## Plain outcome against the fixed rule\n")
    if len(Vc) == 0:
        t.append("No (selection encoder, method, N) combination is complete yet, so no reading is given.\n")
    else:
        mx = float(G["diff"].abs().max()); gcmin, gcmax = float(G.gap_coreset.min()), float(G.gap_coreset.max())
        scope = "all 8 (selection encoder, method, N) combinations" if len(Vc) == 8 else f"the {len(Vc)} complete combinations; the others are incomplete and carry no reading"
        if nm == 0:
            t.append(f"**Tie unchanged (outcome 1 of the runbook), for {scope}.** With a seeded random 4,000-row tuning subset no shift of the quantum minus tuned RBF gap above 0.005 AUC against random rows was detected (max |difference| {mx:.4f} over {len(G)} cells; with the first-4,000 tuning of S6 and S6b the same cells had max |difference| {float(G.diff_first4000_stored.abs().max()):.4f}). The quantum kernel neither gains nor loses against the tuned RBF kernel from the choice of rows at 8,000 and 16,000 rows, and this reading does not depend on the tuning subset having been the first 4,000 selected rows. The quantum minus tuned RBF gap on the selected rows lies between {gcmin:+.4f} and {gcmax:+.4f} AUC over the cells (5-draw means, descriptive, no interval). This does not show that the choice of rows is irrelevant in general.\n")
        else:
            for r in Vc[Vc.rows_matter].itertuples():
                t.append(f"**{'Gain' if r.rows_matter_sign > 0 else 'Loss'} for the quantum kernel on the selected rows with the random tuning subset: {r.selection_encoder}, {r.method}, N = {r.N}** ({r.cells_matter_higher} cells higher, {r.cells_matter_lower} cells lower, mean difference {r.mean_diff:+.4f}). By the runbook the S6 and S6b reading at this size is stated as dependent on the tuning subset.\n")
            t.append(f"The other complete combinations do not matter by the rule. Max |difference| {mx:.4f} over {len(G)} cells.\n")
        if len(cm): t.append(f"Single cells that matter by the cell rule (|difference| > 0.005 and interval excluding 0), {len(cm)} of {len(G)}: " + "; ".join(f"{r.selection_encoder} {MNAME[r.method]} N={r.N} {r.encoder} q={r.q} diff {r.diff:+.4f} [{r.ci90_low:+.4f}, {r.ci90_high:+.4f}]" for r in cm.itertuples()) + ".\n")
        else: t.append(f"No single cell matters by the cell rule (0 of {len(G)}).\n")
        ex = G[(G.ci90_low > 0) | (G.ci90_high < 0)]; exo = G[(G.stored_ci90_low > 0) | (G.stored_ci90_high < 0)]
        t.append(f"Below the margin (descriptive): the 90 percent interval of the difference excludes zero in {len(ex)} of {len(G)} cells ({int((ex['diff'] < 0).sum())} negative, {int((ex['diff'] > 0).sum())} positive); with the first-4,000 tuning it did in {len(exo)} of the same cells ({int((exo.diff_first4000_stored < 0).sum())} negative, {int((exo.diff_first4000_stored > 0).sum())} positive). Mean difference over the cells {float(G['diff'].mean()):+.4f} (first-4,000 tuning {float(G.diff_first4000_stored.mean()):+.4f}). Change of the difference, random tuning subset minus first-4,000 tuning: mean {float(G.diff_change.mean()):+.4f}, range {float(G.diff_change.min()):+.4f} to {float(G.diff_change.max()):+.4f}; its interval excludes zero in {int(((G.diff_change_ci90_low > 0) | (G.diff_change_ci90_high < 0)).sum())} cells.\n")
        mm = float(G.stored_mismatch.max())
        t.append(f"Pipeline check: the S6 and S6b differences and intervals of these {len(G)} cells, recomputed here from the stored scores with the same resamples, agree with the stored `gaps_s6.csv` and `gaps_s6b.csv` to {mm:.1e} (limit 1e-9: {'met' if mm <= 1e-9 else 'NOT met, read the cell table'}).\n")
        dq_o, dq_c = float(G.level_quantum_vs_random_first4000.mean()), float(G.level_quantum_vs_random.mean()); dr_o, dr_c = float(G.level_rbf_vs_random_first4000.mean()), float(G.level_rbf_vs_random.mean())
        t.append("## Level of the models on the selected rows (secondary, descriptive, rule of reading set in the runbook)\n")
        if dq_o < 0:
            shq = 1 - dq_c / dq_o; shr = (1 - dr_c / dr_o) if dr_o < 0 else float("nan")
            word = "is not explained by the tuning subset" if shq < 0.25 else ("is largely explained by the tuning subset" if shq > 0.75 else "is explained in part by the tuning subset")
            t.append(f"**The lower test AUC on the selected rows at 8,000 and 16,000 rows {word}.** Mean test AUC of the tuned quantum kernel, selected rows minus random rows, over the {len(G)} cells: {dq_o:+.4f} with the first-4,000 tuning and {dq_c:+.4f} with the random tuning subset (shrinkage {100 * shq:.0f} percent). Tuned RBF kernel: {dr_o:+.4f} and {dr_c:+.4f} (shrinkage {100 * shr:.0f} percent). The paired change of the level (random tuning subset minus first-4,000 tuning, same rows, same test patients) has a 90 percent interval above zero in {int((G.level_quantum_change_ci90_low > 0).sum())} and below zero in {int((G.level_quantum_change_ci90_high < 0).sum())} of {len(G)} cells for the quantum kernel, and above zero in {int((G.level_rbf_change_ci90_low > 0).sum())} and below zero in {int((G.level_rbf_change_ci90_high < 0).sum())} cells for the tuned RBF kernel.\n")
            fact("level_shrinkage_quantum", shq, "1 minus (S6c deficit / stored deficit), mean over the cells, quantum kernel"); fact("level_shrinkage_rbf", shr, "the same for the tuned RBF kernel"); fact("level_reading", word, "sentence by the thresholds of the runbook (below 0.25, above 0.75, in between)")
        else:
            t.append(f"The stored mean level difference of the quantum kernel (selected minus random rows) is not negative ({dq_o:+.4f}), so no sentence on its explanation is written. With the random tuning subset it is {dq_c:+.4f}; tuned RBF {dr_o:+.4f} and {dr_c:+.4f}.\n")
        t.append(LV.round(4).to_markdown(index=False) + "\n")
        for k, v, note in (("cells", len(G), "cells (selection encoder, method, N, downstream encoder, q)"), ("tasks_done", done, "downstream tasks finished of 240"), ("combinations_complete", len(Vc), "(selection encoder, method, N) combinations with 6 cells of 5 draws"),
                           ("combinations_matter", nm, "combinations where the choice of rows matters by the fixed rule"), ("cells_matter", len(cm), "cells that matter by the cell rule"), ("max_abs_diff", mx, "largest absolute coreset minus random difference of the gap, S6c"),
                           ("max_abs_diff_first4000_stored", float(G.diff_first4000_stored.abs().max()), "the same cells with the first-4,000 tuning (stored S6 and S6b)"), ("mean_diff", float(G["diff"].mean()), "mean difference over the cells, S6c"),
                           ("mean_diff_first4000_stored", float(G.diff_first4000_stored.mean()), "mean difference, stored"), ("cells_interval_excludes_zero", len(ex), "cells whose 90 percent interval excludes zero, S6c"),
                           ("cells_interval_excludes_zero_negative", int((ex["diff"] < 0).sum()), "of these, negative"), ("cells_interval_excludes_zero_positive", int((ex["diff"] > 0).sum()), "of these, positive"),
                           ("cells_interval_excludes_zero_first4000_stored", len(exo), "the same count with the first-4,000 tuning"), ("gap_coreset_min_cell", gcmin, "smallest quantum minus tuned RBF gap on the selected rows, cell means"), ("gap_coreset_max_cell", gcmax, "largest"),
                           ("diff_change_mean", float(G.diff_change.mean()), "mean change of the difference, S6c minus stored"), ("diff_change_max_abs", float(G.diff_change.abs().max()), "largest absolute change of the difference"),
                           ("level_quantum_first4000", dq_o, "mean test AUC of the tuned quantum kernel, selected minus random rows, first-4,000 tuning"), ("level_quantum_shuffled", dq_c, "the same with the random tuning subset"),
                           ("level_rbf_first4000", dr_o, "tuned RBF kernel, first-4,000 tuning"), ("level_rbf_shuffled", dr_c, "tuned RBF kernel, random tuning subset"),
                           ("level_quantum_change_mean", float(G.level_quantum_change.mean()), "mean paired change of the quantum level, S6c minus stored"), ("level_rbf_change_mean", float(G.level_rbf_change.mean()), "the same for the tuned RBF kernel"),
                           ("level_quantum_change_cells_above_zero", int((G.level_quantum_change_ci90_low > 0).sum()), "cells whose interval of the quantum level change lies above zero"),
                           ("level_rbf_change_cells_above_zero", int((G.level_rbf_change_ci90_low > 0).sum()), "the same for the tuned RBF kernel"), ("stored_mismatch_max", mm, "largest absolute deviation of the recomputed from the stored S6 and S6b cell values")):
            fact(k, v, note)
    if len(SH):
        t.append("## Tuning rows after the shuffle\n")
        t.append(f"Share of studies with a pathology finding among the 4,000 tuning rows, over the {len(SH)} selections: {SH.pathology_share_tuning_rows_shuffled.mean():.3f} (min {SH.pathology_share_tuning_rows_shuffled.min():.3f}, max {SH.pathology_share_tuning_rows_shuffled.max():.3f}) after the shuffle against {SH.pathology_share_tuning_rows_first4000.max():.3f} (largest value) before, and {SH.pathology_share_selection.mean():.3f} in the whole selections. Share of privately insured among the tuning rows: {SH.private_share_tuning_rows_shuffled.mean():.3f} after, {SH.private_share_tuning_rows_first4000.mean():.3f} before, {SH.private_share_selection.mean():.3f} in the whole selections. Per selection (shares and seeds only): `shuffle_stats.csv`.\n")
        fact("selections", len(SH), "stored selections reused (2 selection encoders, 2 methods, 2 sizes, 5 seeds)"); fact("pathology_share_tuning_rows_shuffled_mean", float(SH.pathology_share_tuning_rows_shuffled.mean()), "share of studies with a pathology finding among the tuning rows after the shuffle, mean")
        fact("pathology_share_tuning_rows_shuffled_min", float(SH.pathology_share_tuning_rows_shuffled.min()), "min over the selections"); fact("pathology_share_tuning_rows_shuffled_max", float(SH.pathology_share_tuning_rows_shuffled.max()), "max over the selections")
        fact("pathology_share_tuning_rows_first4000_max", float(SH.pathology_share_tuning_rows_first4000.max()), "largest share before the shuffle"); fact("private_share_tuning_rows_shuffled_mean", float(SH.private_share_tuning_rows_shuffled.mean()), "share of privately insured among the tuning rows after the shuffle")
        fact("private_share_tuning_rows_first4000_mean", float(SH.private_share_tuning_rows_first4000.mean()), "before the shuffle"); fact("private_share_selection_mean", float(SH.private_share_selection.mean()), "in the whole selections")
    if len(E):
        t.append("## Tuning: grid edges for both kernels\n")
        t.append("Quantum grid: beta in {0.25, 0.5, 1, 2} x C in {0.1 .. 100} (28 points). RBF grid: gamma factor in {0.1, 0.3, 1, 3, 10} x the same C (35 points). Same tuning rows and folds for both kernels in every task. Counts of tasks whose selected value is at an edge:\n")
        t.append(E.round(4).to_markdown(index=False) + "\n")
        for r in E.itertuples():
            tag = ("s6c" if r.arms.startswith("S6c") else ("first4000" if r.arms.startswith("S6 and") else "random")) + "_" + r.kernel
            fact(f"edge_bandwidth_lower_{tag}", r.bandwidth_lower_edge, f"tasks of {r.tasks} at the smallest bandwidth value of the grid; {r.arms}"); fact(f"edge_bandwidth_upper_{tag}", r.bandwidth_upper_edge, "at the largest")
            fact(f"edge_C_lower_{tag}", r.C_lower_edge, "at the smallest C"); fact(f"edge_C_upper_{tag}", r.C_upper_edge, "at the largest C"); fact(f"tasks_{tag}", r.tasks, "tasks")
    t.append("## Bounds of the statement\n")
    t.append("Post hoc check. Two selection methods (GradMatch, Uncertainty), two selection encoders, two sizes (8,000 and 16,000), the 5 stored selections per combination (not rerun; the five selection seeds act on one pool and are not independent replicates), one shuffle seed per selection, one fixed 6,000-row test set shared with S5, S6 and S6b, selection label has_pathology and downstream label insurance. The intervals resample test patients only, conditional on the selections and the shuffle. The random arm was not rerun: stored S5 `large` scores. The GradMatch selections carry the solver labels of S6 and S6b. Cell tables are exploratory and unadjusted. No independent review of this folder has been made yet.\n")
    t.append("## Result: coreset minus random gap (primary reading)\n")
    t.append("Gap = AUC(quantum tuned) minus AUC(tuned RBF). Difference = coreset gap minus random gap at the same N (5 draws each, paired patient-clustered 90 percent bootstrap over the 6,000 test rows, 1,000 resamples, same resamples as S6 and S6b). Rule: a cell matters if |difference| > 0.005 and the interval excludes 0; the choice of rows matters for a combination if at least 4 of 6 cells agree in sign. Columns `*_first4000_stored` = the same cells in S6 or S6b.\n")
    if len(V): t.append(V.round(4).to_markdown(index=False) + "\n")
    t.append("Cell level (exploratory, unadjusted):\n")
    if len(G): t.append(G[["selection_encoder", "method", "N", "encoder", "q", "n_draws", "auc_quantum_coreset", "auc_rbf_coreset", "auc_quantum_coreset_first4000", "auc_rbf_coreset_first4000", "auc_quantum_random", "auc_rbf_random", "gap_coreset", "gap_random", "diff", "ci90_low", "ci90_high", "matters", "diff_first4000_stored"]].round(4).to_markdown(index=False) + "\n")
    t.append("Files: `all_results.csv` (one row per task and model: S6c arms, the stored S6 and S6b arms of the same cells, the stored random arm), `gaps_s6c.csv` (cells, with levels and changes), `verdict_s6c.csv` (reading per combination), `levels_s6c.csv`, `tuning_edges.csv`, `shuffle_stats.csv`, `s6c_facts.csv` (single numbers), `parts/` (task aggregates), `logs/`. Row-level selections and test scores stay on the cluster outside git. Commands: `REPRODUCE.md`.\n")
    pd.DataFrame(F).to_csv(f"{HERE}/s6c_facts.csv", index=False)
    open(f"{HERE}/README_S6c.md", "w").write("\n".join(t))
    print(status, "complete" if complete else "INCOMPLETE"); print(V.round(4).to_string()); print(LV.round(4).to_string())
