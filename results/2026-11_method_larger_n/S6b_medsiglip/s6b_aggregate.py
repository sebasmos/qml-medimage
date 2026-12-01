#!/usr/bin/env python
"""S6b aggregation with the reading fixed in RUNBOOK_S6b.md (same rule and same bootstrap as ../S6/s6_aggregate.py).
Reads S6b/parts, S5/parts ("large" random arm), S6/parts ("rand_s6" random arm at N = 2,370), S6/gaps_s6.csv (for the side-by-side column) and the
per-row scores on the cluster (never committed).  Writes all_results.csv, gaps_s6b.csv, verdict_s6b.csv, sel_summary.csv, README_S6b.md.
Usage: python s6b_aggregate.py [B]"""
import glob, json, os, sys
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); S5 = os.path.join(HERE, "..", "S5"); S6 = os.path.join(HERE, "..", "S6"); sys.path.insert(0, S5)
import s5_lib as L
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000; MARGIN = 0.005; NEED = 4
SC5 = os.path.join(L.WORK, "scores"); SC6 = os.path.join(L.WORK, "scores_s6"); SC6B = os.path.join(L.WORK, "scores_s6b")
ENCS = ["rad-dino", "medsiglip"]; QS = [8, 12, 16]; METHODS = {"gm_msel": "GradMatch (type 9)", "un_msel": "Uncertainty (type 11)"}; NS = [2000, 2370, 8000, 16000]
S6NAME = {"gm_msel": "gm_orig", "un_msel": "un_orig"}; TOTAL = 240


def rows_of(d):
    return [r for f in sorted(glob.glob(f"{d}/parts/*.json")) for r in json.load(open(f))]


r6b = pd.DataFrame(rows_of(HERE)); r5 = pd.DataFrame(rows_of(S5)); r6 = pd.DataFrame(rows_of(S6))
for x in (r6b, r5, r6): x["N"] = x["N"].astype(str)
r5 = r5[(r5.arm == "large") & (r5.label == "ins") & r5.N.isin(["2000", "8000", "16000"])]; r6 = r6[r6.arm == "rand_s6"]
allr = pd.concat([r6b, r5, r6])
done = len(set(zip(r6b.arm, r6b.encoder, r6b.q, r6b.N, r6b.draw)))


def cell_task(a):
    arm, N, enc, q = a
    rnd_arm = "rand_s6" if N == 2370 else "large"; rnd_dir = SC6 if N == 2370 else SC5
    def sc(dir_, arm_, d, m): return np.load(f"{dir_}/{arm_}_ins_{enc}_{q}_{N}_{d}.npz")[m]
    dr = [d for d in range(5) if all(os.path.exists(f"{dir_}/{arm_}_ins_{enc}_{q}_{N}_{d}.npz") for dir_, arm_ in ((SC6B, arm), (rnd_dir, rnd_arm)))]
    if not dr: return None
    _, y, _, te = L.load(enc, "ins"); y = y[te]
    S = {k: np.stack([sc(SC6B if k[0] == "c" else rnd_dir, arm if k[0] == "c" else rnd_arm, d, k[1:]) for d in dr]) for k in ("cquantum_tuned", "crbf_tuned", "rquantum_tuned", "rrbf_tuned", "clogreg_q_tuned", "rlogreg_q_tuned")}
    def gap(ix, a_, b_): return np.mean([L.auc_fast(y[ix], p[ix]) - L.auc_fast(y[ix], r[ix]) for p, r in zip(S[a_], S[b_])])
    full = np.arange(len(y)); gc, gr = gap(full, "cquantum_tuned", "crbf_tuned"), gap(full, "rquantum_tuned", "rrbf_tuned")
    rs = np.random.RandomState(7 * q + N % 97); reps = np.empty(B); n = len(y)                    # same resamples as S6
    for i in range(B):
        ix = rs.randint(0, n, n); reps[i] = (gap(ix, "cquantum_tuned", "crbf_tuned") - gap(ix, "rquantum_tuned", "rrbf_tuned")) if 0 < y[ix].sum() < n else np.nan
    lo, hi = np.nanpercentile(reps, 5), np.nanpercentile(reps, 95); diff = gc - gr
    g = allr[(allr.encoder == enc) & (allr.q == q) & (allr.N == str(N)) & allr.draw.isin(dr)]
    def lvl(arm_, m): return float(g[(g.arm == arm_) & (g.method == m)].auc.mean())
    pd_ = [L.auc_fast(y, p) - L.auc_fast(y, r) for p, r in zip(S["cquantum_tuned"], S["crbf_tuned"])]
    return dict(method=arm, N=N, encoder=enc, q=q, n_draws=len(dr), N_train_coreset=float(g[g.arm == arm].N_train.mean()), auc_quantum_coreset=lvl(arm, "quantum_tuned"), auc_rbf_coreset=lvl(arm, "rbf_tuned"),
                auc_quantum_random=lvl(rnd_arm, "quantum_tuned"), auc_rbf_random=lvl(rnd_arm, "rbf_tuned"), gap_coreset=gc, gap_random=gr, diff=diff, ci90_low=lo, ci90_high=hi,
                gap_coreset_min_draw=float(np.min(pd_)), gap_coreset_max_draw=float(np.max(pd_)),
                gap_q_minus_logreg_coreset=float(np.mean([L.auc_fast(y, p) - L.auc_fast(y, r) for p, r in zip(S["cquantum_tuned"], S["clogreg_q_tuned"])])),
                matters=bool(abs(diff) > MARGIN and (lo > 0 or hi < 0)), sign=int(np.sign(diff)))


if __name__ == "__main__":
    allr.to_csv(f"{HERE}/all_results.csv", index=False)
    cells = [(a, N, e, q) for a in METHODS for N in NS for e in ENCS for q in QS]
    with ProcessPoolExecutor(4) as ex: res = [r for r in ex.map(cell_task, cells) if r]
    G = pd.DataFrame(res)
    g6 = pd.read_csv(f"{S6}/gaps_s6.csv")[["method", "N", "encoder", "q", "diff", "ci90_low", "ci90_high"]].rename(columns={"diff": "diff_raddino_selection_S6", "ci90_low": "S6_ci90_low", "ci90_high": "S6_ci90_high"})
    g6["method"] = g6.method.map({v: k for k, v in S6NAME.items()})
    G = G.merge(g6, on=["method", "N", "encoder", "q"], how="left"); G.to_csv(f"{HERE}/gaps_s6b.csv", index=False)
    V = []
    for (m, N), g in G.groupby(["method", "N"]):
        pos, neg = int(((g.matters) & (g.sign > 0)).sum()), int(((g.matters) & (g.sign < 0)).sum()); comp = bool(len(g) == 6 and (g.n_draws == 5).all())
        V.append(dict(method=m, N=N, cells=len(g), complete=comp, cells_matter_higher=pos, cells_matter_lower=neg, rows_matter=bool(comp and max(pos, neg) >= NEED),
                      rows_matter_sign=(0 if not (comp and max(pos, neg) >= NEED) else (1 if pos >= NEED else -1)), mean_diff=g["diff"].mean(), min_diff=g["diff"].min(), max_diff=g["diff"].max(),
                      mean_diff_raddino_selection_S6=g["diff_raddino_selection_S6"].mean()))
    V = pd.DataFrame(V); V.to_csv(f"{HERE}/verdict_s6b.csv", index=False)
    st = [json.load(open(f)) for f in sorted(glob.glob(f"{HERE}/sel_stats/*.json"))]; ss = pd.DataFrame(st); nsel = len(ss)
    if nsel:
        ss["shortcut_all_classes"] = [bool(len(x) > 0 and all(x)) for x in ss.nnls_shortcut_used_per_class]
        agg = ss.groupby(["method", "N_planned"]).agg(draws=("draw", "count"), n_selected=("n_selected", "mean"), private=("private", "mean"), has_pathology=("has_pathology", "mean"), entropy_pctile=("entropy_pctile", "mean"),
                                                     pool_private=("pool_private", "mean"), overlap_share_with_raddino_selection=("overlap_share_with_raddino_selection", "mean"), chance_overlap=("chance_overlap", "mean"),
                                                     seconds_mean=("seconds", "mean"), seconds_max=("seconds", "max"), nnls_shortcut_draws=("shortcut_all_classes", "sum")).reset_index()
        agg.loc[agg.method != "GradMatch", "nnls_shortcut_draws"] = np.nan; agg.to_csv(f"{HERE}/sel_summary.csv", index=False)
    complete = done >= TOTAL and nsel >= 40 and len(G) == 48 and bool((G.n_draws == 5).all())
    status = f"complete: {done} of {TOTAL} downstream tasks" if done >= TOTAL else f"incomplete: {done} of {TOTAL} downstream tasks"
    Vc = V[V.complete]; nm = int(Vc.rows_matter.sum()); cm = G[G.matters]
    gm = ss[ss.method == "GradMatch"] if nsel else ss
    t = []
    t.append("# README_S6b: the original coreset selection code with selection on MedSigLIP v2 embeddings\n")
    t.append(f"Status: **{status}; {nsel} of 40 selections.** Design and fixed reading: `RUNBOOK_S6b.md` (committed and pushed before any job). Label: **original selection code (DeepCore, as the earlier study's repository calls it) with the fast solver for GradMatch, selection on MedSigLIP v2 embeddings**. S6 (`../S6/README_S6.md`) is the same experiment with selection on RAD-DINO embeddings; nothing of S6 or S5 was changed. These are not the earlier study's stored rows.\n")
    t.append("## Plain outcome against the fixed rule\n")
    if len(Vc) == 0:
        t.append("No (method, N) is complete yet, so no reading is given.\n")
    else:
        mx = float(G["diff"].abs().max()); gcmin, gcmax = float(G.gap_coreset.min()), float(G.gap_coreset.max())
        scope = "all 8 (method, N) combinations" if len(Vc) == 8 else f"the {len(Vc)} complete (method, N) combinations ({', '.join(f'{r.method} {r.N}' for r in Vc.itertuples())}); the others are incomplete and carry no reading"
        if nm == 0:
            t.append(f"**Tie unchanged (outcome 1 of the runbook), for {scope}.** With the rows selected on MedSigLIP v2 embeddings no gap shift above 0.005 was detected (max |difference| {mx:.4f} over {len(G)} cells) for these two methods and the fixed 6,000 test rows; this does not show that the choice of rows is irrelevant in general. The quantum kernel neither gains nor loses against the tuned RBF kernel from the choice of rows: the quantum minus tuned RBF gap on the selected rows lies between {gcmin:+.4f} and {gcmax:+.4f} AUC over the cells (5-draw means, descriptive, no interval).\n")
        else:
            for r in Vc[Vc.rows_matter].itertuples():
                t.append(f"**{'Gain' if r.rows_matter_sign > 0 else 'Loss'} for the quantum kernel on the selected rows: {r.method}, N = {r.N}** ({r.cells_matter_higher} cells higher, {r.cells_matter_lower} cells lower, mean difference {r.mean_diff:+.4f}). By the runbook the general sentence stays restricted to RAD-DINO selection and this exception is stated.\n")
            t.append(f"The other complete (method, N) combinations do not matter by the rule. Max |difference| {mx:.4f} over {len(G)} cells.\n")
        if len(cm): t.append(f"Single cells that matter by the cell rule (|difference| > 0.005 and interval excluding 0), {len(cm)} of {len(G)}: " + "; ".join(f"{r.method} N={r.N} {r.encoder} q={r.q} diff {r.diff:+.4f} [{r.ci90_low:+.4f}, {r.ci90_high:+.4f}]" for r in cm.itertuples()) + ".\n")
        else: t.append(f"No single cell matters by the cell rule (0 of {len(G)}).\n")
        t.append(f"Levels (secondary): mean quantum AUC, coreset minus random, {float((G.auc_quantum_coreset - G.auc_quantum_random).mean()):+.4f}; tuned RBF {float((G.auc_rbf_coreset - G.auc_rbf_random).mean()):+.4f} over all cells. The gap compares two models on the same rows, so it can stay unchanged while every model changes level. Quantum minus tuned logistic regression on the q features, coreset rows: {float(G.gap_q_minus_logreg_coreset.min()):+.4f} to {float(G.gap_q_minus_logreg_coreset.max()):+.4f} over the cells.\n")
        t.append(f"Next to S6: the same cells with RAD-DINO selection had max |difference| {float(G.diff_raddino_selection_S6.abs().max()):.4f}; the cell differences of the two selection encoders correlate at r = {float(G[['diff', 'diff_raddino_selection_S6']].corr().iloc[0, 1]):.2f} (descriptive).\n")
    t.append("## Bounds of the statement\n")
    t.append("Two selection methods (GradMatch, Uncertainty), four sizes, 5 draws, one fixed 6,000-row test set shared with S5 and S6, selection label has_pathology and downstream label insurance, one selection embedding (MedSigLIP v2) for both downstream encoders. The random arm was not rerun: stored S5 `large` scores at N = 2,000, 8,000, 16,000 and S6 `rand_s6` scores at N = 2,370. Cell tables are exploratory and unadjusted. No independent review of this folder has been made yet.\n")
    t.append("## Solver\n")
    if len(gm):
        nshort = int(gm.shortcut_all_classes.sum())
        t.append(f"Every GradMatch selection of S6b used the fast solver `omp_fast` of `../S6/s6_select.py` (incremental Cholesky of the same regularised normal equations, same atom rule; final NNLS skipped when the unconstrained solution is strictly positive, otherwise scipy NNLS as in DeepCore), at every N; S6 used it for N = 16,000 and the last two draws of N = 8,000. The NNLS shortcut was taken for every class in {nshort} of {len(gm)} GradMatch selections (flags per selection in `sel_stats/`); in the remaining {len(gm) - nshort} scipy NNLS ran as in DeepCore. The realised size equals the planned size in {int((ss.n_selected == ss.N_planned).sum())} of {nsel} selections. No comparison with the original solver was run on MedSigLIP embeddings. On RAD-DINO the fast solver reproduced the original solver's rows at N = 2,000 and 8,000, draw 0 (`../S6/omptest.json`, `../S6/nnls_shortcut_check.json`); the exact-solver check at N = 16,000 is in `../../2026-11_round8_followups/F3` and was not finished when this run was designed (read its README for the current state). The GradMatch arm is therefore the original selection code with a fast solver, not the exact original solver.\n")
    t.append("## Selections (aggregates over draws, from the 36,837-row training pool; overlap = share of rows in common with the S6 selection of the same method, N and draw)\n")
    if nsel: t.append(pd.read_csv(f"{HERE}/sel_summary.csv").round(4).to_markdown(index=False) + "\n")
    t.append("## Result: coreset minus random gap (primary reading)\n")
    t.append("Gap = AUC(quantum tuned) minus AUC(tuned RBF). Cell = (method, N, encoder, q); difference = coreset gap minus random gap at the same N (5 draws each, paired patient-clustered 90 percent bootstrap over the 6,000 test rows, 1,000 resamples, same resamples as S6). Rule: a cell matters if |difference| > 0.005 and the interval excludes 0; the choice of rows matters for (method, N) if at least 4 of 6 cells agree in sign. `gm_msel` = GradMatch, `un_msel` = Uncertainty, both selected on MedSigLIP v2.\n")
    if len(V): t.append(V.round(4).to_markdown(index=False) + "\n")
    t.append("Cell level (exploratory, unadjusted; last column = the same cell in S6, selection on RAD-DINO):\n")
    if len(G): t.append(G[["method", "N", "encoder", "q", "n_draws", "N_train_coreset", "auc_quantum_coreset", "auc_rbf_coreset", "auc_quantum_random", "auc_rbf_random", "gap_coreset", "gap_random", "diff", "ci90_low", "ci90_high", "matters", "diff_raddino_selection_S6"]].round(4).to_markdown(index=False) + "\n")
    t.append("Files: `all_results.csv` (one row per task and model, S6b arms plus the stored random arms), `gaps_s6b.csv` (cells), `verdict_s6b.csv` ((method, N) reading), `sel_summary.csv` and `sel_stats/` (selection aggregates), `parts/` (task aggregates), `logs/`. Row-level selections and test scores stay on the cluster outside git. Commands: `REPRODUCE.md`.\n")
    open(f"{HERE}/README_S6b.md", "w").write("\n".join(t))
    print(status, nsel, "complete" if complete else "INCOMPLETE"); print(V.round(4).to_string())
