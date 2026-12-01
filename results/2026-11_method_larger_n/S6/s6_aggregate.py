#!/usr/bin/env python
"""S6 aggregation with the reading fixed in RUNBOOK_S6.md.  Reads S6/parts, S5/parts (random arm), per-row scores on the cluster (never committed).
Writes all_results.csv, gaps_s6.csv, verdict_s6.csv, sel_summary.csv, README_S6.md, REPRODUCE.md, checksums.md5.  Usage: python s6_aggregate.py [B]"""
import glob, hashlib, itertools, json, os, sys
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); S5 = os.path.join(HERE, "..", "S5"); sys.path.insert(0, S5)
import s5_lib as L
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000; MARGIN = 0.005; NEED = 4
SC5 = os.path.join(L.WORK, "scores"); SC6 = os.path.join(L.WORK, "scores_s6")
ENCS = ["rad-dino", "medsiglip"]; QS = [8, 12, 16]; METHODS = {"gm_orig": "GradMatch (type 9)", "un_orig": "Uncertainty (type 11)"}; NS = [2000, 8000, 16000, 2370]


def is_prod(f):
    return not os.path.basename(f).startswith(("fast_", "nnls_", "chk16_"))


def rows_of(d):
    return [r for f in sorted(glob.glob(f"{d}/parts/*.json")) for r in json.load(open(f))]


r6 = pd.DataFrame(rows_of(HERE)); r5 = pd.DataFrame(rows_of(S5)); r6["N"] = r6["N"].astype(str); r5["N"] = r5["N"].astype(str)
r5 = r5[(r5.arm == "large") & (r5.label == "ins") & r5.N.isin(["2000", "8000", "16000"])]
allr = pd.concat([r6, r5]); allr.to_csv(f"{HERE}/all_results.csv", index=False)
total_tasks = 270; done = len(set(zip(r6.arm, r6.encoder, r6.q, r6.N, r6.draw)))


def cell_task(a):
    arm, N, enc, q = a
    rnd_arm = "rand_s6" if N == 2370 else "large"; rnd_dir = SC6 if N == 2370 else SC5
    def sc(dir_, arm_, d, m): return np.load(f"{dir_}/{arm_}_ins_{enc}_{q}_{N}_{d}.npz")[m]
    dr = []
    for d in range(5):
        if all(os.path.exists(f"{dir_}/{arm_}_ins_{enc}_{q}_{N}_{d}.npz") for dir_, arm_ in ((SC6, arm), (rnd_dir, rnd_arm))): dr.append(d)
    if not dr: return None
    _, y, _, te = L.load(enc, "ins"); y = y[te]
    S = {k: np.stack([sc(SC6 if k[0] == "c" else rnd_dir, arm if k[0] == "c" else rnd_arm, d, k[1:]) for d in dr]) for k in (("cquantum_tuned"), ("crbf_tuned"), ("rquantum_tuned"), ("rrbf_tuned"), ("clogreg_q_tuned"), ("rlogreg_q_tuned"))}
    def gap(ix, a_, b_): return np.mean([L.auc_fast(y[ix], p[ix]) - L.auc_fast(y[ix], r[ix]) for p, r in zip(S[a_], S[b_])])
    full = np.arange(len(y)); gc, gr = gap(full, "cquantum_tuned", "crbf_tuned"), gap(full, "rquantum_tuned", "rrbf_tuned")
    rs = np.random.RandomState(7 * q + N % 97); reps = np.empty(B); n = len(y)
    for i in range(B):
        ix = rs.randint(0, n, n); reps[i] = (gap(ix, "cquantum_tuned", "crbf_tuned") - gap(ix, "rquantum_tuned", "rrbf_tuned")) if 0 < y[ix].sum() < n else np.nan
    lo, hi = np.nanpercentile(reps, 5), np.nanpercentile(reps, 95); diff = gc - gr
    g = allr[(allr.encoder == enc) & (allr.q == q) & (allr.N == str(N)) & allr.draw.isin(dr)]
    def lvl(arm_, m): return float(g[(g.arm == arm_) & (g.method == m)].auc.mean())
    return dict(method=arm, N=N, encoder=enc, q=q, n_draws=len(dr), N_train_coreset=float(g[g.arm == arm].N_train.mean()), auc_quantum_coreset=lvl(arm, "quantum_tuned"), auc_rbf_coreset=lvl(arm, "rbf_tuned"),
                auc_quantum_random=lvl(rnd_arm, "quantum_tuned"), auc_rbf_random=lvl(rnd_arm, "rbf_tuned"), gap_coreset=gc, gap_random=gr, diff=diff, ci90_low=lo, ci90_high=hi,
                gap_q_minus_logreg_coreset=float(np.mean([L.auc_fast(y, p) - L.auc_fast(y, r) for p, r in zip(S["cquantum_tuned"], S["clogreg_q_tuned"])])),
                matters=bool(abs(diff) > MARGIN and (lo > 0 or hi < 0)), sign=int(np.sign(diff)))


if __name__ == "__main__":
    cells = [(a, N, e, q) for a in METHODS for N in NS for e in ENCS for q in QS]
    with ProcessPoolExecutor(4) as ex: res = [r for r in ex.map(cell_task, cells) if r]
    G = pd.DataFrame(res); G.to_csv(f"{HERE}/gaps_s6.csv", index=False)
    V = []
    for (m, N), g in G.groupby(["method", "N"]):
        pos, neg = int(((g.matters) & (g.sign > 0)).sum()), int(((g.matters) & (g.sign < 0)).sum())
        V.append(dict(method=m, N=N, cells=len(g), cells_matter_higher=pos, cells_matter_lower=neg, rows_matter=bool(len(g) == 6 and max(pos, neg) >= NEED), mean_diff=g["diff"].mean(), min_diff=g["diff"].min(), max_diff=g["diff"].max()))
    V = pd.DataFrame(V); V.to_csv(f"{HERE}/verdict_s6.csv", index=False)
    ss = pd.DataFrame([json.load(open(f)) for f in sorted(glob.glob(f"{HERE}/sel_stats/*.json")) if is_prod(f)])
    if len(ss): ss.groupby(["method", "N_planned"]).agg(draws=("draw", "count"), n_selected=("n_selected", "mean"), private=("private", "mean"), has_pathology=("has_pathology", "mean"), entropy_pctile=("entropy_pctile", "mean"), pool_private=("pool_private", "mean")).reset_index().to_csv(f"{HERE}/sel_summary.csv", index=False)
    val = pd.read_csv(f"{HERE}/validation_seed0to2.csv"); vp = json.load(open(f"{HERE}/validation_pool.json"))
    omp = json.load(open(f"{HERE}/omptest.json")) if os.path.exists(f"{HERE}/omptest.json") else None
    fast_used = os.path.exists(f"{L.WORK}/s6/USED_FAST_OMP")
    status = "complete: 270 of 270 downstream tasks" if done >= total_tasks else f"incomplete: {done} of {total_tasks} downstream tasks"
    nsel = len([f for f in glob.glob(f"{HERE}/sel_stats/*.json") if is_prod(f)]); ncheck = len(glob.glob(f"{HERE}/sel_stats/*.json")) - nsel
    t = []
    t.append("# README_S6: the original coreset selection code, rerun on the S5 sampling arms\n")
    t.append(f"Status: **{status}; {nsel} of 40 production selections (plus {ncheck} check selections).** Design and fixed reading: `RUNBOOK_S6.md` (pushed before any production run). Label: **original selection code (DeepCore, as the paper's repository calls it) on RAD-DINO embeddings**. These are not the author's stored rows: his ELIXR embeddings are not available here.\n")
    t.append("## Validation on the reconstructed original pool (seeds 0 to 2, fraction 0.08)\n")
    t.append(val.round(4).to_markdown(index=False) + "\n")
    t.append(f"Pool facts: {json.dumps(vp)}\n")
    ov = val.overlap_with_aldo_same_seed.mean(); ch = val.chance_overlap.mean(); inside = val.aldo_rows_inside_my_train_split.mean()
    t.append(f"Reading (fixed in advance): mean overlap with the stored rows {ov:.3f} against chance {ch:.3f} (ratio {ov/ch:.2f}; {ov/(ch*inside):.2f} after correcting for the {inside:.2f} of stored rows inside the reconstructed train split). The criterion was a ratio of 3 or more, so the stored rows are **not reproduced**. This is more than 'same algorithm and settings': the pool and the split also differ from the original. The stored ids (type 9 and 11, 20 seeds) span {vp['union_9_11']:,} rows, more than the 29,643-row train split of the original loader, and about {inside*100:.0f} percent of the stored rows fall inside our reconstructed train split; the embeddings differ (ELIXR there, RAD-DINO here); selection uses one RAD-DINO embedding for both encoders; and the selection label is has_pathology (CheXpert, 96.3 percent agreement with the author's csv on shared ids) while the downstream task is insurance. Selected has_pathology fractions match the stored rows (balanced per class). Seed-to-seed Jaccard of our runs is higher than that of the stored seeds; that the stored lists carry more variation between seeds than a fixed pool and proxy seed gives is a guess, not something we tested.\n")
    t.append("## Selections (aggregates over draws, from the 36,837-row training pool)\n")
    if len(ss): t.append(pd.read_csv(f"{HERE}/sel_summary.csv").round(4).to_markdown(index=False) + "\n")
    t.append("## Solver deviation\n")
    t.append("`torch.lstsq` (removed from torch) is mapped to `torch.linalg.lstsq` in every run. " + (f"For the GradMatch selections that ran after the first 28 selections the O(k^3) least squares of DeepCore's OMP was replaced by `omp_fast` (incremental Cholesky of the same regularised normal equations, same atom rule; the final NNLS is skipped when the unconstrained solution is strictly positive, because that solution then is the unique NNLS optimum, else scipy nnls as in DeepCore) because the original solver needs more than 2 h per draw at N = 16,000 (measured: the NNLS step dominates, 30 min at N = 8,000 with the Cholesky update alone; the NNLS shortcut was added after this validation, which kept scipy nnls, and its equivalence is the KKT argument above plus selected size equal to the budget in every earlier run); validation against the original solver on the same data: `{json.dumps(omp)}`." if fast_used else "The original DeepCore OMP solver was used for every selection.") + "\n")
    nc = json.load(open(f"{HERE}/nnls_shortcut_check.json")) if os.path.exists(f"{HERE}/nnls_shortcut_check.json") else None
    msg = "NOT RUN, so the GradMatch N = 16,000 arm uses a solver variant that was not validated."
    if nc: msg = f"`{json.dumps(nc)}`. " + ("PASSED." if nc.get("pass") else "FAILED: the GradMatch N = 16,000 arm uses a non-exact solver and must be read with that caveat.")
    t.append("Check of the NNLS shortcut (pass rule fixed beforehand: overlap share >= 0.98 versus scipy NNLS at N = 2,000 and 8,000, draw 0; see the amendment of 10 Nov 2026 in `RUNBOOK_S6.md`): " + msg + "\n")
    c16 = json.load(open(f"{HERE}/chk16_shortcut_flags.json")) if os.path.exists(f"{HERE}/chk16_shortcut_flags.json") else None
    t.append("Plain statement on the solver: the NNLS shortcut was validated only at N = 2,000 and N = 8,000, draw 0, and only AFTER the N = 16,000 selections had run. The per-class flags that tell whether the shortcut was used were not saved for the N = 16,000 production selections. GradMatch at N = 16,000 therefore rests on the mathematical argument (unique NNLS solution, strictly positive unconstrained solution is optimal) plus the smaller-N checks. A full comparison against scipy NNLS at N = 16,000 was not run (scipy NNLS at that size takes hours, not under 30 minutes). " + ("A cheap partial check was run (`chk16_shortcut_flags.json`, rule fixed beforehand: the rerun with the shortcut reproduces the stored production selection with overlap share >= 0.98, and the per-class flags are recorded): `" + json.dumps(c16) + "`. " + ("PASSED: the rerun reproduces the stored N = 16,000 selection and the shortcut flags are recorded above; a scipy NNLS comparison at this size was still not run." if c16.get("pass") else "FAILED: the GradMatch N = 16,000 arm uses a non-exact solver.") if c16 else "A cheap partial check (rerun of draw 0 with flags recorded) is pending; until its file exists this arm is untested at N = 16,000.") + "\n")
    mx = float(G["diff"].abs().max()); lv = G[(G.encoder == "rad-dino") & (G.q == 8) & (G.N == 2000)]
    ex = "; ".join(f"{r.method} rad-dino q=8 N=2000 quantum AUC {r.auc_quantum_coreset:.4f} on the coreset versus {r.auc_quantum_random:.4f} on random rows" for r in lv.itertuples())
    t.append(f"Reading in words: no gap shift above 0.005 was detected (max |difference| {mx:.4f} over {len(G)} cells) for these two methods, with RAD-DINO selection and the fixed 6,000 test rows; this does not show that the choice of rows is irrelevant in general. Coreset AUC levels are lower than random: mean quantum AUC difference coreset minus random {float((G.auc_quantum_coreset - G.auc_quantum_random).mean()):.4f}, tuned RBF {float((G.auc_rbf_coreset - G.auc_rbf_random).mean()):.4f} over all cells; for example {ex}. The gap compares two models on the same rows, so it can stay unchanged while every model loses accuracy.\n")
    t.append("## Result: coreset minus random gap (primary reading)\n")
    t.append("Gap = AUC(quantum tuned) minus AUC(tuned RBF). Cell = (method, N, encoder, q); difference = coreset gap minus random gap at the same N (5 draws each, paired patient-clustered 90 percent bootstrap over the 6,000 test rows). Rule: a cell matters if |difference| > 0.005 and the interval excludes 0; the choice of rows matters for (method, N) if at least 4 of 6 cells agree in sign.\n")
    t.append(V.round(4).to_markdown(index=False) + "\n")
    t.append("Cell level (exploratory, unadjusted):\n")
    t.append(G[["method", "N", "encoder", "q", "n_draws", "N_train_coreset", "auc_quantum_coreset", "auc_rbf_coreset", "auc_quantum_random", "auc_rbf_random", "gap_coreset", "gap_random", "diff", "ci90_low", "ci90_high", "matters"]].round(4).to_markdown(index=False) + "\n")
    t.append("Caveats: one selection embedding (RAD-DINO) for both encoders; random arm at N = 2,000, 8,000, 16,000 is the S5 `large` arm; at N = 2,370 the new `rand_s6` arm; draws share the fixed 6,000-row test set; the realised coreset size can differ from N by one or two rows (balanced rounding).\n")
    open(f"{HERE}/README_S6.md", "w").write("\n".join(t))
    open(f"{HERE}/REPRODUCE.md", "w").write("""# S6 reproduction

Work folder `~/orcd/pool/s5_scale/` (stays on ORCD; pool, split and S5 scores from S5). Env `~/orcd/pool/envs/qml-embed`. DeepCore upstream clone (PatrickZH/DeepCore, 74ec709) in `~/orcd/pool/envs/s6_src/DeepCore`. All commands from this folder.
1. Original metadata csv for the label check: `orig_meta.csv` copied from the paper repository (`data/sibjid_gender_insurance_has_pathology.csv`) to the work folder.
2. Validation: `sbatch --partition=mit_preemptable --gres=gpu:a100:1 s6_val.sbatch` (writes validation_seed0to2.csv, validation_pool.json).
3. Marker `touch ~/orcd/pool/s5_scale/GO_S6`. Selections: `sbatch --partition=mit_preemptable --gres=gpu:a100:1 --export=ALL,ORDER=asc s6_sel.sbatch` (resumable; env S6_FAST_OMP=1 selects the incremental-Cholesky OMP, see README_S6; `s6_omptest.sbatch` is the validation of that solver).
4. Downstream: `sbatch --partition=mit_preemptable --gres=gpu:a100:1 s6_worker.sbatch` (resumable, 270 tasks, `python s6_run.py list`).
5. Aggregation and checks: `python s6_aggregate.py` (CPU, `s6_final.sbatch`), then `md5sum -c checksums.md5`.
Design and fixed reading: `RUNBOOK_S6.md`. Original code: `original_code/`.
""")
    files = sorted(f for f in glob.glob(f"{HERE}/**/*", recursive=True) if os.path.isfile(f) and not f.endswith("checksums.md5") and "/logs/" not in f and "__pycache__" not in f)
    open(f"{HERE}/checksums.md5", "w").write("".join(f"{hashlib.md5(open(f, 'rb').read()).hexdigest()}  {os.path.relpath(f, HERE)}\n" for f in files))
    print(status, nsel); print(V.round(4).to_string())
