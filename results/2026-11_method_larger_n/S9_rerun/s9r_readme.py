#!/usr/bin/env python
"""S9R: writes README_S9R.md from the comparison files (aggregates only) and checksums.md5 over the folder (logs excluded).  Run after s9r_aggregate.py and s9r_compare.py.  No git."""
import glob, hashlib, json, os, subprocess
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))


def tab(df, cols=None, nd=5):
    df = df if cols is None else df[cols]
    f = lambda v: ("" if pd.isna(v) else (f"{v:.{nd}f}" if isinstance(v, float) else str(v)))
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)] + ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])


def plain(HERE, S):
    """Plain statement, per pre-written S9 reading, of whether the quantum kernel gains, ties or loses in the RERUN tables (mechanical, from reading.csv, A_covertype.csv, C_fairness.csv, echo_cells.csv)."""
    out = []
    Rd = pd.read_csv(os.path.join(HERE, "reading.csv")); A = pd.read_csv(os.path.join(HERE, "A_covertype.csv")); C = pd.read_csv(os.path.join(HERE, "C_fairness.csv"))
    a = Rd[Rd.item == "a_covertype_advantage_at_cv_q"].iloc[0]; ar = A[A.q == int(a.q_cv)].iloc[0]
    va = "GAINS" if bool(a.supported) else ("LOSES" if ar.hi90_two_level < 0 else "TIES (no supported advantage, interval not wholly below zero)")
    out.append(f"* (a) Covertype, 36,837 rows, q = {int(a.q_cv)} chosen by inner CV, {int(a.n_draws)} draws: quantum minus tuned RBF = {a.gap:+.4f} AUC (test-row 90% interval {ar.lo90_testrows:+.4f} to {ar.hi90_testrows:+.4f}, two-level {ar.lo90_two_level:+.4f} to {ar.hi90_two_level:+.4f}; a gain needs both lower bounds above +0.005). The quantum kernel **{va}**.")
    for r in A.itertuples():
        out.append(f"    * q = {int(r.q)}: gap {r.gap:+.4f}, two-level 90% interval {r.lo90_two_level:+.4f} to {r.hi90_two_level:+.4f}, positive in {int(r.n_draws_positive)} of {int(r.n_draws)} draws.")
    for r in Rd[Rd.item == "b_echo_quantum_vs_rbf"].itertuples():
        v = "GAINS" if r.lo90 > 0.005 else ("TIES (equivalent within 0.005)" if (r.lo90 > -0.005 and r.hi90 < 0.005) else ("LOSES" if r.hi90 < -0.005 else "is INCONCLUSIVE"))
        out.append(f"* (b) echo cohort, {r.label}, {r.encoder}, full pool, d = {r.d_cv} chosen by inner CV: quantum minus tuned RBF = {r.gap:+.5f} AUC (patient-cluster 90% interval {r.lo90:+.5f} to {r.hi90:+.5f}). Against the tuned RBF the quantum kernel **{v}**; level with logistic regression on the same features: {bool(r.level_with_logreg)} (quantum minus logistic regression {r.diff_to_logreg:+.4f}). Original C grid, see the edge shares below; no interior-grid claim.")
    for r in C.itertuples():
        v = "GAINS (exceeds)" if bool(r.exceeds) else ("TIES (matches within 0.005, does not exceed)" if bool(r.matches) else "LOSES")
        out.append(f"* (c) insurance, full embedding, 36,837 rows, {r.encoder}: quantum {r.auc_quantum_fair:.4f}, RBF SVM {r.auc_rbf_svm:.4f}, logistic regression {r.auc_lr_balanced:.4f} (balanced) and {r.auc_lr_unweighted:.4f} (unweighted); quantum minus best classical ({r.best_classical}) = {r.diff:+.5f} (90% interval {r.lo90:+.5f} to {r.hi90:+.5f}). The quantum kernel **{v}**.")
    E = pd.read_csv(os.path.join(HERE, "echo_cells.csv"), dtype={"d": str, "N": str})
    if "verdict_vs_rbf" in E:
        for run, g in E.groupby("run"):
            out.append(f"* Echo arm, all {len(g)} cells (label, encoder, d, N), {run}: " + ", ".join(f"{k} {n}" for k, n in g.verdict_vs_rbf.value_counts().sort_index().items()) + " (quantum against tuned RBF, margin 0.005).")
    use = "the stored S9 numbers (the rerun values above are the reproduction, not the cited numbers)" if S["decision"].startswith("S9 STANDS") else ("the rerun numbers above" if S["decision"].startswith("PAPER") else "nothing yet (run incomplete)")
    out.append(f"* By the decision above the paper cites {use}.")
    return "\n".join(out)


def main():
    S = json.load(open(os.path.join(HERE, "compare_summary.json")))
    T = pd.read_csv(os.path.join(HERE, "compare_tasks.csv")); Cc = pd.read_csv(os.path.join(HERE, "compare_cache.csv")); Rc = pd.read_csv(os.path.join(HERE, "compare_reading.csv"))
    E = pd.read_csv(os.path.join(HERE, "echo_cells.csv"), dtype={"d": str, "N": str}); ES = pd.read_csv(os.path.join(HERE, "echo_edge_shares.csv"))
    T["abs_d_auc"] = T.d_auc.abs(); T["abs_d_cv"] = T.d_cv_auc.abs()
    arm = T.groupby("arm").agg(tasks=("task", "nunique"), method_rows=("task", "size"), max_abs_test_auc_diff=("abs_d_auc", "max"), max_abs_cv_auc_diff=("abs_d_cv", "max"), rows_same_hyper=("same_hyper", "sum"),
                               max_abs_row_score_diff=("max_abs_score_diff", "max")).reset_index()
    fail = T[T.abs_d_auc > S["tolerance_test_auc"]]
    V = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "versions", "*.json")))]
    keys = ["python", "numpy", "scipy", "sklearn", "libsvm", "joblib", "pandas", "torch", "triton", "torch_cuda", "cupy", "gpu"]
    vers = {k: sorted({str(v.get(k)) for v in V}) for k in keys}
    man = json.load(open(os.path.join(HERE, "run_manifest.json")))
    jobs = subprocess.run("sacct -n -X -S 2026-11-11 -u $USER --format=JobID,JobName%14,State%12,Elapsed,NodeList%10 -P 2>/dev/null | grep -E '\\|QS9R_'", shell=True, capture_output=True, text=True).stdout.strip()
    rd = Rc[["reading_row", "supported_S9", "supported_rerun", "q_cv_S9", "q_cv_rerun", "d_cv_S9", "d_cv_rerun", "echo_verdict_S9", "echo_verdict_rerun", "level_with_logreg_S9", "level_with_logreg_rerun", "matches_S9", "matches_rerun",
               "best_classical_S9", "best_classical_rerun", "same_verdict"]] if len(Rc) else Rc
    ef = E[(E.N == "full")][["run", "label", "encoder", "d", "n_test_patients", "auc_quantum", "auc_rbf", "auc_logreg_d", "gap_q_rbf", "gap_lo90", "gap_hi90", "verdict_vs_rbf", "C_edge_quantum", "C_top_quantum", "C_edge_rbf", "C_top_rbf"]] if len(E) else E
    txt = f"""# S9R: full rerun of S9 as a reproduction check

Design and the decision rule, fixed before the run: `RUNBOOK_S9R.md`. This file is written by `s9r_readme.py` from the comparison files.

## Result against the runbook

**Decision: {S['decision']}**

* Complete: {S['complete']} ({S['tasks_compared']} of 169 tasks compared; per arm {S['tasks_per_arm']}; failed claims: {S['failed_claims'] or 'none'}).
* Per-task rule (every method within {S['tolerance_test_auc']} test AUC of the stored S9): {S['tasks_test_auc_outside_tolerance']} task(s) outside; largest absolute test AUC difference {S['max_abs_test_auc_diff']}.
* Reading rows with the same verdict: {S['reading_rows_same_verdict']} of {S['reading_rows']} (7 expected).
* Inner CV: largest difference of the selected setting {S['max_abs_selected_cv_auc_diff']}; over {S['cv_cells_compared']} cache cells (task, kernel, bandwidth, C) the largest difference is {S['max_abs_cv_cell_diff']}.
* Selected hyperparameters identical in {S['method_rows_same_hyper']} method rows; split sizes identical in {S['method_rows_same_split_sizes']}; largest per-row decision-value difference {S['max_abs_per_row_score_diff']}.

## Does the quantum kernel gain, tie or lose (rerun tables, readings fixed in `../S9/RUNBOOK_S9.md`)
{plain(HERE, S) if S['complete'] else 'Run incomplete: no reading.'}

## Hardware (runbook Amendment 1)
The stored S9 ran on L40S cards. The L40S jobs of this rerun did not start in nine hours, so by Amendment 1 (committed before any GPU worker started) the GPU workers were moved to other card types; the lr arm ran on CPU. Cards seen by the workers: {', '.join(g for g in vers['gpu'] if g != 'None') or 'none logged'}. The rerun therefore differs from the stored S9 in GPU model as well as in time; the 2-task smoke test of 11 Nov was the only part computed on an L40S. The decision rule is unchanged.

## By arm (`compare_tasks.csv`)
{tab(arm, nd=6)}

Method rows outside the tolerance: {len(fail)}.
{tab(fail[['task', 'method', 'auc_S9', 'auc_rerun', 'd_auc', 'hyper_S9', 'hyper_rerun']]) if len(fail) else ''}

## Inner-CV cache, cell by cell (`compare_cache.csv`)
{tab(Cc, nd=6) if len(Cc) else 'no cells'}

## Reading rows (`compare_reading.csv`)
{tab(rd) if len(rd) else 'none'}

## Echo arm on the original S9 grid (descriptive, the F4 fallback)
Full-pool cells, rerun and stored S9 side by side (`echo_cells.csv` has all 32 cells per run; C edge = share of tasks whose selected C is 0.1 or 1000, top = 1000 only):

{tab(ef, nd=4) if len(ef) else 'none'}

C edge-hit shares (`echo_edge_shares.csv`):

{tab(ES, nd=3) if len(ES) else 'none'}

No interior-grid claim follows from these cells: the selected C is on the edge of the grid (0.1 to 1000) in a large share of the echo tasks, as in S9.

## Step 0 (before the run)
The S9 code has a single commit and no later change; the environment is unchanged since 31 Oct 2026; the stored S9 pilot and production caches agree exactly on their 5,184 shared echo cells, including the cell quoted in F4 Amendment 2. Details in `RUNBOOK_S9R.md`.

## Versions logged by the workers (`versions/`, {len(V)} files)
{json.dumps(vers)}
Initialised {man['init_time_text']} from empty folders at git head {man['git_head'][:8]}; input and code md5 in `run_manifest.json`.

## Jobs
```
{jobs or 'see logs/ and submitted_jobs.txt'}
```
Reading the list: the `a` links ended at their 2 h limit and the `b` links resumed from the saved cells; all 169 parts were written by `QS9R_w0b`, `QS9R_w1b` (GPU, node3800) and `QS9R_lr` (CPU). `QS9R_w0c` and `QS9R_w0d` found no task left. `QS9R_w1c` wrote no log line and computed nothing, and was cancelled by job id after all 169 parts existed, together with the still pending `QS9R_w1d`. `QS9R_dry` (reporting scripts exercised on the stored S9, outside git) and `QS9R_check` (a read-only end check, cancelled while pending because the same checks were run directly) are not part of the run. This file was regenerated on the login node after the end of the run; see the notes at the end of `RUNBOOK_S9R.md`.

Smoke test (job QS9R_smoke, two tasks in a separate folder outside git) passed before production. Per-row scores, claims and caches stay on the cluster in `/orcd/pool/005/sebasmos/s9r_scale`; only aggregates are committed. The stored S9 folder was not modified.
"""
    assert chr(8212) not in txt
    open(os.path.join(HERE, "README_S9R.md"), "w").write(txt)
    files = sorted(f for f in glob.glob(os.path.join(HERE, "**", "*"), recursive=True) if os.path.isfile(f) and "__pycache__" not in f and os.sep + "logs" + os.sep not in f and os.path.basename(f) != "checksums.md5")
    with open(os.path.join(HERE, "checksums.md5"), "w") as o:
        for f in files:
            o.write(f"{hashlib.md5(open(f, 'rb').read()).hexdigest()}  {os.path.relpath(f, HERE)}\n")
    print(txt[:2500]); print("checksums over", len(files), "files")


if __name__ == "__main__":
    main()
