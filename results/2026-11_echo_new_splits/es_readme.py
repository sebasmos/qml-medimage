#!/usr/bin/env python
"""es_readme.py -- results/2026-11_echo_new_splits: README.md and paper_sentence.md from the aggregate tables written
by es_aggregate.py.  Every reading sentence is the sentence of RUNBOOK.md for the outcome observed.  Standard library
and pandas only; reads the tracked tables of this folder and of the stored F4 folder.

  python es_readme.py ["run notes for the README"]
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
F4 = os.path.abspath(os.path.join(HERE, "..", "2026-11_round8_followups", "F4"))


def fmt(x):
    return f"{x:+.4f}"


def table(cols, rows):
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(str(v) for v in r) + " |" for r in rows])


CORRECTION_README = ("Correction, 21 Nov 2026: until that date this file said \"The interval excludes zero in 5 of 40 comparisons (3 with the quantum kernel higher, 2 lower); about 4 are expected "
                     "at the 90 percent level when there is no difference\", and `paper_sentence.md` said \"90 percent interval excludes zero: quantum higher 3, quantum lower 2 of 40\". Five (3 and 2) "
                     "is the number of comparisons whose state is higher or lower. The interval excludes zero in 7 of 40 comparisons (4 higher, 3 lower), and 2 of the 7 lie inside the equivalence band "
                     "and are classed equivalent. The sentence of E2 above is corrected and now states both counts and the expected number next to the observed one. No table changed: "
                     "`reading_by_split.csv`, `reading_splits.csv` and `reading_cells.csv` already counted all seven, the per-split and per-cell tables below were right, and reading E2 "
                     "(no cell with 3 or more of 10 intervals on one side) is unchanged.")
CORRECTION_PAPER = ("Correction, 21 Nov 2026: until that date this file said \"90 percent interval excludes zero: quantum higher 3, quantum lower 2 of 40\". Those are the comparisons that read "
                    "higher or lower; the interval excludes zero in 7 of 40 comparisons (4 higher, 3 lower), 2 of them inside the equivalence band and classed equivalent. The line above is corrected; "
                    "no table and no reading changed.")


def interval_facts(rows):
    """Counts read from reading_by_split.csv (rows as dicts; values may be strings).  The 90 percent interval of a comparison can exclude zero while the comparison is classed equivalent
    (gap and interval inside the band), so "the interval excludes zero" and "the state is higher or lower" are two counts and both are stated."""
    yes = lambda v: str(v) == "True"
    ex = [r for r in rows if float(r["lo90"]) > 0 or float(r["hi90"]) < 0]
    inband = [r for r in ex if yes(r["equivalent"])]
    side = {}
    for r in ex:
        k = (r["label"], r["encoder"], "higher" if float(r["lo90"]) > 0 else "lower"); side[k] = side.get(k, 0) + 1
    return dict(n=len(rows), n_excl=len(ex), n_excl_higher=sum(float(r["lo90"]) > 0 for r in ex), n_excl_lower=sum(float(r["hi90"]) < 0 for r in ex), n_excl_equivalent=len(inband),
                inband="; ".join(f"{r['label']}, {r['encoder']}, split {int(float(r['split_seed']))}: {float(r['gap']):+.4f}" for r in inband),
                inband_sizes=" and ".join(sorted({f"{abs(float(r['gap'])):.4f}" for r in inband})),
                n_state_higher=sum(r["state"] == "quantum higher" for r in rows), n_state_lower=sum(r["state"] == "quantum lower" for r in rows),
                n_equivalent=sum(yes(r["equivalent"]) for r in rows), n_tie_not_shown=sum(r["state"] == "tie, equivalence not shown" for r in rows),
                max_same_side=max(side.values(), default=0))


def interval_sentence(F):
    """What the intervals show, with the number expected under no difference beside the number observed."""
    exp = 0.1 * F["n"]; k = F["n_state_higher"] + F["n_state_lower"]
    s = f"The 90 percent interval excludes zero in {F['n_excl']} of {F['n']} comparisons ({F['n_excl_higher']} with the quantum kernel higher, {F['n_excl_lower']} lower). "
    if F["n_excl_equivalent"]:
        s += f"{F['n_excl_equivalent']} of these lie inside the equivalence band and are classed equivalent ({F['inband']}), so "
    s += f"{k} comparisons read higher or lower ({F['n_state_higher']} higher, {F['n_state_lower']} lower); {F['n_equivalent']} are equivalent and {F['n_tie_not_shown']} are ties where equivalence is not shown. "
    s += f"With no difference about {exp:.0f} of {F['n']} intervals would exclude zero at the 90 percent level; {F['n_excl']} were observed, "
    s += "more than that number" if F["n_excl"] > exp + 0.5 else ("fewer than that number" if F["n_excl"] < exp - 0.5 else "the same number")
    if F["n_excl_equivalent"]:
        s += f" (the {F['n_excl_equivalent']} inside the band are differences of {F['inband_sizes']} AUC in size)"
    return s + ". The comparisons share patients and are not independent."


def tie_sentence(S, F, n):
    return (f"**E2: a tie in every cell.** In no cell does the 90 percent interval exclude zero on the same side in 3 or more of the 10 splits (at most {F['max_same_side']} of 10 in a cell, "
            f"every interval that excludes zero counted). Quantum minus tuned RBF lies between {fmt(S['gap_min'])} and {fmt(S['gap_max'])} AUC over the {n} comparisons "
            f"(largest absolute gap {S['largest_abs_gap']:.4f}). " + interval_sentence(F) + " No gain and no loss.")


def paper_interval_line(S, F, n):
    return (f"- 90 percent interval excludes zero in {F['n_excl']} of {n} comparisons: quantum higher {F['n_excl_higher']}, quantum lower {F['n_excl_lower']}; {F['n_excl_equivalent']} of them lie inside the "
            f"equivalence band and are classed equivalent (differences of {F['inband_sizes']} AUC in size). Comparisons that read higher or lower: {F['n_state_higher']} and {F['n_state_lower']}; "
            f"equivalent: {F['n_equivalent']}; ties where equivalence is not shown: {F['n_tie_not_shown']}. With no difference about {0.1 * n:.0f} of {n} intervals would exclude zero at the 90 percent level; {F['n_excl']} were observed. "
            f"Cells with 3 or more of 10 on one side: {S['n_cells_consistent_difference']} of 4 (at most {F['max_same_side']}).")


def main(notes):
    import pandas as pd
    S = json.load(open(os.path.join(HERE, "summary.json")))
    Cc = pd.read_csv(os.path.join(HERE, "reading_by_split.csv")); Rc = pd.read_csv(os.path.join(HERE, "reading_cells.csv"))
    Ps = pd.read_csv(os.path.join(HERE, "reading_splits.csv")); Er = pd.read_csv(os.path.join(HERE, "edge_rates.csv"))
    Sp = pd.read_csv(os.path.join(HERE, "split_summary.csv")); Sp = Sp[Sp.split_seed != 2026]
    F = pd.read_csv(os.path.join(F4, "reading_F4.csv"))
    n, E, k4 = S["n_split_cell_pairs"], S["n_equivalent_pairs"], S["n_splits_all_four_equivalent"]
    IV = interval_facts(Cc.to_dict("records"))
    lo, hi = S["equivalent_per_split_min"], S["equivalent_per_split_max"]
    if not S["complete"]:
        e1 = f"**INCOMPLETE: {S['n_tasks']} of {S['n_tasks_expected']} tasks present. No outcome sentence is written.**"; e2 = ""; outcome = "incomplete"
    else:
        if E == n:
            e1 = (f"**E1: equivalent within 0.005 AUC in all four cells on each of the ten new patient-level splits ({E} of {n} split-by-cell comparisons).** "
                  f"The stored run showed it in {S['stored_F4_equivalent_cells']} of 4 cells on its one split.")
            outcome = "all_equivalent"
        else:
            e1 = (f"**E1: equivalence within 0.005 AUC is shown in {E} of {n} split-by-cell comparisons ({lo} to {hi} of 4 cells per split; stored split: {S['stored_F4_equivalent_cells']} of 4). "
                  f"\"Equivalent in all four cells\" is met in {k4} of 10 splits.** The equivalence claim is not extended beyond what the stored run showed.")
            outcome = "partly_equivalent"
        if S["n_cells_consistent_difference"] == 0:
            e2 = tie_sentence(S, IV, n)
        else:
            parts = []
            if S["cells_quantum_lower"]:
                parts.append(f"the quantum kernel is lower than the tuned RBF in {S['cells_quantum_lower']} (interval below zero in 3 or more of 10 splits): a loss in that cell")
            if S["cells_quantum_higher"]:
                parts.append(f"the quantum kernel is higher than the tuned RBF in {S['cells_quantum_higher']} (interval above zero in 3 or more of 10 splits): an observed difference on this cohort, not called an advantage")
            e2 = (f"**E2: a consistent difference in {S['n_cells_consistent_difference']} of 4 cells:** " + "; ".join(parts) + f". Quantum minus tuned RBF lies between {fmt(S['gap_min'])} and "
                  f"{fmt(S['gap_max'])} AUC over the {n} comparisons.")
            outcome += "_with_difference"
    flags = []
    for _, r in Er.iterrows():
        nm = "quantum" if r.kernel == "quantum_tuned" else "RBF"
        if r.C_edge_either_end > 0.10:
            flags.append(f"C of the {nm} kernel ({r.C_edge_either_end:.3f})")
        if r.bandwidth_edge > 0.10:
            flags.append(f"bandwidth of the {nm} kernel ({r.bandwidth_edge:.3f})")
    q, r_ = Er.iloc[0], Er.iloc[1]
    e3 = (f"E3 (frozen grid): over the {int(q.n_tasks)} tasks the selected C is at an end of the grid in {q.C_edge_either_end:.3f} (quantum) and {r_.C_edge_either_end:.3f} (RBF) of the tasks "
          f"({int(q.n_C_top)} and {int(r_.n_C_top)} at the largest C), the bandwidth in {q.bandwidth_edge:.3f} and {r_.bandwidth_edge:.3f} ({int(q.n_bandwidth_edge)} and {int(r_.n_bandwidth_edge)} tasks). "
          + ("Both stay at or below 0.10 for both kernels." if not flags else "Above 0.10, so the frozen grid is not interior on the new splits for: " + ", ".join(flags) + ". The grid was frozen by design and is not changed; the sentences above carry this caveat."))
    L = ["# Echocardiography cells of F4 on ten new patient-level splits (grid frozen), results", "",
         "Post hoc extension of `results/2026-11_round8_followups/F4` (specified on 20 Nov 2026, after the F4 and F4b results were known; not a confirmation on a new cohort). "
         "Design, split seeds, the equivalence rule and the readings E1 to E3: `RUNBOOK.md`, committed and pushed before the first production job. This file is written by `es_readme.py` "
         "from the aggregate tables; every reading sentence is the runbook sentence for the outcome observed.", "",
         "## Outcome against the fixed rule", "", f"- {e1}"]
    if e2:
        L += [f"- {e2}", f"- {e3}"]
    L += ["- What this does not say: the ten splits are new draws of the held-out patients from the same cohort (4,212 patients), not new patients; about one in five held-out patients "
          "of a new split was also held out in the stored split. Exact (noise-free) kernels. One cohort.", f"- {CORRECTION_README}", "",
          "## What ran", "",
          f"- {S['n_tasks']} of {S['n_tasks_expected']} tasks: 10 split seeds (2027 to 2036) x 2 labels (`ins`, `gender`) x 2 encoders (`vjepa2-vitl`, `vjepa2.1-vitl-mimic-pt-100`) x 2 feature sizes (128, full), "
          "full training pool of each split. " + ("Complete." if S["complete"] else "INCOMPLETE."),
          "- Same code as F4: `es_run.py` imports `f4_run_v3c.py` (and through it the S9 code) unchanged; only the seed of the held-out patient draw is a parameter and every output goes to a store outside git.",
          "- Grid frozen as F4 stored it (`grids_frozen_F4.json`, byte-identical to `F4/grids_v3.json`): bandwidth factor 2.44e-5 to 10 (11 points) and C 0.1 to 1e6 (15 points) for both kernels; "
          "no pilot, no extension, no retuning of the ranges. Tuning by patient-grouped 3-fold inner-CV AUC on the training patients of the split; ties to the smaller C.",
          f"- Each split holds out 20 percent of the patients of each class with all their rows ({S['n_test_patients_min']} to {S['n_test_patients_max']} test patients; "
          f"{int(Sp.rows_test.min()):,} to {int(Sp.rows_test.max()):,} test rows, {int(Sp.rows_train.min()):,} to {int(Sp.rows_train.max()):,} training rows). Patients on both sides of a split: "
          f"{int(Sp.patients_on_both_sides.sum())} in every split (`split_summary.csv`). Share of the held-out patients of a new split that were also held out in the stored split: "
          f"{Sp.share_of_test_patients_also_held_out_in_stored_split.min():.3f} to {Sp.share_of_test_patients_also_held_out_in_stored_split.max():.3f}.",
          "- Equivalence rule of F4, per split and cell: feature size chosen by the quantum inner-CV AUC; equivalent = quantum minus tuned RBF test AUC and its 90 percent patient-clustered bootstrap "
          "interval (1,000 resamples of test patients, the S9 function) inside 0.005."]
    if notes:
        L += [f"- Run notes: {notes}"]
    L += ["", "## E1, equivalent cells per split (stored split beside)", ""]
    rows = [["2026 (stored F4)", f"{int(F.equivalent.sum())} of {len(F)}", "", ""]]
    rows += [[int(r.split_seed), f"{int(r.n_equivalent)} of {int(r.n_cells)}", int(r.n_interval_excludes_zero), f"{r.largest_abs_gap:.4f}"] for _, r in Ps.iterrows()]
    L += [table(["split seed", "equivalent cells", "cells whose interval excludes zero", "largest absolute gap"], rows), "",
          "## E2, per cell over the ten splits (quantum minus tuned RBF, test AUC)", ""]
    rows = []
    for _, r in Rc.iterrows():
        rows.append([r.label, r.encoder, f"{int(r.n_equivalent)} of {int(r.n_splits)}", f"{fmt(r.gap_mean)} ({fmt(r.gap_min)} to {fmt(r.gap_max)})", f"{int(r.n_gap_positive)} of {int(r.n_splits)}",
                     int(r.n_quantum_higher), int(r.n_quantum_lower), r.verdict_E2, f"{r.auc_quantum_mean:.4f} / {r.auc_rbf_mean:.4f} / {r.auc_logreg_mean:.4f}",
                     f"{fmt(r.stored_F4_gap)} [{fmt(r.stored_F4_lo90)}, {fmt(r.stored_F4_hi90)}], {'yes' if r.stored_F4_equivalent else 'no'}"])
    L += [table(["label", "encoder", "splits equivalent", "mean gap (range)", "splits with a positive gap", "intervals above zero", "intervals below zero", "reading E2",
                 "mean AUC quantum / RBF / logistic regression", "stored F4: gap [90% interval], equivalent"], rows), "",
          "The threshold of E2 (3 or more of 10 intervals on one side) is descriptive: the ten splits share patients and are not independent.", "",
          "## All 40 split-by-cell comparisons", ""]
    rows = [[int(r.split_seed), r.label, r.encoder, r.d_star, int(r.n_test_patients), f"{r.auc_quantum:.4f}", f"{r.auc_rbf:.4f}", f"{fmt(r.gap)} [{fmt(r.lo90)}, {fmt(r.hi90)}]", r.state,
             f"{fmt(r.gap_q_logreg)} [{fmt(r.gap_q_logreg_lo90)}, {fmt(r.gap_q_logreg_hi90)}]"] for _, r in Cc.iterrows()]
    L += [table(["split", "label", "encoder", "d", "test patients", "quantum AUC", "RBF AUC", "quantum minus RBF [90% interval]", "state", "quantum minus logistic regression [90% interval]"], rows), "",
          "States: equivalent (gap and interval inside 0.005); tie, equivalence not shown (interval includes zero but leaves the band); quantum higher or lower (interval excludes zero and the cell is not equivalent).", "",
          "## E3, edge-hit rates over the tasks (grid frozen)", ""]
    rows = [[r.kernel, int(r.n_tasks), f"{r.C_edge_either_end:.3f}", f"{r.C_edge_top:.3f}", f"{r.bandwidth_edge:.3f}", r.selected_C_counts,
             f"{r.stored_F4_full_pool_C_edge:.3f} / {r.stored_F4_full_pool_bandwidth_edge:.3f} ({int(r.stored_F4_full_pool_tasks)} tasks)"] for _, r in Er.iterrows()]
    L += [table(["kernel", "tasks", "C at an end of the grid", "C at the largest value", "bandwidth at an end", "selected C (count)", "stored F4, full-pool tasks: C edge / bandwidth edge"], rows), "",
          "## Limits", "",
          "- Post hoc: specified after F4 and F4b were known. The grid was frozen on pilot tasks drawn from the stored split, whose training patients overlap the held-out patients of the new splits; "
          "the grid ranges are the only thing carried over (no hyperparameter choice is carried over, each split tunes inside the grid on its own training patients).",
          "- Same cohort: the new held-out sets are new random draws of 20 percent of the same 4,212 patients, so the ten splits overlap and are not independent replications.",
          "- One inner patient partition per split (the one the node of the Gram-matrix job gives, then stored and read by every stage). F4b showed that the count of equivalent cells depends on the inner partition.",
          "- With about 843 test patients the 90 percent interval is several thousandths wide, so a cell can fail the band of 0.005 with no difference established.",
          "- Exact kernels, no shot noise, no device noise. One draw of the full pool per split.", "",
          "## Files", "",
          "`reading_by_split.csv` (40 rows, the rule per split and cell), `reading_cells.csv` (per cell over the splits, stored F4 beside), `reading_splits.csv`, `tasks_by_split.csv` (80 rows), "
          "`all_results.csv` (240 rows: 80 tasks, three methods), `edge_rates.csv`, `split_summary.csv` (counts per split), `summary.json`, `grids_frozen_F4.json`, `paper_sentence.md`, `REPRODUCE.md`, "
          "`checksums.md5`. Per-row scores, Gram matrices, folds and the cohort stay on the cluster under `/orcd/pool/005/sebasmos/qsec_runs/echo_new_splits` (PhysioNet data)."]
    open(os.path.join(HERE, "README.md"), "w").write("\n".join(L) + "\n")
    P = ["# Numbers for the paper (aggregates only; source tables in this folder)", ""]
    if outcome == "incomplete":
        P += ["INCOMPLETE: no sentence.", ""]
    else:
        tie = S["n_cells_consistent_difference"] == 0
        P += ["Sentence: \"On ten new patient-level splits of the echocardiography cohort (patients disjoint between training and test, grids frozen) the quantum kernel and the tuned RBF SVM "
              + ("remain tied" if tie else "differ consistently in " + str(S["n_cells_consistent_difference"]) + " of 4 cells")
              + f": quantum minus RBF AUC between {fmt(S['gap_min'])} and {fmt(S['gap_max'])} in the four full-pool cells; equivalence within 0.005 AUC is shown in {E} of {n} split-by-cell comparisons "
              f"({lo} to {hi} of 4 cells per split).\"", ""]
    P += [f"- Splits: 10 (seeds 2027 to 2036), 20 percent of patients held out per split, {S['n_test_patients_min']} to {S['n_test_patients_max']} test patients, patients on both sides 0.",
          f"- Equivalent within 0.005 AUC (F4 rule): {E} of {n} comparisons; per split {S['equivalent_per_split']}; all four cells equivalent in {k4} of 10 splits; stored split {S['stored_F4_equivalent_cells']} of 4.",
          f"- Quantum minus tuned RBF AUC over the {n} comparisons: {fmt(S['gap_min'])} to {fmt(S['gap_max'])}, mean {fmt(S['gap_mean_over_pairs'])}, largest absolute gap {S['largest_abs_gap']:.4f}.",
          paper_interval_line(S, IV, n),
          f"- Edge-hit rates on the frozen grid over 80 tasks: C {S['C_edge_quantum']:.3f} (quantum) and {S['C_edge_rbf']:.3f} (RBF); bandwidth {S['bw_edge_quantum']:.3f} and {S['bw_edge_rbf']:.3f}."]
    for _, r in Rc.iterrows():
        P += [f"- {r.label}, {r.encoder}: equivalent in {int(r.n_equivalent)} of {int(r.n_splits)} splits; mean gap {fmt(r.gap_mean)} (range {fmt(r.gap_min)} to {fmt(r.gap_max)}); "
              f"mean AUC quantum {r.auc_quantum_mean:.4f}, RBF {r.auc_rbf_mean:.4f}; {r.verdict_E2}."]
    P += ["- Status: post hoc extension of F4; same cohort, new held-out draws; exact kernels.", f"- {CORRECTION_PAPER}"]
    open(os.path.join(HERE, "paper_sentence.md"), "w").write("\n".join(P) + "\n")
    print("\n".join(L[:14])); print("\n".join(P))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
