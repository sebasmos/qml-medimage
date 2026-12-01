#!/usr/bin/env python
"""es_aggregate.py -- results/2026-11_echo_new_splits: part files and per-row test scores of the ten new splits
(on the cluster, outside git) -> aggregate tables.  Applies the F4 equivalence rule per split and the readings E1
to E3 of RUNBOOK.md.  The patient-clustered bootstrap is the S9 function (s9_aggregate.boot, 1,000 resamples of
test patients, seed 0), as in F4.  Writes aggregates only (no per-row value).

  python es_aggregate.py            tables of the ten new splits into this folder
Functions task_table and cell_table are also used by es_smoke_check.py on the stored split.
"""
import json, os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import es_run as E
R, L = E.R, E.L
from s9_aggregate import boot
EQ = 0.005; EDGE = 0.10
MIN_SAME_SIDE = 3            # reading E2: a consistent difference needs 3 or more of the 10 intervals on one side of zero
F4DIR = E.F4


def store_of(split, tag=None):
    return os.path.join(E.BASE, tag or f"split_{split}")


def task_table(split, labels, models, tag=None):
    """One row per (label, encoder, d) of a split: test AUC of the three methods, inner-CV AUC, selected hyperparameters,
    quantum minus RBF and quantum minus logistic regression with the 90 percent patient-clustered interval."""
    S = store_of(split, tag); G = json.load(open(E.GRIDS))["echo"]; out = []; allrows = []
    for lab in labels:
        for m in models:
            P = np.load(f"{L.ECHO}/echo_{m}.npz"); tr, te = E.echo_split(P["subject"], P["ins"] if lab == "ins" else P["gender"], seed=split)
            y = P[lab][te]; grp = P["subject"][te]
            for d in R.ECHO_DS:
                t = ("echo", lab, m, d, "full", 0); f = os.path.join(S, "parts", R.tid(t) + ".json")
                if not os.path.exists(f):
                    continue
                rows = json.load(open(f)); sc = np.load(os.path.join(S, "scores", R.tid(t) + ".npz"))
                for r in rows:
                    allrows.append(dict(split_seed=split, **r))
                g = {r["method"]: r for r in rows}; q, rb, lr = g["quantum_tuned"], g["rbf_tuned"], g["logreg_d_tuned"]
                assert len(sc["quantum_tuned"]) == len(y) == q["N_test"]
                Cq = float(q["hyper"].split("C=")[1]); Cr = float(rb["hyper"].split("C=")[1])
                rec = dict(split_seed=split, label=lab, encoder=m, d=d, n_features=q["q"], N_train=q["N_train"], n_test_rows=len(te), n_test_patients=len(set(grp.tolist())),
                           auc_quantum=q["auc"], auc_rbf=rb["auc"], auc_logreg=lr["auc"], cv_quantum=q["cv_auc"], cv_rbf=rb["cv_auc"],
                           C_quantum=Cq, C_rbf=Cr, bw_quantum=G["q_bw"][q["bw_index"]], bw_rbf=G["r_bw"][rb["bw_index"]],
                           C_edge_quantum=q["C_edge"], C_edge_rbf=rb["C_edge"], C_top_quantum=int(Cq == G["C_q"][-1]), C_top_rbf=int(Cr == G["C_r"][-1]),
                           bw_edge_quantum=q["bw_edge"], bw_edge_rbf=rb["bw_edge"], hyper_quantum=q["hyper"], hyper_rbf=rb["hyper"], hyper_logreg=lr["hyper"])
                pt, lo, hi = boot(y, [sc["quantum_tuned"]], [sc["rbf_tuned"]], groups=grp); rec.update(gap_q_rbf=pt, gap_lo90=lo, gap_hi90=hi)
                pt, lo, hi = boot(y, [sc["quantum_tuned"]], [sc["logreg_d_tuned"]], groups=grp); rec.update(gap_q_logreg=pt, gap_q_logreg_lo90=lo, gap_q_logreg_hi90=hi)
                out.append(rec)
    return pd.DataFrame(out), pd.DataFrame(allrows)


def state(gap, lo, hi):
    if abs(gap) < EQ and lo > -EQ and hi < EQ:
        return "equivalent"
    if lo > 0:
        return "quantum higher"
    if hi < 0:
        return "quantum lower"
    return "tie, equivalence not shown"


def cell_table(Te):
    """The F4 reading per split and cell: d chosen by the quantum inner-CV AUC, equivalent = gap and interval inside 0.005."""
    cells = []
    for (s, lab, m), g in Te.groupby(["split_seed", "label", "encoder"], sort=False):
        b = g.loc[g.cv_quantum.idxmax()]
        eq = bool(abs(b.gap_q_rbf) < EQ and b.gap_lo90 > -EQ and b.gap_hi90 < EQ)
        cells.append(dict(split_seed=s, label=lab, encoder=m, d_star=b.d, n_test_patients=b.n_test_patients, auc_quantum=b.auc_quantum, auc_rbf=b.auc_rbf, auc_logreg=b.auc_logreg,
                          gap=b.gap_q_rbf, lo90=b.gap_lo90, hi90=b.gap_hi90, equivalent=eq, interval_excludes_zero=bool(b.gap_lo90 > 0 or b.gap_hi90 < 0),
                          state=state(b.gap_q_rbf, b.gap_lo90, b.gap_hi90), gap_q_logreg=b.gap_q_logreg, gap_q_logreg_lo90=b.gap_q_logreg_lo90, gap_q_logreg_hi90=b.gap_q_logreg_hi90,
                          C_quantum=b.C_quantum, C_rbf=b.C_rbf, bw_quantum=b.bw_quantum, bw_rbf=b.bw_rbf))
    return pd.DataFrame(cells)


def main():
    T, A = [], []
    for s in E.NEW_SPLITS:
        t, a = task_table(s, E.ALL_LABELS, E.ALL_MODELS)
        T.append(t); A.append(a)
    Te = pd.concat(T, ignore_index=True); Al = pd.concat(A, ignore_index=True)
    n_tasks = len(Te); expected = len(E.NEW_SPLITS) * 8
    Al.to_csv(os.path.join(HERE, "all_results.csv"), index=False)
    Te.to_csv(os.path.join(HERE, "tasks_by_split.csv"), index=False)
    Cc = cell_table(Te); Cc.to_csv(os.path.join(HERE, "reading_by_split.csv"), index=False)
    # ---- E1: equivalent cells per split
    per_split = Cc.groupby("split_seed").agg(n_cells=("equivalent", "size"), n_equivalent=("equivalent", "sum"), n_interval_excludes_zero=("interval_excludes_zero", "sum"),
                                             largest_abs_gap=("gap", lambda x: float(np.abs(x).max()))).reset_index()
    per_split.to_csv(os.path.join(HERE, "reading_splits.csv"), index=False)
    # ---- E2: per cell over the splits
    F4r = pd.read_csv(os.path.join(F4DIR, "reading_F4.csv")); rows = []
    for (lab, m), g in Cc.groupby(["label", "encoder"], sort=False):
        f = F4r[(F4r.label == lab) & (F4r.encoder == m)].iloc[0]
        hi_n = int((g.lo90 > 0).sum()); lo_n = int((g.hi90 < 0).sum())
        verdict = "quantum higher (consistent difference)" if hi_n >= MIN_SAME_SIDE else ("quantum lower (consistent difference)" if lo_n >= MIN_SAME_SIDE else "tie (no consistent difference)")
        rows.append(dict(label=lab, encoder=m, n_splits=len(g), n_equivalent=int(g.equivalent.sum()), n_quantum_higher=hi_n, n_quantum_lower=lo_n, n_tie_equivalence_not_shown=int((g.state == "tie, equivalence not shown").sum()),
                         gap_mean=float(g.gap.mean()), gap_sd=float(g.gap.std(ddof=1)), gap_min=float(g.gap.min()), gap_max=float(g.gap.max()), n_gap_positive=int((g.gap > 0).sum()),
                         widest_interval_half_width=float(((g.hi90 - g.lo90) / 2).max()), auc_quantum_mean=float(g.auc_quantum.mean()), auc_rbf_mean=float(g.auc_rbf.mean()), auc_logreg_mean=float(g.auc_logreg.mean()),
                         auc_quantum_min=float(g.auc_quantum.min()), auc_quantum_max=float(g.auc_quantum.max()), n_d_star_full=int((g.d_star.astype(str) == "full").sum()), verdict_E2=verdict,
                         stored_F4_gap=float(f.gap), stored_F4_lo90=float(f.lo90), stored_F4_hi90=float(f.hi90), stored_F4_equivalent=bool(f.equivalent), stored_F4_auc_quantum=float(f.auc_quantum), stored_F4_auc_rbf=float(f.auc_rbf)))
    Rc = pd.DataFrame(rows); Rc.to_csv(os.path.join(HERE, "reading_cells.csv"), index=False)
    # ---- E3: edge rates over the tasks (grid frozen)
    er = []
    F4a = pd.read_csv(os.path.join(F4DIR, "all_results_F4.csv")); F4full = F4a[F4a.N.astype(str) == "full"]
    for k, name in (("quantum", "quantum_tuned"), ("rbf", "rbf_tuned")):
        f = F4full[F4full.method == name]
        er.append(dict(kernel=name, n_tasks=n_tasks, C_edge_either_end=float(Te[f"C_edge_{k}"].mean()), C_edge_top=float(Te[f"C_top_{k}"].mean()), n_C_top=int(Te[f"C_top_{k}"].sum()),
                       bandwidth_edge=float(Te[f"bw_edge_{k}"].mean()), n_bandwidth_edge=int(Te[f"bw_edge_{k}"].sum()),
                       selected_C_counts=json.dumps({str(a): int(b) for a, b in Te[f"C_{k}"].value_counts().sort_index().items()}),
                       stored_F4_full_pool_tasks=len(f), stored_F4_full_pool_C_edge=float(f.C_edge.mean()), stored_F4_full_pool_bandwidth_edge=float(f.bw_edge.mean())))
    Er = pd.DataFrame(er); Er.to_csv(os.path.join(HERE, "edge_rates.csv"), index=False)
    # ---- headline numbers
    n_pairs = len(Cc); n_eq = int(Cc.equivalent.sum())
    S = dict(complete=bool(n_tasks == expected and n_pairs == len(E.NEW_SPLITS) * 4), n_tasks=n_tasks, n_tasks_expected=expected, n_split_cell_pairs=n_pairs, n_equivalent_pairs=n_eq,
             n_splits=int(Cc.split_seed.nunique()), n_splits_all_four_equivalent=int((per_split.n_equivalent == 4).sum()),
             equivalent_per_split_min=int(per_split.n_equivalent.min()), equivalent_per_split_max=int(per_split.n_equivalent.max()),
             equivalent_per_split=json.dumps({int(a): int(b) for a, b in zip(per_split.split_seed, per_split.n_equivalent)}),
             n_pairs_quantum_higher=int((Cc.state == "quantum higher").sum()), n_pairs_quantum_lower=int((Cc.state == "quantum lower").sum()),
             n_pairs_tie_equivalence_not_shown=int((Cc.state == "tie, equivalence not shown").sum()),
             gap_min=float(Cc.gap.min()), gap_max=float(Cc.gap.max()), largest_abs_gap=float(Cc.gap.abs().max()), gap_mean_over_pairs=float(Cc.gap.mean()),
             n_cells_consistent_difference=int((Rc.verdict_E2 != "tie (no consistent difference)").sum()), cells_quantum_lower="; ".join(f"{r.label} {r.encoder}" for r in Rc.itertuples() if r.verdict_E2.startswith("quantum lower")),
             cells_quantum_higher="; ".join(f"{r.label} {r.encoder}" for r in Rc.itertuples() if r.verdict_E2.startswith("quantum higher")),
             C_edge_quantum=float(Er.C_edge_either_end.iloc[0]), C_edge_rbf=float(Er.C_edge_either_end.iloc[1]), bw_edge_quantum=float(Er.bandwidth_edge.iloc[0]), bw_edge_rbf=float(Er.bandwidth_edge.iloc[1]),
             n_test_patients_min=int(Cc.n_test_patients.min()), n_test_patients_max=int(Cc.n_test_patients.max()), margin=EQ, min_same_side=MIN_SAME_SIDE, stored_F4_equivalent_cells=int(F4r.equivalent.sum()))
    json.dump(S, open(os.path.join(HERE, "summary.json"), "w"), indent=1)
    print(json.dumps(S, indent=1), flush=True)
    print(Cc[["split_seed", "label", "encoder", "d_star", "auc_quantum", "auc_rbf", "gap", "lo90", "hi90", "state"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
