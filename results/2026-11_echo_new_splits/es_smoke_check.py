#!/usr/bin/env python
"""es_smoke_check.py -- results/2026-11_echo_new_splits: smoke reproduction of stored numbers.
One stored F4 cell (label and encoder from ES_ONLY, default gender with vjepa2-vitl; both feature sizes, full pool)
was run again through es_run.py on the stored split (seed 2026) with the stored inner folds copied into the smoke
store.  This script compares (a) the two part files with the stored F4 part files and (b) the cell reading computed
by es_aggregate.py (gap, patient-clustered interval, equivalence) with the stored reading_F4.csv and B_echo_F4.csv.
Prints and writes aggregates only.

Verdict, fixed before the comparison was run: IDENTICAL if every selected hyperparameter string is equal and every
compared number agrees to 1e-9 (the F4 README reports a difference of 0 between two GPU types); otherwise FAIL (the
run stops and is reported).
"""
import json, os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("ES_SPLIT", "2026"); os.environ.setdefault("ES_TAG", "smoke_split2026"); os.environ.setdefault("ES_ONLY", "gender,vjepa2-vitl")
import numpy as np, pandas as pd
import es_aggregate as A
E, R = A.E, A.R
TOL = 1e-9
NUM = ["cv_auc", "auc", "f1", "acc", "n_pred_pos", "n_sv", "N_train", "N_test", "pos_train", "n_tune", "bw_index", "bw_edge", "C_edge", "q"]


def main():
    lab, enc = os.environ["ES_ONLY"].split(","); tag = os.environ["ES_TAG"]; S = A.store_of(2026, tag)
    worst = 0.0; hyp = 0; rows = []
    for d in R.ECHO_DS:
        t = ("echo", lab, enc, d, "full", 0); name = R.tid(t) + ".json"
        new = {r["method"]: r for r in json.load(open(os.path.join(S, "parts", name)))}
        old = {r["method"]: r for r in json.load(open(os.path.join(E.F4, "parts", name)))}
        assert set(new) == set(old), (set(new), set(old))
        for m in old:
            same_h = old[m]["hyper"] == new[m]["hyper"]; hyp += int(not same_h)
            dm = max(abs(float(old[m][k]) - float(new[m][k])) for k in NUM if k in old[m] and old[m][k] is not None)
            worst = max(worst, dm)
            rows.append(dict(check="part file", item=f"{name} {m}", stored=old[m]["hyper"], new=new[m]["hyper"], max_abs_diff=dm, same_hyperparameters=same_h))
            print(f"{name} {m}: stored {old[m]['hyper']} | new {new[m]['hyper']} | same hyperparameters {same_h} | test AUC stored {old[m]['auc']:.10f} new {new[m]['auc']:.10f} | "
                  f"largest absolute difference over {len(NUM)} numbers {dm:.3e}", flush=True)
    Te, _ = A.task_table(2026, [lab], [enc], tag=tag); Cc = A.cell_table(Te)
    Bs = pd.read_csv(os.path.join(E.F4, "B_echo_F4.csv")); Bs = Bs[(Bs.label == lab) & (Bs.encoder == enc) & (Bs.N.astype(str) == "full")]
    for _, r in Te.iterrows():
        b = Bs[Bs.d.astype(str) == str(r.d)].iloc[0]
        pairs = [("gap_q_rbf", "gap_q_rbf"), ("gap_lo90", "gap_lo90"), ("gap_hi90", "gap_hi90"), ("gap_q_logreg", "gap_q_logreg"), ("gap_q_logreg_lo90", "gap_q_logreg_lo90"),
                 ("gap_q_logreg_hi90", "gap_q_logreg_hi90"), ("auc_quantum", "auc_quantum"), ("auc_rbf", "auc_rbf"), ("auc_logreg", "auc_logreg_d"), ("cv_quantum", "cv_quantum"), ("cv_rbf", "cv_rbf"),
                 ("n_test_patients", "n_test_patients"), ("n_test_rows", "n_test_rows")]
        dm = max(abs(float(r[a]) - float(b[c])) for a, c in pairs); worst = max(worst, dm)
        rows.append(dict(check="B_echo_F4.csv row", item=f"{lab} {enc} d={r.d} full pool", stored=f"{b.gap_q_rbf:+.6f} [{b.gap_lo90:+.6f}, {b.gap_hi90:+.6f}]",
                         new=f"{r.gap_q_rbf:+.6f} [{r.gap_lo90:+.6f}, {r.gap_hi90:+.6f}]", max_abs_diff=dm, same_hyperparameters=""))
        print(f"B_echo_F4.csv {lab} {enc} d={r.d}: quantum minus RBF stored {b.gap_q_rbf:+.6f} [{b.gap_lo90:+.6f}, {b.gap_hi90:+.6f}] new {r.gap_q_rbf:+.6f} [{r.gap_lo90:+.6f}, {r.gap_hi90:+.6f}] | "
              f"largest absolute difference over {len(pairs)} numbers {dm:.3e}", flush=True)
    F = pd.read_csv(os.path.join(E.F4, "reading_F4.csv")); f = F[(F.label == lab) & (F.encoder == enc)].iloc[0]; c = Cc.iloc[0]
    dm = max(abs(float(c.gap) - float(f.gap)), abs(float(c.lo90) - float(f.lo90)), abs(float(c.hi90) - float(f.hi90)), abs(float(c.auc_quantum) - float(f.auc_quantum)), abs(float(c.auc_rbf) - float(f.auc_rbf)))
    same_cell = bool(str(c.d_star) == str(f.d_star) and bool(c.equivalent) == bool(f.equivalent)); worst = max(worst, dm)
    rows.append(dict(check="reading_F4.csv cell", item=f"{lab} {enc}", stored=f"d {f.d_star} gap {f.gap:+.6f} [{f.lo90:+.6f}, {f.hi90:+.6f}] equivalent {bool(f.equivalent)}",
                     new=f"d {c.d_star} gap {c.gap:+.6f} [{c.lo90:+.6f}, {c.hi90:+.6f}] equivalent {bool(c.equivalent)}", max_abs_diff=dm, same_hyperparameters=same_cell))
    print(f"reading_F4.csv {lab} {enc}: stored d {f.d_star} gap {f.gap:+.6f} [{f.lo90:+.6f}, {f.hi90:+.6f}] equivalent {bool(f.equivalent)} | new d {c.d_star} gap {c.gap:+.6f} "
          f"[{c.lo90:+.6f}, {c.hi90:+.6f}] equivalent {bool(c.equivalent)} | largest absolute difference {dm:.3e} | same d and same verdict {same_cell}", flush=True)
    verdict = "IDENTICAL" if (hyp == 0 and same_cell and worst <= TOL) else "FAIL"
    pd.DataFrame(rows).to_csv(os.path.join(S, "smoke_repro_check.csv"), index=False)
    print(f"hyperparameter strings that differ: {hyp}; largest absolute difference over every compared number: {worst:.3e}", flush=True)
    print(f"SMOKE REPRODUCTION VERDICT: {verdict}", flush=True)
    return 0 if verdict == "IDENTICAL" else 1


if __name__ == "__main__":
    sys.exit(main())
