#!/usr/bin/env python
"""es_recount.py -- results/2026-11_echo_new_splits: independent recount of the headline numbers.
Written from scratch: it imports nothing from es_aggregate.py, es_run.py, the F4 folder or the S9 folder.  It reads the
cohort files, the per-task part files and the per-row test scores on the cluster, draws the held-out patients of every
split with its own copy of the split rule, computes the test AUC with scikit-learn (roc_auc_score, not the rank formula
of the aggregate code), runs its own patient-clustered bootstrap with the same protocol (RandomState(0), 1,000 resamples
of test patients, 5th and 95th percentile) and applies the equivalence rule.  It then compares with reading_by_split.csv
and summary.json.  Prints aggregates only.

  python es_recount.py      exit 0 only if everything agrees
"""
import csv, json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__))
STORE = "/orcd/pool/005/sebasmos/qsec_runs/echo_new_splits"
COHORT = os.path.expanduser("~/orcd/pool/s7_scale")
SEEDS = list(range(2027, 2037)); LABELS = ["ins", "gender"]; ENCODERS = ["vjepa2-vitl", "vjepa2.1-vitl-mimic-pt-100"]; SIZES = [128, "full"]
BAND = 0.005; NBOOT = 1000


def held_out(subject, label, seed):
    patients, first_row = np.unique(subject, return_index=True)
    patient_label = label[first_row]; rng = np.random.RandomState(seed); chosen = []
    for cls in (0, 1):
        pool = patients[patient_label == cls]
        chosen.extend(rng.choice(pool, int(round(0.2 * len(pool))), replace=False).tolist())
    return np.flatnonzero(np.isin(subject, chosen))


def clustered_interval(y, sa, sb, groups):
    point = roc_auc_score(y, sa) - roc_auc_score(y, sb)
    ids, inverse = np.unique(groups, return_inverse=True)
    rows_of = [np.flatnonzero(inverse == k) for k in range(len(ids))]
    rng = np.random.RandomState(0); draws = np.full(NBOOT, np.nan)
    for b in range(NBOOT):
        take = np.concatenate([rows_of[k] for k in rng.randint(0, len(ids), len(ids))])
        yy = y[take]
        if 0 < yy.sum() < len(yy):
            draws[b] = roc_auc_score(yy, sa[take]) - roc_auc_score(yy, sb[take])
    return float(point), float(np.nanpercentile(draws, 5)), float(np.nanpercentile(draws, 95))


def main():
    cohort = {e: np.load(os.path.join(COHORT, f"echo_{e}.npz")) for e in ENCODERS}
    mine = {}; n_parts = 0
    for seed in SEEDS:
        for lab in LABELS:
            for enc in ENCODERS:
                c = cohort[enc]; te = held_out(c["subject"], c[lab], seed)
                train_patients = set(np.delete(c["subject"], te).tolist()); test_patients = set(c["subject"][te].tolist())
                assert not (train_patients & test_patients), "a patient is on both sides"
                y = c[lab][te]; grp = c["subject"][te]; best = None
                for d in SIZES:
                    name = f"echo_{lab}_{enc}_{d}_full_0"
                    rows = {r["method"]: r for r in json.load(open(os.path.join(STORE, f"split_{seed}", "parts", name + ".json")))}; n_parts += 1
                    if best is None or rows["quantum_tuned"]["cv_auc"] > best[1]:
                        best = (d, rows["quantum_tuned"]["cv_auc"], name)
                sc = np.load(os.path.join(STORE, f"split_{seed}", "scores", best[2] + ".npz"))
                assert len(sc["quantum_tuned"]) == len(y)
                gap, lo, hi = clustered_interval(y, sc["quantum_tuned"], sc["rbf_tuned"], grp)
                mine[(seed, lab, enc)] = dict(d=str(best[0]), gap=gap, lo=lo, hi=hi, eq=bool(abs(gap) < BAND and lo > -BAND and hi < BAND),
                                              auc_q=float(roc_auc_score(y, sc["quantum_tuned"])), auc_r=float(roc_auc_score(y, sc["rbf_tuned"])), n_pat=len(test_patients))
    bad = []; worst = 0.0
    with open(os.path.join(HERE, "reading_by_split.csv"), newline="") as f:
        table = list(csv.DictReader(f))
    if len(table) != len(mine):
        bad.append(f"rows: table {len(table)} recount {len(mine)}")
    for r in table:
        m = mine[(int(r["split_seed"]), r["label"], r["encoder"])]
        for col, key in (("gap", "gap"), ("lo90", "lo"), ("hi90", "hi"), ("auc_quantum", "auc_q"), ("auc_rbf", "auc_r")):
            dd = abs(float(r[col]) - m[key]); worst = max(worst, dd)
            if dd > 1e-9:
                bad.append(f"{r['split_seed']} {r['label']} {r['encoder']} {col}: table {r[col]} recount {m[key]}")
        if str(r["d_star"]) != m["d"] or (r["equivalent"] == "True") != m["eq"] or int(float(r["n_test_patients"])) != m["n_pat"]:
            bad.append(f"{r['split_seed']} {r['label']} {r['encoder']}: d, verdict or patient count differs")
    S = json.load(open(os.path.join(HERE, "summary.json")))
    n_eq = sum(v["eq"] for v in mine.values()); per_split = {s: sum(v["eq"] for (ss, _, _), v in mine.items() if ss == s) for s in SEEDS}
    gaps = [v["gap"] for v in mine.values()]
    # two different counts (label corrected 21 Nov 2026): "higher"/"lower" are the comparisons that READ higher or lower (interval excludes zero and the comparison is not
    # equivalent; these are the counts of summary.json); "excl_hi"/"excl_lo" are ALL comparisons whose 90 percent interval excludes zero, some of which are classed equivalent.
    higher = sum(1 for v in mine.values() if (not v["eq"]) and v["lo"] > 0); lower = sum(1 for v in mine.values() if (not v["eq"]) and v["hi"] < 0)
    excl_hi = sum(1 for v in mine.values() if v["lo"] > 0); excl_lo = sum(1 for v in mine.values() if v["hi"] < 0)
    excl_eq = sum(1 for v in mine.values() if v["eq"] and (v["lo"] > 0 or v["hi"] < 0))
    consistent = 0
    for lab in LABELS:
        for enc in ENCODERS:
            v = [mine[(s, lab, enc)] for s in SEEDS]
            consistent += int(sum(x["lo"] > 0 for x in v) >= 3 or sum(x["hi"] < 0 for x in v) >= 3)
    checks = [("n_equivalent_pairs", n_eq), ("n_split_cell_pairs", len(mine)), ("n_splits_all_four_equivalent", sum(1 for s in SEEDS if per_split[s] == 4)),
              ("equivalent_per_split_min", min(per_split.values())), ("equivalent_per_split_max", max(per_split.values())),
              ("n_pairs_quantum_higher", higher), ("n_pairs_quantum_lower", lower), ("n_cells_consistent_difference", consistent)]
    for k, v in checks:
        if int(S[k]) != int(v):
            bad.append(f"summary.json {k}: {S[k]} recount {v}")
    for k, v in (("gap_min", min(gaps)), ("gap_max", max(gaps)), ("largest_abs_gap", max(abs(g) for g in gaps)), ("gap_mean_over_pairs", float(np.mean(gaps)))):
        dd = abs(float(S[k]) - v); worst = max(worst, dd)
        if dd > 1e-9:
            bad.append(f"summary.json {k}: {S[k]} recount {v}")
    print(f"recount from {n_parts} part files and the per-row scores of {len(mine)} split-by-cell comparisons")
    print(f"equivalent within {BAND}: {n_eq} of {len(mine)}; per split {per_split}; all four cells in {sum(1 for s in SEEDS if per_split[s] == 4)} of {len(SEEDS)} splits")
    print(f"quantum minus RBF AUC: {min(gaps):+.6f} to {max(gaps):+.6f}, mean {np.mean(gaps):+.6f}; 90 percent interval excludes zero in {excl_hi + excl_lo} of {len(mine)} comparisons: quantum higher {excl_hi}, "
          f"lower {excl_lo} ({excl_eq} of them inside the band and classed equivalent); comparisons that read higher or lower (interval excludes zero, not equivalent): "
          f"quantum higher {higher}, lower {lower}; cells with a consistent difference {consistent}")
    print(f"largest absolute difference to the tables: {worst:.3e}")
    if bad:
        print("DISAGREE:")
        for b in bad:
            print("  ", b)
        return 1
    print("RECOUNT AGREES with reading_by_split.csv and summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
