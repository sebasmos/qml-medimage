#!/usr/bin/env python
"""es_integrity.py -- results/2026-11_echo_new_splits: load check of every per-task file of the ten splits, added on
20 Nov 2026 after the shared storage server was full for a while (about 14:50 to 15:19 EST) and refused writes.
Standalone: imports nothing from this folder, from F4 or from S9.  For each of the 80 tasks it loads
  the part file (json: three method rows with a finite test AUC and inner-CV AUC),
  the per-row test scores (npz: three arrays, as long as N_test of the part file, all finite),
  the tuning cache (json: 330 cells = 11 bandwidths x 15 C x 2 kernels, all finite),
  the inner folds (npz: 3 folds that partition the N_train rows of the part file),
and writes counts only to integrity_after_outage.csv.  Exit 0 only if every file loads and passes.
"""
import csv, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
STORE = "/orcd/pool/005/sebasmos/qsec_runs/echo_new_splits"
SEEDS = list(range(2027, 2037)); LABELS = ["ins", "gender"]; ENCODERS = ["vjepa2-vitl", "vjepa2.1-vitl-mimic-pt-100"]; SIZES = ["full", 128]
METHODS = ["quantum_tuned", "rbf_tuned", "logreg_d_tuned"]
G = json.load(open(os.path.join(HERE, "grids_frozen_F4.json")))["echo"]
N_CELLS = len(G["q_bw"]) * len(G["C_q"]) + len(G["r_bw"]) * len(G["C_r"])


def main():
    rows = []; bad = []
    for s in SEEDS:
        ok = dict(parts=0, scores=0, caches=0, folds=0); nbytes = 0
        for lab in LABELS:
            for enc in ENCODERS:
                for d in SIZES:
                    name = f"echo_{lab}_{enc}_{d}_full_0"; S = os.path.join(STORE, f"split_{s}")
                    paths = dict(parts=os.path.join(S, "parts", name + ".json"), scores=os.path.join(S, "scores", name + ".npz"),
                                 caches=os.path.join(S, "cache", name + ".json"), folds=os.path.join(S, "folds", name + ".npz"))
                    try:
                        part = {r["method"]: r for r in json.load(open(paths["parts"]))}
                        assert sorted(part) == sorted(METHODS) and all(np.isfinite(part[m]["auc"]) and np.isfinite(part[m]["cv_auc"]) for m in METHODS)
                        n_te, n_tr = int(part["quantum_tuned"]["N_test"]), int(part["quantum_tuned"]["N_train"]); ok["parts"] += 1
                    except Exception as e:
                        bad.append(f"{s} {name} part: {type(e).__name__} {str(e)[:80]}"); continue
                    try:
                        z = np.load(paths["scores"]); assert sorted(z.files) == sorted(METHODS)
                        assert all(z[m].shape == (n_te,) and np.isfinite(z[m]).all() for m in METHODS); ok["scores"] += 1
                    except Exception as e:
                        bad.append(f"{s} {name} scores: {type(e).__name__} {str(e)[:80]}")
                    try:
                        c = json.load(open(paths["caches"])); assert len(c) == N_CELLS, len(c)
                        assert all(np.isfinite(v) for v in c.values()); ok["caches"] += 1
                    except Exception as e:
                        bad.append(f"{s} {name} cache: {type(e).__name__} {str(e)[:80]}")
                    try:
                        f = np.load(paths["folds"]); k = int(f["k"]); seen = np.zeros(n_tr, int); assert k == 3
                        for i in range(k):
                            assert len(np.intersect1d(f[f"tr{i}"], f[f"va{i}"])) == 0 and len(f[f"tr{i}"]) + len(f[f"va{i}"]) == n_tr
                            seen[f[f"va{i}"]] += 1
                        assert (seen == 1).all(); ok["folds"] += 1
                    except Exception as e:
                        bad.append(f"{s} {name} folds: {type(e).__name__} {str(e)[:80]}")
                    nbytes += sum(os.path.getsize(p) for p in paths.values() if os.path.exists(p))
        rows.append(dict(split_seed=s, tasks=8, part_files_ok=ok["parts"], score_files_ok=ok["scores"], tuning_caches_ok=ok["caches"], fold_files_ok=ok["folds"], bytes=nbytes))
        print(f"split {s}: parts {ok['parts']}/8 scores {ok['scores']}/8 tuning caches {ok['caches']}/8 folds {ok['folds']}/8", flush=True)
    with open(os.path.join(HERE, "integrity_after_outage.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    tot = {k: sum(r[k] for r in rows) for k in ("part_files_ok", "score_files_ok", "tuning_caches_ok", "fold_files_ok")}
    print(f"integrity: {tot} of 80 each; tuning cells per cache {N_CELLS}; problems {len(bad)}", flush=True)
    for b in bad:
        print("  PROBLEM", b, flush=True)
    return 0 if (not bad and all(v == 80 for v in tot.values())) else 1


if __name__ == "__main__":
    sys.exit(main())
