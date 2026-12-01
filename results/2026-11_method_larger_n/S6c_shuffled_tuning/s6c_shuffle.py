#!/usr/bin/env python
"""S6c: write the stored S6 and S6b selections at N = 8,000 and 16,000 in a seeded random order (same row sets).  See RUNBOOK_S6c.md.

  python s6c_shuffle.py          all 40 selections into WORK/s6c, aggregates into shuffle_stats.csv (committed), marker WORK/s6c/SHUF_DONE
  S6C_SMOKE=1 python s6c_shuffle.py   two selections into WORK/s6c_smoke, nothing written to the repository
Only shares and counts are written to the repository; the row indices stay on the cluster."""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "S5"))
import s5_lib as L
SMOKE = os.environ.get("S6C_SMOKE") == "1"
OUT = os.path.join(L.WORK, "s6c_smoke" if SMOKE else "s6c")
SEED0 = 20261114; N_TUNE = 4000
SELENC = [("rd", "s6", "rad-dino (S6)"), ("ms", "s6b", "medsiglip-v2 (S6b)")]; METHODS = ["GradMatch", "Uncertainty"]; NS = [8000, 16000]; DRAWS = range(5)


def plan():
    out = []
    for tag, folder, name in SELENC:
        for m in METHODS:
            for N in NS:
                for d in DRAWS:
                    out.append(dict(seed=SEED0 + len(out), tag=tag, folder=folder, selection_encoder=name, method=m, N=N, draw=d))
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    lab = np.load(f"{L.WORK}/labels.npz"); pth = lab["path"].astype(float); ins = lab["ins"].astype(float)
    P = plan(); assert len(P) == 40 and len({p["seed"] for p in P}) == 40
    if SMOKE: P = [p for p in P if p["N"] == 8000 and p["draw"] == 0 and (p["tag"], p["method"]) in (("rd", "GradMatch"), ("ms", "Uncertainty"))]
    rows = []
    for p in P:
        s = np.load(f"{L.WORK}/{p['folder']}/sel_{p['method']}_N{p['N']}_d{p['draw']}.npy"); n = len(s)
        perm = np.random.RandomState(p["seed"]).permutation(n); t = s[perm]
        assert len(np.unique(s)) == n and np.array_equal(np.sort(t), np.sort(s))
        f = f"{OUT}/sel_{p['method']}-{p['tag']}_N{p['N']}_d{p['draw']}.npy"
        if os.path.exists(f): assert np.array_equal(np.load(f), t), f
        else: np.save(f, t)
        nt = min(n, N_TUNE)
        rows.append(dict(selection_encoder=p["selection_encoder"], method=p["method"], N=p["N"], draw=p["draw"], shuffle_seed=p["seed"], n_selected=n, n_tune=nt,
                         pathology_share_tuning_rows_first4000=float(pth[s[:nt]].mean()), pathology_share_tuning_rows_shuffled=float(pth[t[:nt]].mean()),
                         pathology_share_selection=float(pth[s].mean()), private_share_tuning_rows_first4000=float(ins[s[:nt]].mean()),
                         private_share_tuning_rows_shuffled=float(ins[t[:nt]].mean()), private_share_selection=float(ins[s].mean()),
                         share_of_shuffled_tuning_rows_from_first4000=float((perm[:nt] < nt).mean())))
    T = pd.DataFrame(rows)
    assert (T.pathology_share_tuning_rows_shuffled.between(0.40, 0.58)).all()
    if not SMOKE:
        T.to_csv(f"{HERE}/shuffle_stats.csv", index=False, float_format="%.6g"); open(f"{OUT}/SHUF_DONE", "w").write("ok")
    print("SHUFFLE_OK", len(T), "selections; pathology share among tuning rows after shuffle: min %.3f max %.3f" % (T.pathology_share_tuning_rows_shuffled.min(), T.pathology_share_tuning_rows_shuffled.max()), flush=True)
