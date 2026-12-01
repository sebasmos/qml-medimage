#!/usr/bin/env python
"""S6c downstream worker: the unchanged S6 worker (../S6/s6_run.py: same task code, grids, folds, solver, test rows) with the arm names, the selection
folder and the output folders redirected to the shuffled selections of s6c_shuffle.py.  See RUNBOOK_S6c.md.

  python s6c_run.py worker     claim and run tasks until none are left
  python s6c_run.py list       task count and how many are finished
  python s6c_run.py smoke      (with S6C_SMOKE=1) two tasks on the smoke selections, written outside the repository
Aggregates only are written under parts/ (committed); per-row test scores go to WORK/scores_s6c (stay on the cluster)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); S6 = os.path.abspath(os.path.join(HERE, "..", "S6")); sys.path.insert(0, S6)
import s6_run as R
L = R.L
SMOKE = os.environ.get("S6C_SMOKE") == "1"
R.S6_ARMS = ("gm_rsel_sh", "un_rsel_sh", "gm_msel_sh", "un_msel_sh")
R.METHOD = {"gm_rsel_sh": "GradMatch-rd", "un_rsel_sh": "Uncertainty-rd", "gm_msel_sh": "GradMatch-ms", "un_msel_sh": "Uncertainty-ms"}
R.S6_N = [8000, 16000]; R.RAND_N = []                    # random arm: stored S5 "large" scores
if SMOKE:
    B = os.path.join(L.WORK, "s6c_smoke"); R.SEL = B; R.PARTS = os.path.join(B, "parts"); R.CLAIMS = os.path.join(B, "claims"); R.SCORES = os.path.join(B, "scores")
else:
    R.SEL = os.path.join(L.WORK, "s6c"); R.PARTS = os.path.join(HERE, "parts"); R.CLAIMS = os.path.join(L.WORK, "claims_s6c"); R.SCORES = os.path.join(L.WORK, "scores_s6c")
GO = os.path.join(L.WORK, "GO_S6C")


def left():
    return [t for t in R.tasks() if not os.path.exists(f"{R.PARTS}/{R.tid(t)}.json") and not os.path.exists(f"{R.CLAIMS}/{R.tid(t)}.failed")]


if __name__ == "__main__":
    if sys.argv[1] == "list":
        T = R.tasks(); print(len(T), "tasks;", len(T) - len(left()), "finished or failed")
    elif sys.argv[1] == "smoke":
        assert SMOKE
        os.makedirs(R.PARTS, exist_ok=True)
        for t in (("gm_rsel_sh", "ins", "medsiglip", 8, 8000, 0), ("un_msel_sh", "ins", "rad-dino", 16, 8000, 0)):
            R.run_task(t); assert os.path.exists(f"{R.SCORES}/{R.tid(t)}.npz")
            r = json.load(open(f"{R.PARTS}/{R.tid(t)}.json")); assert all(x["n_tune"] == 4000 and x["N_train"] == 8000 for x in r) and {"quantum_tuned", "rbf_tuned"} <= {x["method"] for x in r}
        print("SMOKE_TASKS_OK", flush=True)
    else:
        if not os.path.exists(GO): raise SystemExit("GO_S6C marker missing: production starts only after RUNBOOK_S6c.md is pushed and the smoke test passed")
        if not os.path.exists(f"{R.SEL}/SHUF_DONE"): raise SystemExit("shuffled selections missing: run s6c_shuffle.py first")
        assert len(R.tasks()) == 240
        R.worker()
        print("tasks left for other workers or failed:", len(left()), flush=True)
