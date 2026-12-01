#!/usr/bin/env python
"""S6b downstream worker: the unchanged S6 worker (../S6/s6_run.py: same task code, grids, folds, solver, test rows) with the arm names, the selection
folder and the output folders redirected.  See RUNBOOK_S6b.md.

  python s6b_run.py worker     claim and run tasks until none are left; while selections are still being made, wait and look again
  python s6b_run.py list       task count and how many are finished
  python s6b_run.py smoke      (with S6B_SMOKE=1) two tasks on the smoke selections, written outside the repository
Aggregates only are written under parts/ (committed); per-row test scores go to WORK/scores_s6b (stay on the cluster)."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); S6 = os.path.abspath(os.path.join(HERE, "..", "S6")); sys.path.insert(0, S6)
import s6_run as R
L = R.L
SMOKE = os.environ.get("S6B_SMOKE") == "1"
R.S6_ARMS = ("gm_msel", "un_msel"); R.METHOD = {"gm_msel": "GradMatch", "un_msel": "Uncertainty"}; R.RAND_N = []      # random arms: stored S5 "large" and S6 "rand_s6" scores
if SMOKE:
    B = os.path.join(L.WORK, "s6b_smoke"); R.SEL = B; R.PARTS = os.path.join(B, "parts"); R.CLAIMS = os.path.join(B, "claims"); R.SCORES = os.path.join(B, "scores")
else:
    R.SEL = os.path.join(L.WORK, "s6b"); R.PARTS = os.path.join(HERE, "parts"); R.CLAIMS = os.path.join(L.WORK, "claims_s6b"); R.SCORES = os.path.join(L.WORK, "scores_s6b")
GO = os.path.join(L.WORK, "GO_S6B")


def left():
    return [t for t in R.tasks() if not os.path.exists(f"{R.PARTS}/{R.tid(t)}.json") and not os.path.exists(f"{R.CLAIMS}/{R.tid(t)}.failed")]


if __name__ == "__main__":
    if sys.argv[1] == "list":
        T = R.tasks(); print(len(T), "tasks;", len(T) - len(left()), "finished or failed")
    elif sys.argv[1] == "smoke":
        assert SMOKE
        os.makedirs(R.PARTS, exist_ok=True)
        for t in (("gm_msel", "ins", "medsiglip", 8, 2000, 0), ("un_msel", "ins", "rad-dino", 16, 2000, 0)):
            R.run_task(t); assert os.path.exists(f"{R.PARTS}/{R.tid(t)}.json") and os.path.exists(f"{R.SCORES}/{R.tid(t)}.npz")
        print("SMOKE_TASKS_OK", flush=True)
    else:
        if not os.path.exists(GO): raise SystemExit("GO_S6B marker missing: production starts only after RUNBOOK_S6b.md is pushed and the smoke test passed")
        while True:
            R.worker()
            if not left(): print("all tasks finished or failed", flush=True); break
            if os.path.exists(f"{R.SEL}/SEL_DONE") or os.path.exists(f"{R.SEL}/STOP_WAIT"):
                time.sleep(90); R.worker()                       # one more pass for tasks released by a worker that ended
                print("selections complete; tasks left for other workers or failed:", len(left()), flush=True); break
            time.sleep(60)                                       # selections still running in the other job
