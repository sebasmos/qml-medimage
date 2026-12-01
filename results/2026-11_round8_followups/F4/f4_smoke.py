#!/usr/bin/env python
"""F4 v3d smoke test of the production worker path (RUNBOOK_F4.md Amendment 3d, infrastructure only).  One small production task (the last of the 80: 1,000
training rows) is run through the unchanged S9 run_task with the v3c fold store and the tuning cache, as the workers will run it, but with parts, claims and
per-row scores redirected to /orcd/pool/005/sebasmos/f4_scale/smoke (outside the clone), so nothing of the production output is written.  It runs only when
every tuning cell of that task is already in the cache.  Prints aggregates of that one task only; the production part of the same task must later equal them.
  python f4_smoke.py
"""
import json, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f4_run_v3c as C
B, R, V = C.B, C.R, C.V
S = os.path.join(B.STORE, "smoke")
R.PARTS = os.path.join(S, "parts"); R.CLAIMS = os.path.join(S, "claims"); R.SCORES = os.path.join(S, "scores")
for d in (R.PARTS, R.CLAIMS, R.SCORES):
    os.makedirs(d, exist_ok=True)
T, mode = B.plan("prod"); t, pil, name, bws, Cs = T[-1]
c = json.load(open(f"{R.CACHE}/{name}.json")) if os.path.exists(f"{R.CACHE}/{name}.json") else {}
miss = sum(R.ckey(m, bw, Cv) not in c for m in ("q", "r") for bw in bws[m] for Cv in Cs[m])
print("smoke task", name, "tuning cells missing", miss, flush=True)
if miss:
    sys.exit(5)
C.REQUIRE = True
V.selftest()
R.run_task(t)
for r in json.load(open(os.path.join(R.PARTS, name + ".json"))):
    print("SMOKE", r["method"], r["hyper"], "cv_auc", round(r["cv_auc"], 6), "auc", round(r["auc"], 6), "C_edge", r.get("C_edge"), "bw_edge", r.get("bw_edge"), flush=True)
