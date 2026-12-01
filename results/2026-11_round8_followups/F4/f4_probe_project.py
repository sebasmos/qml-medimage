#!/usr/bin/env python
"""F4 Amendment 3: projection P of the v3 pilot prefill cost from probe_timing_v3.json, by the rule fixed in RUNBOOK_F4.md before the probe was read.
CPU only, seconds.  python f4_probe_project.py [subfolder]   -> probe_projection_v3.json beside the probe file and a printed summary.  Timings only, no AUC, no per-row data."""
import json, math, os, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) > 1:
    HERE = os.path.join(HERE, sys.argv[1])          # for example: python f4_probe_project.py probe_cpu
D = json.load(open(os.path.join(HERE, "probe_timing_v3.json")))
NEW = [3e3, 1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7]; TMO = D["timeout_sec"]; PROCS = 30
chains = collections.defaultdict(list)
for r in D["fits"]:
    chains[(r["task"], r["model"], r["bw"], r["fold"])].append(r)
rows = []
for key, recs in sorted(chains.items()):
    recs.sort(key=lambda r: r["C"])
    meas = {r["C"]: r["seconds"] for r in recs if r["status"] in ("done", "plateau")}
    plat = next((r["C"] for r in recs if r["status"] == "plateau"), None)
    cens = next((r["C"] for r in recs if r["status"] == "censored"), None)
    bad = [r["status"] for r in recs if r["status"].startswith(("died", "not_run", "skipped_after_died"))]
    pts = [(math.log(r["C"]), math.log(max(r["seconds"], 0.05))) for r in recs if r["status"] == "done"]
    law = None
    if len(pts) >= 2:
        mx = sum(p[0] for p in pts) / len(pts); my = sum(p[1] for p in pts) / len(pts)
        b = sum((p[0] - mx) * (p[1] - my) for p in pts) / sum((p[0] - mx) ** 2 for p in pts); law = (my - b * mx, b)
    est, low = [], []
    for c in NEW:
        if plat is not None and c > plat:
            est.append(0.0); low.append(0.0); continue
        below = [meas[k] for k in sorted(meas) if k <= c]
        lb = TMO if (cens is not None and c >= cens) else (below[-1] if below else 0.0)
        if c in meas:
            e = meas[c]
        elif law is not None:
            e = max(math.exp(law[0] + law[1] * math.log(c)), lb)
        else:
            e = lb
        est.append(e); low.append(lb)
    rows.append(dict(task=key[0], model=key[1], bw=key[2], fold=key[3], plateau_at=plat, censored_at=cens, other=bad, exponent=None if law is None else round(law[1], 3),
                     est_sec=round(sum(est), 1), low_sec=round(sum(low), 1), max_fit_est_sec=round(max(est), 1), measured={str(k): v for k, v in meas.items()}))
call = collections.defaultdict(lambda: [0.0, 0.0])
for r in rows:
    k = (r["task"], r["model"], r["bw"]); call[k][0] += r["est_sec"]; call[k][1] += r["low_sec"]
size = lambda task: "full" if "_full_" in task else "4000"
mean = {}
for s in ("full", "4000"):
    v = [x for k, x in call.items() if size(k[0]) == s]
    mean[s] = (sum(x[0] for x in v) / len(v), sum(x[1] for x in v) / len(v), len(v))
P = (144 * mean["full"][0] + 432 * mean["4000"][0]) / PROCS / 3600; Plow = (144 * mean["full"][1] + 432 * mean["4000"][1]) / PROCS / 3600
mx = max(r["max_fit_est_sec"] for r in rows)
out = dict(rule="RUNBOOK_F4.md Amendment 3", n_chains=len(rows), chains_with_plateau=sum(r["plateau_at"] is not None for r in rows), chains_censored=sum(r["censored_at"] is not None for r in rows),
           chains_other=sum(bool(r["other"]) for r in rows), mean_call_core_hours={s: dict(extrapolated=round(m[0] / 3600, 2), lower_bound=round(m[1] / 3600, 2), calls_probed=m[2]) for s, m in mean.items()},
           P_gpu_hours_extrapolated=round(P, 1), P_gpu_hours_lower_bound=round(Plow, 1), max_single_fit_hours_extrapolated=round(mx / 3600, 2),
           go=bool(P <= 36 and mx <= 6 * 3600), cap_gpu_hours=36, first_plan_cap_gpu_hours=72, chains=rows)
json.dump(out, open(os.path.join(HERE, "probe_projection_v3.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "chains"}, indent=1))
for r in rows:
    print(r["task"][10:], r["model"], r["bw"], "fold", r["fold"], "plateau", r["plateau_at"], "censored", r["censored_at"], "exp", r["exponent"], "est_h", round(r["est_sec"] / 3600, 2), r["measured"], r["other"] or "")
