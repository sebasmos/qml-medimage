#!/usr/bin/env python
"""Writes README_F3c.md (plain outcome, from results_f3c.json by the reading fixed in RUNBOOK_F3c.md) and checksums.md5."""
import json, os, glob, hashlib
import f3c_lib as C
H = C.OUT; R = json.load(open(H + "/results_f3c.json"))
def f4(v): return "n/a" if v is None else "%.4f" % v
cap = [r for r in R if r.get("status") == "captured"]
gate = [r for r in cap if r.get("gate_capture_reproduces_production")]
nogate = [r for r in cap if not r.get("gate_capture_reproduces_production")]
L = ["# README_F3c: GradMatch at N = 16,000, gradients captured on GPU, both solvers run on CPU", "",
     "Design and reading, fixed before any run: `RUNBOOK_F3c.md`. Commands: `REPRODUCE.md`. Dated post hoc diagnostic of the cause of the difference reported in `../F3/README_F3.md`. Only overlap shares and counts are reported; no row ids are committed.", "",
     "## Plain outcome", ""]
fast = [r for r in gate if r.get("status_fast_cpu") == "finished"]
if not cap:
    L += ["No gradients have been captured yet; there is no result.", ""]
else:
    if nogate:
        L += ["Gate not passed for draw(s) %s: the GPU rerun shares %s of its rows with the stored selection, below 0.98, so the captured gradients are not those of the production run and these draws give no reading on the cause." % (
            [r["draw"] for r in nogate], ", ".join(f4(r.get("overlap_share_gpu_rerun_vs_production")) for r in nogate)), ""]
    if gate:
        L += ["Gate passed for draw(s) %s: the GPU rerun that captured the gradients shares %s of its rows with the stored production selection." % (
            [r["draw"] for r in gate], ", ".join(f4(r["overlap_share_gpu_rerun_vs_production"]) for r in gate)), ""]
    if not fast:
        L += ["The fast solver on CPU has not finished for any draw that passes the gate; there is no reading yet.", ""]
    else:
        hi = [r for r in fast if r["fast_cpu_at_least_098"]]; lo = [r for r in fast if not r["fast_cpu_at_least_098"]]
        desc = "; ".join("draw %d: %s (%d of %d stored rows not selected)" % (r["draw"], f4(r["overlap_share_fast_cpu_vs_production"]), r["production_rows_not_selected_by_fast_cpu"], r["n_production"]) for r in fast)
        L += ["Fast solver on CPU, on the gradients of the GPU run, share of the stored production selection: " + desc + ".", ""]
        if hi and not lo:
            L += ["**Every share is at least 0.98: CPU solver arithmetic on the production gradients reproduces the production selection.** By the reading fixed in advance, the difference reported in F3 for a CPU rerun arises before the solver, in training the selection model and computing the gradients on CPU instead of GPU. These two steps are not separated from each other.", ""]
        elif lo and not hi:
            L += ["**Every share is below 0.98: the arithmetic of the greedy solver on CPU instead of GPU changes the selection by itself.** Whether the CPU training of the selection model adds to the difference reported in F3 is not decided by this check; the F3 share of the same draw is in the table.", ""]
        else:
            L += ["**The draws fall on different sides of 0.98 (at least 0.98: draw(s) %s; below: draw(s) %s). No general cause is stated.**" % ([r["draw"] for r in hi], [r["draw"] for r in lo]), ""]
    ex = [r for r in gate if r.get("status_exact_cpu") == "finished"]
    if ex:
        for r in ex:
            agree = (r["exact_cpu_at_least_098"] == r.get("fast_cpu_at_least_098"))
            L += ["Original solver on CPU, draw %d: share %s (%d stored rows not selected); %d rows differ between the original and the fast solver on CPU. %s" % (
                r["draw"], f4(r["overlap_share_exact_cpu_vs_production"]), r["production_rows_not_selected_by_exact_cpu"], r.get("rows_differing_exact_cpu_vs_fast_cpu", -1),
                "It falls on the same side of 0.98 as the fast solver and confirms the reading above." if agree else "It falls on the other side of 0.98 than the fast solver: both are reported and no single cause is stated."), ""]
    else:
        st = [r.get("exact_cpu_checkpoint_steps_per_class") for r in cap if r["draw"] == 1]
        L += ["Original solver on CPU (draw 1): not finished when this file was written (checkpointed steps per class: %s of budgets near 8,000). Any reading above rests on the fast solver alone; this file is regenerated when the chain ends." % (st[0] if st else "none"), ""]
    L += ["The label of the GradMatch N = 16,000 arm of S6 (non-exact solver, by the rule of F3) is not changed by this check.", ""]
    L += ["| draw | GPU rerun vs stored (gate) | fast solver on CPU vs stored | stored rows not selected (fast) | original solver on CPU vs stored | stored rows not selected (original) | rows differing original vs fast on CPU | F3: CPU rerun vs stored | relative difference of gradients, GPU capture vs F3 CPU capture, per class |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in cap:
        rel = r.get("relative_difference_gradients_gpu_vs_F3_cpu_per_class")
        L.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (r["draw"], f4(r.get("overlap_share_gpu_rerun_vs_production")), f4(r.get("overlap_share_fast_cpu_vs_production")),
                 r.get("production_rows_not_selected_by_fast_cpu", "n/a"), f4(r.get("overlap_share_exact_cpu_vs_production")), r.get("production_rows_not_selected_by_exact_cpu", "n/a"),
                 r.get("rows_differing_exact_cpu_vs_fast_cpu", "n/a"), f4(r.get("F3_share_cpu_rerun_vs_production")), ", ".join("%.3g" % v for v in rel) if rel and None not in rel else "n/a"))
    L += [""]
L += ["## Notes",
      "- One or two selection seeds, one encoder (RAD-DINO), one size. The original solver is run for draw 1 only.",
      "- The gradient difference in the last column is a description (Frobenius norm of the difference over the norm of the CPU capture); it enters no rule.",
      "- All columns: `results_f3c.csv`. Run records: `logs/`."]
open(H + "/README_F3c.md", "w").write("\n".join(L) + "\n")
fs = sorted(f for f in glob.glob(H + "/*") if os.path.isfile(f) and not f.endswith("checksums.md5"))
open(H + "/checksums.md5", "w").write("".join("%s  %s\n" % (hashlib.md5(open(f, "rb").read()).hexdigest(), os.path.basename(f)) for f in fs))
print("\n".join(L))
