"""Writes README_F3.md (plain outcome, from results_f3.json by the reading in RUNBOOK_F3.md) and checksums.md5."""
import json, os, glob, hashlib
H = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(H + "/results_f3.json"))
fin = [r for r in R if r.get("status") == "finished"]
nan = float("nan")
L = ["# README_F3: exact original GradMatch solver at N = 16,000 (S6)", "",
     "Design and reading, fixed before any run: `RUNBOOK_F3.md`. Commands: `REPRODUCE.md`. Only overlap shares and counts are reported; no row ids are committed.", ""]
if not fin:
    L += ["Status: no draw has finished yet.", ""]
else:
    ok = all(r["passes_098"] for r in fin)
    L += ["## Plain outcome", ""]
    if ok:
        L += ["The shortcut is exact at N = 16,000 for the %d finished draw(s): the original DeepCore solver (scipy lstsq at every step, scipy nnls at the end, on CPU) selects at least 98 percent of the rows of the stored production selection. **The S6 label of the GradMatch N = 16,000 arm does not change.**" % len(fin), ""]
    else:
        L += ["The overlap share is below 0.98 for at least one draw, so by the rule fixed beforehand **the GradMatch N = 16,000 arm of S6 must be labelled \"non-exact solver\"**. The counts of differing rows are in the table. Read the control columns next to it before interpreting the cause.", ""]
        same = [r["draw"] for r in fin if r.get("rows_differing_exact_vs_fast") == 0]
        diff = [r["draw"] for r in fin if r.get("rows_differing_exact_vs_fast") not in (None, 0)]
        if len(same) == len(fin):
            L += ["Control: on identical gradients the exact and the fast solver select the same rows in every finished draw, so the failure of the primary rule is not caused by the solver change. The fast solver rerun on CPU differs from the stored production selection as the exact solver does, so the difference arises from rerunning the selection on CPU instead of GPU.", ""]
        else:
            L += ["Control: on identical gradients the exact and the fast solver select the same rows in draw(s) %s and differ in draw(s) %s; the control is missing for %d finished draw(s). Counts are in the table." % (same, diff, len(fin) - len(same) - len(diff)), ""]
    L += ["| draw | rows exact | rows production | overlap share exact vs production | production rows not selected by exact | exact vs fast solver, same gradients | rows differing exact vs fast | fast on CPU vs production | NNLS seconds per class (exact) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in fin:
        L.append("| {} | {} | {} | {:.4f} | {} | {:.4f} | {} | {:.4f} | {} |".format(
            r["draw"], r["n_exact"], r["n_production"], r["overlap_share_exact_vs_production"], r["rows_differing_from_production"],
            r.get("overlap_share_exact_vs_fast_same_gradients", nan), r.get("rows_differing_exact_vs_fast", "n/a"),
            r.get("overlap_share_fast_cpu_vs_production", nan), [round(s) for s in r["exact_nnls_seconds_per_class"]]))
    L += [""]
nf = [r["draw"] for r in R if r.get("status") != "finished"]
if nf:
    L += ["Draw(s) %s: exact run not finished when this file was written (the file is regenerated when the chain ends)." % nf, ""]
L += ["## Notes", "- Control = the S6 fast solver run on CPU on the identical captured gradients; it separates the change of solver from everything else in rerunning the selection on CPU instead of GPU (production selections were made on GPU). No gradients were captured on GPU, so the training numerics of the selection model and the CPU versus GPU arithmetic inside the greedy choice of the solver are not separated (amendment 3 of the runbook).",
      "- Runtime: see `logs/` (per-class step logs) and `results_f3.csv`."]
open(H + "/README_F3.md", "w").write("\n".join(L) + "\n")
fs = sorted(f for f in glob.glob(H + "/*") if os.path.isfile(f) and not f.endswith("checksums.md5"))
open(H + "/checksums.md5", "w").write("".join("%s  %s\n" % (hashlib.md5(open(f, "rb").read()).hexdigest(), os.path.basename(f)) for f in fs))
