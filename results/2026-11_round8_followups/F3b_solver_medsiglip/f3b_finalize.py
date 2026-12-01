#!/usr/bin/env python
"""Writes README_F3b.md from solver_check_medsiglip.json (the run of the runbook) and, when present, solver_check_medsiglip_a100.json (amendment 2), and checksums.md5."""
import json, os, glob, hashlib
H = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(H + "/solver_check_medsiglip.json")); R = P["results"]; assert [r["N"] for r in R] == [2000, 8000]
fa = H + "/solver_check_medsiglip_a100.json"; A = json.load(open(fa)) if os.path.exists(fa) else None
if A and [r["N"] for r in A["results"]] != [2000, 8000]: A = None
def cnt(r, k): return int(round(r[k] * r["n_stored_s6b"]))
def table(rs):
    T = ["| N | rows, original solver | rows, fast solver | overlap share, original vs fast, identical gradients | rows differing | NNLS shortcut taken per class | largest absolute weight difference | seconds original per class | seconds fast per class | fast solver of this rerun vs stored S6b selection | original solver vs stored S6b selection | GPU |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rs:
        T.append("| {:,} | {:,} | {:,} | {:.4f} | {} | {} | {:.2g} | {} | {} | {:.4f} ({:,} of {:,}) | {:.4f} ({:,} of {:,}) | {} |".format(
            r["N"], r["n_original"], r["n_fast"], r["overlap_share_original_vs_fast_identical_gradients"], r["rows_differing_original_vs_fast"], r["nnls_shortcut_used_per_class"],
            r["max_abs_weight_difference"], r["seconds_original_per_class"], r["seconds_fast_per_class"], r["overlap_share_fast_rerun_vs_stored_s6b"], cnt(r, "overlap_share_fast_rerun_vs_stored_s6b"), r["n_stored_s6b"],
            r["overlap_share_original_vs_stored_s6b"], cnt(r, "overlap_share_original_vs_stored_s6b"), r["n_stored_s6b"], r["gpu"].replace("NVIDIA ", "")))
    return T
sh = [r["overlap_share_original_vs_fast_identical_gradients"] for r in R]; df = [r["rows_differing_original_vs_fast"] for r in R]
sec = [r["overlap_share_fast_rerun_vs_stored_s6b"] for r in R]; gpu = R[0]["gpu"].replace("NVIDIA ", "")
L = ["# README_F3b: fast GradMatch solver against the original solver on MedSigLIP selection embeddings", "",
     "Design and rule, fixed before any run: `RUNBOOK_F3b.md` (pushed 14 Nov 2026, before the first job). Commands: `REPRODUCE.md`. A dated post hoc check of a method component of S6b (`../../2026-11_method_larger_n/S6b_medsiglip`); no S6b selection, score or table is changed. Only shares, counts and seconds are reported; no row ids are committed.", "",
     "## Plain outcome", ""]
if P["pass"]:
    L += ["**Pass (rule: overlap share at least 0.98 at both sizes).** On MedSigLIP v2 selection embeddings, on identical gradients, the fast solver selects the same rows as the original DeepCore solver at N = 2,000 and at N = 8,000 in selection seed 0: overlap share %.4f and %.4f, %d and %d rows differ." % (sh[0], sh[1], df[0], df[1]), "",
          "Reading, as fixed in the runbook: the label of the S6b GradMatch arm is unchanged, and the statement that the fast solver was not compared with the original solver on these embeddings no longer holds for 2,000 and 8,000 rows. It holds for one selection seed. Nothing is implied for 16,000 rows on these embeddings, where the original solver was not run.", ""]
else:
    L += ["**Fail (rule: overlap share at least 0.98 at both sizes).** On MedSigLIP v2 selection embeddings, on identical gradients, the overlap share between the original DeepCore solver and the fast solver is %.4f at N = 2,000 and %.4f at N = 8,000 in selection seed 0 (%d and %d rows differ). By the rule the S6b GradMatch arm is reported as made with a solver that does not reproduce the original solver on these embeddings at the failing size." % (sh[0], sh[1], df[0], df[1]), ""]
L += ["This is a check of a solver, not a comparison of models: no model is fitted or scored, so it is neither a gain, a tie nor a loss for the quantum kernel.", ""]
L += ["## The run of the runbook (%s, amendment 1)" % gpu, ""] + table(R) + [""]
if min(sec) >= 0.98:
    L += ["Secondary: the fast solver of this rerun selects %.4f and %.4f of the stored S6b selection of the same size and seed, so the gradients of this rerun are those of the production run within the threshold." % (sec[0], sec[1]), ""]
else:
    L += ["Secondary (not part of the rule): the fast solver of this rerun selects %.4f (N = 2,000) and %.4f (N = 8,000) of the stored S6b selection of the same size and seed, below 0.98. This rerun therefore did not reproduce the gradients of the stored production selection, and the result above is stated for the gradients of this rerun only. The run was made on an %s (amendment 1 of the runbook); the stored S6b selections were made on an a100." % (sec[0], sec[1], gpu) + (" The original solver differs from the stored selection by the same counts, so the difference lies in the gradients of the run and not in the solver; whether a rerun on an a100 reproduces the stored rows is what the repeat below records." if all(r["overlap_share_original_vs_stored_s6b"] == r["overlap_share_fast_rerun_vs_stored_s6b"] for r in R) else ""), ""]
L += ["## Repeat on the GPU type of the stored selections (a100; amendment 2 of the runbook, added after the result above was read)", ""]
if A is None:
    L += ["Queued, not finished when this file was written. The job regenerates this file when it ends. The outcome above does not depend on it.", ""]
else:
    ra = A["results"]; sa = [r["overlap_share_original_vs_fast_identical_gradients"] for r in ra]; da = [r["rows_differing_original_vs_fast"] for r in ra]; se = [r["overlap_share_fast_rerun_vs_stored_s6b"] for r in ra]
    L += [("**Pass** by the same rule" if A["pass"] else "**Fail** by the same rule") + ": overlap share between the original and the fast solver on identical gradients %.4f (N = 2,000) and %.4f (N = 8,000), %d and %d rows differ. " % (sa[0], sa[1], da[0], da[1])
          + ("The fast solver of this repeat selects %.4f and %.4f of the stored S6b selection, so here the gradients are those of the production run within the threshold, and the two solvers were compared on them." % (se[0], se[1]) if min(se) >= 0.98 else
             "The fast solver of this repeat selects %.4f and %.4f of the stored S6b selection, below 0.98 at one size at least: the repeat on the same GPU type did not reproduce the gradients of the production run either." % (se[0], se[1])), ""] + table(ra) + [""]
L += ["## Limits", "- One selection seed (draw 0), two sizes, one label (`has_pathology`), as in the S6 check on RAD-DINO embeddings.",
      "- The original solver was not run at 16,000 rows on MedSigLIP embeddings. On RAD-DINO embeddings that comparison is `../F3`.",
      "- The check was specified after the S6b results were known.", "",
      "## Files", "`solver_check_medsiglip.json` and `.csv` (the run of the runbook), `solver_check_medsiglip_a100.json` and `.csv` (the repeat, when finished), `logs/`, `f3b_check.py`, `f3b.sbatch`, `f3b_finalize.py`, `f3b_finalize.sh`, `RUNBOOK_F3b.md`, `REPRODUCE.md`, `checksums.md5`. Private selections: `/orcd/pool/005/sebasmos/s5_scale/f3b/` and `f3b_a100/` (cluster only)."]
open(H + "/README_F3b.md", "w").write("\n".join(L) + "\n")
fs = sorted(f for f in glob.glob(H + "/*") if os.path.isfile(f) and not f.endswith("checksums.md5"))
open(H + "/checksums.md5", "w").write("".join("%s  %s\n" % (hashlib.md5(open(f, "rb").read()).hexdigest(), os.path.basename(f)) for f in fs))
