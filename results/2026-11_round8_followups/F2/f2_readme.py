#!/usr/bin/env python
"""Writes README_F2.md and REPRODUCE.md from the reading files (aggregates only).  python f2_readme.py <number of parts>"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); n = int(sys.argv[1])
rd = lambda p: open(f"{HERE}/{p}").read() if os.path.exists(f"{HERE}/{p}") else ""
f2a, f2b = rd("readings_F2a.md"), rd("readings_F2b.md")
verdict = [l for l in f2a.splitlines() if l.startswith("* Verdict") or l.startswith("* All three")]
vl = [l for l in f2b.splitlines() if l.startswith("* ") and ("verdict CHANGES" in l or "verdict unchanged" in l)]
labs = ["S8 R5 (all shares)"] * 2 + ["R5 age/sex/race sensitivity (view and portable removed)"] * 2 + ["S9b R-D1 (stricter age test)"] * 2
summ = [f"* {lab}: " + l[2:] for lab, l in zip(labs, vl)]
summ.append("* Cell flips (a cell that meets the rule under one precision only): R5 MedSigLIP q=16, N=2000 (also in the age/sex/race sensitivity); no R-D1 cell flips.")
summ.append("* Caution: the MedSigLIP R5 change from supported (6 of 6) to mixed (5 of 6) rests on one borderline cell, q=16, N=2000. Its sex share gap is -0.0502 under complex64 and -0.0458 under complex128 against the 5-point threshold, with a 90 percent interval from 300 resamples that excludes 0 in both. The change is fragile, not a robust shift.")
out = ["# F2: S8 fits in complex128, full S8 grid", "",
       "Fixed in `RUNBOOK_F2.md` before any run. Aggregates only; per-row scores stay on the cluster. Detail files: `readings_F2a.md`, `readings_F2b.md`, `f2a_tasks.csv`, `f2b_r5_cells.csv`, `f2b_rd1_cells.csv`, `disagree_c64/`, `disagree_c128/`, `parts/`.", "",
       f"Scope: the quantum fidelity SVM of each of the 60 S8 stage-F tasks (2 encoders, q = 8, 12, 16, N = 2,000 and 8,000, draws 0 to 4) refit in complex128 with the S5 hyperparameters and compared with the stored complex64 decision function. Importance suites, entanglement and Gram spectra of S8 were not recomputed. Tasks completed: {n} of 60.", ""]
if n < 60:
    out += ["## INCOMPLETE", "", f"Only {n} of 60 tasks finished when this file was written; F2b was not computed. Rerun `sbatch f2_final.sbatch` after the remaining tasks finish (see REPRODUCE.md).", ""]
out += ["## Plain outcome, F2a (complex64 adequacy)", ""] + verdict + ["", "Failing task (one): rad-dino q=16, N=8,000, draw 0: 52 of 6,000 decision signs flip (0.867 percent against the 0.5 percent limit) and the disagreement sets (83 under complex64, 73 under complex128) overlap with Jaccard 0.50. Its AUC difference is 1.18e-04, within limit. Detail in `readings_F2a.md`.", ""]
if n >= 60:
    out += ["## Plain outcome, F2b (do the disagreement verdicts change)", ""] + summ + ["", "Per-cell lines, the reproduction gate against the stored S8 and S9b tables, and the age, sex and race sensitivity are in `readings_F2b.md`.", ""]
out += ["## Notes", "", "* All 60 fits ran in one job, F2_worker_h100 28703713, on a single NVIDIA H100 80GB (complex128). Earlier a100 jobs hung on their nodes without a log and a first batch of workers failed at once on a stale S5 path; both are described in the Amendments of `RUNBOOK_F2.md`. The L40S fallback produced no result.",
        "* Readings were fixed before any run and are unchanged; any deviation is in the Amendments section of `RUNBOOK_F2.md`.", ""]
open(f"{HERE}/README_F2.md", "w").write("\n".join(out))
rep = """# Reproduce F2

Environment: conda env `~/orcd/pool/envs/qml-embed` (PyTorch with CUDA, scikit-learn, pandas); no module cuda. Repo root = the clone `QML-MedImage-draft`, folder `results/2026-11_round8_followups/F2/`.
Inputs on the cluster (never committed): S5 pool and split under `~/orcd/pool/s5_scale`, S8 per-row scores `~/orcd/pool/s8_interp/scores` (complex64), metadata `~/orcd/pool/s8_interp/meta.npz`.

1. Fits (GPU, typed GRES, FP64 capable, resumable): `sbatch --partition=mit_preemptable --gres=gpu:<a100|h100|l40s>:1 --requeue --job-name=F2_worker_<type> f2_worker.sbatch`, chained with `--dependency=afterany:<jobid>`. `python f2_run.py list` shows 60 tasks; finished tasks (`parts/Q_*.json`) are skipped. Per-row complex128 scores go to `~/orcd/pool/s8_interp/f2/scores`.
2. Complex64 reproduction of the S8 R5 and S9b R-D1 tables (CPU): `sbatch --job-name=F2_cpu_c64 f2_cpu.sbatch disagree --prec c64`; complex128 version: `--prec c128`.
3. `python f2_aggregate.py f2a`, then `python f2_aggregate.py report`; `python f2_readme.py 60`.
4. `sbatch f2_final.sbatch` does steps 2 to 3, writes README_F2.md, checksums.md5 and commits this folder.
Check: `md5sum -c checksums.md5` from this folder.
"""
open(f"{HERE}/REPRODUCE.md", "w").write(rep)
