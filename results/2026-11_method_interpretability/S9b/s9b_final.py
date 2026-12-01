#!/usr/bin/env python
"""S9b finalizer (run by the S9b_final job after the GPU chain): counts finished tasks; if all 60 N and 60 R tasks exist, runs s9b_aggregate.py and writes README_S9b.md,
REPRODUCE.md, checksums.md5 (md5sum -c); otherwise writes an 'incomplete' README, submits a follow-up worker and a new finalizer (at most 4 follow-ups).  Commits and pushes by branch name."""
import glob, os, re, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REL = os.path.relpath(HERE, REPO); PY = "/home/sebasmos/orcd/pool/envs/qml-embed/bin/python"
CNT = os.path.expanduser("~/orcd/pool/s8_interp/s9b_final_count")


def sh(cmd, **k):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=k.pop("cwd", HERE), **k)


def n_done(st):
    return len(glob.glob(f"{HERE}/parts/{st}_*.json"))


def readings_summary():
    out = []
    for ln in open(f"{HERE}/readings_S9b.md"):
        ln = ln.rstrip("\n")
        if ln.startswith("## ") or (ln.startswith("* ") and not ln.startswith("  ")):
            out.append(ln)
    return "\n".join(out)


REPRO = """# Reproducing S9b

Cluster only (PhysioNet data are read in place; per-row scores of S8 and S7 stay in `~/orcd/pool/s8_interp/` and `~/orcd/pool/s7_scale/`). Environment `~/orcd/pool/envs/qml-embed`. S8 code is imported unchanged from the parent folder.
1. GPU stages R (random rotation), N (label permutation null), X (complex128 precision check): `sbatch --partition=mit_preemptable,mit_normal_gpu --gres=gpu:l40s:1 s9b_worker.sbatch` (resumable, claim files in `~/orcd/pool/s8_interp/s9b_claims`, chained with `--dependency=afterany`). Single task: `python s9b_run.py one <R|N|X> <enc> <q> <N> <d>`. 128 tasks (60 R, 60 N, 8 X).
2. CPU stages: `sbatch --job-name=S9b_cpu_<partial|disagree|ref> --partition=mit_normal s9b_cpu.sbatch <partial|disagree|ref>` (writes partial_cells.csv, regression_cells.csv, disagree_cells.csv, ref_table.csv, ref_contrasts.csv).
3. `python s9b_aggregate.py` writes rotation_cells.csv, null_cells.csv, precision_check.csv, partial_readings_cells.csv and readings_S9b.md. `python s9b_final.py` does steps 3 and the README, checksums and push.
4. Checks: `python s9b_smoke.py` (synthetic primitives), `md5sum -c checksums.md5`.
Not obvious from the code: S5 hyperparameters are never retuned; R and N tasks run complex64 as S8 did; Q is Haar from `RandomState(9000 + 100 q + d)`; null permutations use seed 70000 + 1000 d + 10 p + q.
"""


def main():
    nN, nR, nX = n_done("N"), n_done("R"), n_done("X"); complete = nN == 60 and nR == 60
    open(f"{HERE}/REPRODUCE.md", "w").write(REPRO)
    head = ("# S9b: missing controls for the S8 quantum-interpretability analysis\n\nFixed in `RUNBOOK_S9b.md` before any run (commit 2b16443c). Aggregates only; nothing patient-level is here. Detail: `readings_S9b.md`, CSV tables, `parts/`.\n"
            "Grid as S8: MedSigLIP v2 and RAD-DINO, q = 8, 12, 16, N = 2,000 and 8,000, 5 draws, S5 hyperparameters not retuned. Jobs: GPU chain 28549552, 28549553, 28549554, 28558156 (L40S, complex64 for R and N), CPU 28549549 (ref), 28549550 (disagree), 28549551 (partial), finalizer S9b_final.\n\n")
    fixed = ("\n## Outcomes stated plainly\n\n* R-X1 (precision) was NOT met as written: RAD-DINO q = 16, N = 8,000 has 0.87 percent decision-sign flips between complex128 and the S8 complex64 scores against the 0.5 percent limit set in advance (its AUC difference is 1.2e-4); the other 7 tasks pass. complex64 therefore cannot be called adequate for the disagreement-set analysis at q = 16, N = 8,000.\n"
             "* The stricter age reading of R5 (R-D1) is NOT met in any cell: the age standardised difference reaches 0.2 in size only for MedSigLIP q = 8, N = 2,000 (-0.232); the S8 R5 verdict rested on 5-point share gaps.\n"
             "* Amendments to RUNBOOK_S9b: none. The README_S8 erratum (four corrected numbers and the dated complex64 amendment) is appended to `../README_S8.md`.\n"
             "* Limits are those of the runbook: hyperparameters not retuned, one rotation per draw, 20 null fits per cell, partial correlations adjust only for recorded covariates, pooled disagreement sets repeat patients across draws.\n")
    if not complete:
        k = int(open(CNT).read()) if os.path.exists(CNT) else 0
        txt = head + f"## STATUS: incomplete: null tasks {nN} of 60, rotation tasks {nR} of 60 (precision {nX} of 8) at {time.strftime('%Y-%m-%d %H:%M')}\n\nThe GPU chain ended before all tasks finished; the CPU readings below are final, the rotation and null readings are pending.\n" + fixed
        if k < 4:
            open(CNT, "w").write(str(k + 1))
            w = sh("sbatch --parsable --partition=mit_preemptable,mit_normal_gpu --gres=gpu:l40s:1 s9b_worker.sbatch").stdout.strip()
            f = sh(f"sbatch --parsable --job-name=S9b_final --partition=mit_normal,mit_preemptable --cpus-per-task=4 --mem=16G --time=01:00:00 --constraint=rocky8 --exclude=node1700,node1801 --dependency=afterany:{w} --output={HERE}/logs/%x_%j.out s9b_final.sbatch").stdout.strip()
            txt += f"\nFollow-up submitted: worker {w}, finalizer {f}.\n"
        else:
            txt += "\nNo further follow-up submitted (limit of 4 reached); resubmit manually.\n"
        open(f"{HERE}/README_S9b.md", "w").write(txt)
    else:
        r = sh(f"{PY} s9b_aggregate.py")
        if r.returncode != 0:
            open(f"{HERE}/README_S9b.md", "w").write(head + "## STATUS: aggregation failed\n\n```\n" + r.stderr[-1500:] + "\n```\n" + fixed)
        else:
            open(f"{HERE}/README_S9b.md", "w").write(head + "## Readings (supported = all 6 cells of an encoder)\n\n" + readings_summary() + "\n" + fixed)
    files = ["RUNBOOK_S9b.md", "README_S9b.md", "REPRODUCE.md"] + sorted(os.path.basename(p) for p in glob.glob(f"{HERE}/*.py") + glob.glob(f"{HERE}/*.sbatch") + glob.glob(f"{HERE}/*.csv") + glob.glob(f"{HERE}/*.md") if os.path.basename(p) not in ("RUNBOOK_S9b.md", "README_S9b.md", "REPRODUCE.md"))
    files = list(dict.fromkeys(files)) + sorted(os.path.relpath(p, HERE) for p in glob.glob(f"{HERE}/parts/*.json"))
    sh("md5sum " + " ".join(files) + " > checksums.md5"); chk = sh("md5sum -c checksums.md5 | grep -vc ': OK'")
    print("md5 not-ok lines:", chk.stdout.strip())
    paths = " ".join(f"{REL}/{p}" for p in files + ["checksums.md5"])
    for i in range(5):
        a = sh(f"git add -f {paths}", cwd=REPO); c = sh(f"git commit -q -m 'S9b: {'results, readings, README, checksums' if complete else 'partial results, status incomplete'}' -- {paths}", cwd=REPO)
        if c.returncode == 0 or "nothing" in (c.stdout + c.stderr): break
        time.sleep(3)
    sh("git fetch -q origin", cwd=REPO)
    if sh("git merge-base --is-ancestor origin/method/interpretability HEAD", cwd=REPO).returncode != 0:
        print(sh("git merge --no-edit origin/method/interpretability", cwd=REPO).stdout[-300:])
    p = sh("GIT_TERMINAL_PROMPT=0 git -c credential.helper=store push origin HEAD:method/interpretability", cwd=REPO); print((p.stdout + p.stderr)[-300:])
    print(sh("git ls-remote origin method/interpretability; git rev-parse HEAD", cwd=REPO).stdout)


if __name__ == "__main__":
    main()
