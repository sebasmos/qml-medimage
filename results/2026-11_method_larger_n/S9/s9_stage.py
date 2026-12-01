#!/usr/bin/env python
"""S9 autonomous chain (runs inside S9_stage1 / S9_stage2 CPU jobs; only S9_ jobs are ever submitted).
  stage1: after the pilots: rebuild grids.json from pilot_*.json (the pre-written rule already ran inside the pilots), commit + push, submit production chains and stage2.
  stage2: after production: s9_aggregate.py, checksums, commit + push; if tasks are missing, say 'incomplete: N of M' and submit a follow-up chain + a new stage2.
If sbatch cannot be called from a job, the exact commands are written to NEXT_COMMANDS.txt (committed and pushed)."""
import glob, hashlib, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REL = "results/2026-11_method_larger_n/S9"; os.chdir(HERE); sys.path.insert(0, HERE)
CRED = ["-c", "credential.https://github.com.helper=store"]
GENV = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}


def sh(cmd, check=False):
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO, env=GENV)
    print("$", " ".join(cmd)[:200], "->", r.returncode, (r.stdout + r.stderr).strip()[-300:], flush=True)
    return r


def git_push(msg):
    for _ in range(5):
        sh(["git", "add", "-f", REL])
        r = sh(["git", "commit", "-q", "-m", msg, "--", REL])
        if "index.lock" in r.stderr:
            time.sleep(5); continue
        break
    sh(["git"] + CRED + ["fetch", "-q", "origin", "method/larger-n"])
    sh(["git", "merge", "--no-edit", "FETCH_HEAD"])
    r = sh(["git"] + CRED + ["push", "origin", "HEAD:method/larger-n"])
    ls = sh(["git", "ls-remote", "origin", "method/larger-n"]).stdout.split()[:1]
    head = sh(["git", "rev-parse", "HEAD"]).stdout.strip()
    print("pushed head", head[:12], "remote", (ls or [""])[0][:12], flush=True)
    return r.returncode == 0


def sbatch(name, extra, args, dep=None):
    cmd = ["sbatch", "--parsable", f"--job-name={name}"] + extra + ([f"--dependency=afterany:{dep}"] if dep else []) + [f"{HERE}/s9_job.sbatch"] + args
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    jid = r.stdout.strip().split(";")[0]
    cmds = open(f"{HERE}/NEXT_COMMANDS.txt", "a")
    cmds.write(" ".join(cmd) + "\n"); cmds.close()
    if r.returncode != 0 or not jid.isdigit():
        print("SBATCH FAILED", cmd, r.stderr, flush=True); return None
    print("submitted", name, jid, flush=True); return jid


GPU = ["--partition=mit_preemptable", "--gres=gpu:l40s:1", "--export=ALL,S9ENV=qml-embed"]
CPUJ = ["--partition=mit_normal", "--time=04:00:00", "--export=ALL,S9ENV=qml-embed,S9_THREADS=8"]
STG = ["--partition=mit_normal,mit_preemptable", "--cpus-per-task=8", "--mem=32G", "--time=02:00:00", "--export=ALL,S9ENV=qml-embed"]
EXPECT = {"cov": 80, "echo": 80, "fair": 2, "lr": 2, "covtune": 5}


def done_counts():
    import s9_run as R
    T = R.tasks(); c = {a: 0 for a in EXPECT}; failed = []
    for t in T:
        if os.path.exists(f"{HERE}/parts/{R.tid(t)}.json"):
            c[t[0]] += 1
        elif os.path.exists(os.path.expanduser(f"~/orcd/pool/s9_scale/claims/{R.tid(t)}.failed")):
            failed.append(R.tid(t))
    return c, failed


def chains(prev_lane=(None, None), rounds=4, tag="", lr_missing=2):
    """two GPU lanes (<= 2 GPUs at a time), each a chain of 2 h resumable jobs, plus CPU logistic regression jobs; returns the last job id of every chain."""
    lastA = lastB = None; last = []
    for k in range(rounds):
        lastA = sbatch(f"S9_wA{tag}{k}", GPU, ["s9_run.py", "worker", "cov", "covtune", "echo"], lastA)
        armsB = ["fair"] if k < 2 else ["fair", "cov", "covtune", "echo"]
        lastB = sbatch(f"S9_wB{tag}{k}", GPU, ["s9_run.py", "worker"] + armsB, lastB)
    last += [lastA, lastB]
    for i in range(lr_missing):
        last.append(sbatch(f"S9_lr{tag}{i}", CPUJ, ["s9_run.py", "worker", "lr"]))
    return [x for x in last if x]


def stage1():
    open(f"{HERE}/NEXT_COMMANDS.txt", "w").write("# commands this chain submitted (rerun by hand if a stage did not fire)\n")
    miss = [d for d in ("cov", "echo", "fair") if not os.path.exists(f"{HERE}/pilot_{d}.json")]
    n = int(open(f"{HERE}/.stage1_tries").read()) if os.path.exists(f"{HERE}/.stage1_tries") else 0
    if miss:
        print("pilots missing:", miss, "retry", n, flush=True)
        if n >= 3:
            git_push("S9 stage1: pilots incomplete after 3 retries, stopped"); return
        open(f"{HERE}/.stage1_tries", "w").write(str(n + 1))
        ids = []
        if "fair" in miss:
            ids.append(sbatch("S9_pilotB", GPU + ["--export=ALL,S9ENV=qml-embed,S9_THREADS=3"], ["s9_run.py", "pilot", "fair"]))
        if "cov" in miss or "echo" in miss:
            ids.append(sbatch("S9_pilotA", GPU, ["s9_run.py", "pilot"] + [m for m in miss if m != "fair"][:1]))
            if len([m for m in miss if m != "fair"]) > 1:
                ids.append(sbatch("S9_pilotA2", GPU, ["s9_run.py", "pilot", "echo"]))
        sbatch("S9_stage1", STG, ["s9_stage.py", "stage1"], ":".join(i for i in ids if i)); return
    G = {}
    for d in ("cov", "echo", "fair"):
        G[d] = json.load(open(f"{HERE}/pilot_{d}.json"))["final"]
    json.dump(G, open(f"{HERE}/grids.json", "w"), indent=1)
    git_push("S9: pilots finished, final grids frozen (grids.json) before production")
    ids = chains()
    sbatch("S9_stage2", STG, ["s9_stage.py", "stage2"], ":".join(ids))
    json.dump(dict(production_last_jobs=ids, time=time.ctime()), open(f"{HERE}/chain_jobs.json", "w"))
    git_push("S9: production chains submitted")


def checksums():
    files = []
    for p in sorted(glob.glob(f"{HERE}/**", recursive=True)):
        rel = os.path.relpath(p, HERE)
        if os.path.isfile(p) and not rel.startswith(("logs/", "__pycache__")) and rel not in ("checksums.md5", "NEXT_COMMANDS.txt") and not rel.endswith(".pyc") and not rel.startswith("."):
            files.append(rel)
    with open(f"{HERE}/checksums.md5", "w") as f:
        for rel in files:
            f.write(f"{hashlib.md5(open(os.path.join(HERE, rel), 'rb').read()).hexdigest()}  {rel}\n")
    r = subprocess.run(["md5sum", "-c", "checksums.md5"], capture_output=True, text=True, cwd=HERE)
    print("md5sum -c rc", r.returncode, r.stdout.count("OK"), "OK", flush=True)
    return r.returncode == 0


def stage2():
    c, failed = done_counts(); tot = sum(EXPECT.values()); n = sum(c.values())
    print("done", c, "of", EXPECT, "failed", failed, flush=True)
    r = subprocess.run([sys.executable, "-u", "s9_aggregate.py"], cwd=HERE); print("aggregate rc", r.returncode, flush=True)
    follow = n < tot
    k = int(open(f"{HERE}/.stage2_rounds").read()) if os.path.exists(f"{HERE}/.stage2_rounds") else 0
    if follow and k < 3:
        open(f"{HERE}/.stage2_rounds", "w").write(str(k + 1))
        ids = chains(rounds=2, tag=f"f{k}_", lr_missing=(2 - c["lr"]))
        sbatch("S9_stage2", STG, ["s9_stage.py", "stage2"], ":".join(ids))
    ok = checksums()
    git_push(f"S9: aggregates, README, checksums ({'incomplete: %d of %d' % (n, tot) if follow else 'complete'})")


if __name__ == "__main__":
    {"stage1": stage1, "stage2": stage2}[sys.argv[1]]()
