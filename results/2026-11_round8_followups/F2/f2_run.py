#!/usr/bin/env python
"""F2 (see RUNBOOK_F2.md): refit the S8 stage-F quantum fidelity SVM in complex128 for every task of the S8 grid and compare with the stored complex64 decision function.
  python f2_run.py worker | list | one <enc> <q> <N> <d>
S8 code is imported unchanged.  Per-row complex128 scores go to ~/orcd/pool/s8_interp/f2/scores (PhysioNet DUA, never committed); parts/ holds aggregates only."""
import json, os, sys, time, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PAR = os.path.join(REPO, "results", "2026-11_method_interpretability")
sys.path.insert(0, PAR); sys.path.insert(0, REPO)
import s5_lib as L5
import s8_lib as L
import s8_run as R8
warnings.filterwarnings("ignore")
L.S5PARTS = os.path.join(REPO, "results", "2026-11_method_larger_n", "S5", "parts")   # the S8 default pointed to a removed worktree (_wt_n5); same files, now in the clone
F2DIR = os.path.join(L.W8, "f2"); SCORES = os.path.join(F2DIR, "scores")
R8.PARTS = os.path.join(HERE, "parts"); R8.CLAIMS = os.path.join(L.W8, "f2_claims")
PARTS, CLAIMS = R8.PARTS, R8.CLAIMS
ENCS, QS, NS, DRAWS = R8.ENCS, R8.QS, R8.NS, R8.DRAWS
tid = R8.tid


def tasks():
    out = []
    for N in reversed(NS):
        for q in reversed(QS):
            for enc in ENCS:
                for d in range(DRAWS):
                    out.append(("Q", enc, q, N, d))
    return out


def run_task(t):
    import torch, gc
    gc.collect(); torch.cuda.empty_cache()
    _, enc, q, N, d = t
    t0 = time.time(); os.environ["S8_PREC"] = "c128"
    S = R8.setup(enc, q, N, d); Ftr, Fte, ytr, yte = S["Ftr"], S["Fte"], S["ytr"], S["yte"]
    hy = L.s5_hyper(enc, q, N, d)
    beta, Cq = hy["quantum_tuned"]["h"]["beta"], hy["quantum_tuned"]["h"]["C"]
    qm = L.QModel(Ftr, ytr, beta, Cq); d128 = qm.dec(Fte); prec = str(qm.cdt)
    assert "128" in prec, prec
    st = np.load(f"{L.W8}/scores/F_{enc}_{q}_{N}_{d}.npz"); d64, dr = st["dq"], st["dr"]
    a128, a64, a5 = L.auc(yte, d128), L.auc(yte, d64), hy["quantum_tuned"]["auc"]
    s64, s128 = (d64 > 0) != (dr > 0), (d128 > 0) != (dr > 0)
    inter, union = int((s64 & s128).sum()), int((s64 | s128).sum())
    row = dict(stage="Q", enc=enc, q=q, N=N, d=d, prec=prec, beta=beta, Cq=Cq, auc_c128=a128, auc_c64=a64, auc_s5=a5, auc_diff=a128 - a64, gate_c128_vs_s5=abs(a128 - a5),
               sign_flip_share=float(((d128 > 0) != (d64 > 0)).mean()), max_abs_dec_diff=float(np.abs(d128 - d64).max()), dec_sd=float(d64.std()),
               corr=float(np.corrcoef(d128, d64)[0, 1]), set_c64=int(s64.sum()), set_c128=int(s128.sum()), set_inter=inter, set_union=union,
               jaccard=(inter / union if union > 0 else 1.0), both_empty=bool(union == 0), n_sv=qm.n_sv, sec=round(time.time() - t0, 1))
    os.makedirs(SCORES, exist_ok=True)
    np.savez(f"{SCORES}/F_{enc}_{q}_{N}_{d}.npz", dq=d128, dr=dr)
    json.dump(row, open(f"{PARTS}/{tid(t)}.json", "w"))
    print(f"done Q {enc} q={q} N={N} d={d} in {row['sec']:.0f}s auc diff {row['auc_diff']:+.2e} flips {row['sign_flip_share']:.4f} jaccard {row['jaccard']:.3f} ({row['set_c64']}/{row['set_c128']})", flush=True)
    gc.collect(); torch.cuda.empty_cache()


def worker():
    import torch
    free_gb = torch.cuda.mem_get_info()[0] / 1e9; t_start = time.time(); budget = float(os.environ.get("F2_BUDGET_MIN", "45")) * 60
    print(f"worker job={os.environ.get('SLURM_JOB_ID')} gpu={torch.cuda.get_device_name(0)} free_gb={free_gb:.0f} budget_min={budget/60:.0f}", flush=True)
    os.makedirs(PARTS, exist_ok=True)
    while time.time() - t_start < budget:
        did = False
        free_gb = torch.cuda.mem_get_info()[0] / 1e9
        for t in tasks():
            need = 4 + t[3] * 65536 * 16 * 2.6 / 1e9 if t[2] == 16 else 0
            if free_gb < need:
                continue
            if R8.claim(t):
                try:
                    try:
                        run_task(t)
                    except RuntimeError as e:
                        if "out of memory" not in str(e): raise
                        import gc; gc.collect(); torch.cuda.empty_cache(); run_task(t)
                except Exception as e:
                    import traceback
                    print(f"FAILED {tid(t)}: {type(e).__name__} {str(e)[:300]}", flush=True); traceback.print_exc()
                    open(f"{CLAIMS}/{tid(t)}.failed", "w").write(f"{type(e).__name__} {str(e)[:300]}"); torch.cuda.empty_cache()
                did = True
                break
        if not did:
            print("no claimable task left", flush=True); return
    print("budget used, exiting for the chain to continue", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "list":
        print(len(tasks()), "tasks")
    elif sys.argv[1] == "one":
        os.makedirs(PARTS, exist_ok=True); run_task(("Q", sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])))
    else:
        worker()
