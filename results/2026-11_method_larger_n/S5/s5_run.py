#!/usr/bin/env python
"""S5 (round 5 scale test): resumable worker loop.  See RUNBOOK_S5.md for the design and the fixed reading.

  python s5_run.py worker            claim and run tasks until none are left (any number of workers, one GPU each)
  python s5_run.py list              print the task list size
Per task (arm, encoder, q, N, draw): tuned quantum (beta x C), tuned RBF (gamma x C), tuned logistic regression on the q features,
and (q == 8 only) tuned logistic regression on the FULL embedding; all by inner CV AUC on the same folds of the same tuning subset,
all kernels SVMs through the same libsvm solver on a precomputed Gram.  Aggregates only are written under parts/ (committed);
per-row test scores go to ~/orcd/pool/s5_scale/scores (stay on the cluster).
"""
import json, os, subprocess, sys, time, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import s5_lib as L
from qve.process import data_prepare_cv
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
warnings.filterwarnings("ignore")

PARTS = os.path.join(HERE, "parts"); CLAIMS = os.path.join(L.WORK, "claims"); SCORES = os.path.join(L.WORK, "scores")
C_GRID = [0.1, 0.3, 1, 3, 10, 30, 100]; C_MAX_BIG = 100         # no cap: probe shows libsvm 19 to 29 s at 36,000 rows (C = 1 and 10)
BETA_GRID = [0.25, 0.5, 1.0, 2.0]; GAMMA_FACTORS = [0.1, 0.3, 1, 3, 10]
LR_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]
ENCS = ["rad-dino", "medsiglip"]; QS = [8, 12, 16]
LARGE_N = [1000, 2000, 4000, 8000, 16000, 30000, "full"]; LARGE_DRAWS = 5
LARGE_N_CX = LARGE_N                                    # CheXpert labels (pe, sd): same grid and draws
LOW_N = [100, 200, 400]; LOW_DRAWS = 50
CORESET_N = [2000, 8000, 16000]                         # replications of types 9 (GradMatch) and 11 (Uncertainty), insurance label only
CORESET_SEEDS = [0, 1, 2, 3, 4]                               # anchor arm: rows of the earlier study's data_type9 files, minus the fixed test rows
N_TUNE_MAX = 4000


def tasks():
    """(arm, label, encoder, q, N, draw)."""
    out = []
    for lab, grid in (("ins", LARGE_N), ("pe", LARGE_N_CX), ("sd", LARGE_N_CX)):
        for N in reversed(grid):                                   # biggest first for load balance
            for enc in ENCS:
                for q in QS:
                    for d in range(1 if N == "full" else LARGE_DRAWS):
                        out.append(("large", lab, enc, q, N, d))
    for s in CORESET_SEEDS:
        for enc in ENCS:
            for q in QS:
                out.append(("coreset9", "ins", enc, q, "seed", s))
    for arm in ("gradmatch_rep", "uncert_rep"):
        for N in CORESET_N:
            for enc in ENCS:
                for q in QS:
                    for d in range(LARGE_DRAWS):
                        out.append((arm, "ins", enc, q, N, d))
    for name in L.PUB:
        for N in reversed(LARGE_N):
            for q in QS:
                for d in range(1 if N == "full" else LARGE_DRAWS):
                    out.append(("pub", name, "pub", q, N, d))
    for N in LOW_N:
        for d in range(LOW_DRAWS):
            for enc in ENCS:
                for q in QS:
                    out.append(("low", "ins", enc, q, N, d))
    return out


def tid(t):
    return "_".join(str(x) for x in t)


def need_gb(t):
    arm, lab, enc, q, N, d = t
    n = 36800 if N == "full" else (2400 if N == "seed" else N)
    return 0 if q < 16 else (n + 6000) * 65536 * 16 / 1e9 + 8


def claim(t):
    os.makedirs(CLAIMS, exist_ok=True); os.makedirs(PARTS, exist_ok=True)
    if os.path.exists(f"{PARTS}/{tid(t)}.json"):
        return False
    p = f"{CLAIMS}/{tid(t)}"
    if os.path.exists(p + ".failed"):
        return False
    me = os.environ.get("SLURM_JOB_ID", "0")
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, me.encode()); os.close(fd); return True
    except FileExistsError:
        try:
            owner = open(p).read().strip()
        except Exception:
            return False
        alive = owner != "0" and subprocess.run(["squeue", "-h", "-j", owner], capture_output=True, text=True).stdout.strip() != ""
        if owner == me or not alive:                                # stale claim of a preempted / finished job: take over
            open(p, "w").write(me); return True
        return False


def metrics(y, dec):
    pred = (dec > 0).astype(int)
    return dict(auc=float(roc_auc_score(y, dec)), f1=float(f1_score(y, pred, zero_division=0)), acc=float(accuracy_score(y, pred)),
                n_pred_pos=int(pred.sum()))


def cv_kernel(K, y, folds, Cs):
    s = {C: [] for C in Cs}
    for tr, va in folds:
        Ktr = K[np.ix_(tr, tr)]; Kva = K[np.ix_(va, tr)]
        for C in Cs:
            c = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(Ktr, y[tr])
            s[C].append(roc_auc_score(y[va], c.decision_function(Kva)))
    return {C: float(np.mean(v)) for C, v in s.items()}


def fit_kernel(Ktr, ytr, Kte, C):
    t = time.time(); c = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(Ktr, ytr); fs = time.time() - t
    return c.decision_function(Kte), fs, int(c.n_support_.sum())


def run_task(t):
    import torch, gc
    gc.collect(); torch.cuda.empty_cache()                      # a cached 51 GB pool from earlier tasks made the full-pool tasks run out of memory
    arm, lab, enc, q, N, d = t
    X, y, trp, te = L.load_pub(lab) if arm == "pub" else L.load(enc, lab)
    full = N == "full"
    if arm == "coreset9":                                       # the earlier study's GradMatch-style rows (seed d), patient-disjoint from the test set
        import pandas as pd, glob
        f = glob.glob(f"{L.BASE}/{L.ENC_DIR[enc]}/20-seeds/seed_{d}/data_type9*.parquet")[0]
        ids = set(pd.read_parquet(f, columns=["dicom_id"]).dicom_id)
        dic = np.load(f"{L.WORK}/pool_{enc}.npz")["dicom_id"]
        sel = np.where(np.isin(dic, list(ids)))[0]
        tr_idx = np.intersect1d(sel, trp); N = int(len(tr_idx))
    elif arm in ("gradmatch_rep", "uncert_rep"):                # replications of types 9 and 11 from the 42.8k pool (see RUNBOOK_S5.md); NOT Aldo's ids
        pth = np.load(f"{L.WORK}/labels.npz")["path"]
        p, Z = L.proxy_probs(X, pth, trp, d)
        tr_idx = L.select_gradmatch(p, Z, pth[trp], trp, N) if arm == "gradmatch_rep" else L.select_uncertainty(p, trp, N)
    elif full:
        tr_idx = trp
    else:
        tr_idx = np.random.RandomState(1000 + d).permutation(trp)[:N]       # same rows for both encoders and all q
    Xtr, ytr, Xte, yte = X[tr_idx], y[tr_idx], X[te], y[te]
    n = len(ytr); Cs = [c for c in C_GRID if n <= 8000 or c <= C_MAX_BIG]
    t0 = time.time()
    Ftr, Fte = data_prepare_cv(q, Xtr, Xte, fix_leakage=True, pi_angles=False)         # scaler + PCA + MinMax[-1,1], TRAIN only
    Ftr, Fte = np.asarray(Ftr, float), np.asarray(Fte, float)
    nt = min(n, N_TUNE_MAX)
    folds = list(StratifiedKFold(5 if n <= 400 else 3, shuffle=True, random_state=d).split(Ftr[:nt], ytr[:nt]))
    base = dict(arm=arm, label=lab, encoder=enc, q=q, N=("full" if full else N), N_train=n, draw=d, N_test=len(yte), pos_train=int(ytr.sum()), n_tune=nt)
    rows, scores = [], {}
    gs = 1.0 / (q * Ftr.var())
    # ---- tuning on the first nt training rows, nt = min(N, 4000) (identical folds and budget idea for every method)
    cvq = {}
    for beta in BETA_GRID:
        p = L.gpu_statevectors(Ftr[:nt], beta); K = L.gpu_gram(p, p, unit_diag=True); del p
        for C, s in cv_kernel(K, ytr[:nt], folds, Cs).items():
            cvq[(beta, C)] = s
    bq = max(cvq, key=lambda k: (cvq[k], -BETA_GRID.index(k[0]), -Cs.index(k[1])))
    cvr = {}
    for gf in GAMMA_FACTORS:
        K = np.exp(-gf * gs * ((Ftr[:nt, None, :] - Ftr[None, :nt, :]) ** 2).sum(-1)) if nt <= 1000 else L.gpu_rbf(Ftr[:nt], Ftr[:nt], gf * gs)
        for C, s in cv_kernel(K, ytr[:nt], folds, Cs).items():
            cvr[(gf, C)] = s
    br = max(cvr, key=lambda k: (cvr[k], -GAMMA_FACTORS.index(k[0]), -Cs.index(k[1])))
    t_tune = time.time() - t0
    # ---- final quantum fit at N
    torch.cuda.synchronize(); tk = time.time()
    ps = L.gpu_statevectors(Ftr, bq[0]); pt = L.gpu_statevectors(Fte, bq[0])
    Ktr = L.gpu_gram(ps, ps, unit_diag=True); Kte = L.gpu_gram(pt, ps); del ps, pt; torch.cuda.empty_cache()
    gram_q = time.time() - tk
    dec, fs, nsv = fit_kernel(Ktr, ytr, Kte, bq[1]); del Ktr, Kte
    rows.append(dict(method="quantum_tuned", hyper=f"beta={bq[0]};C={bq[1]}", cv_auc=cvq[bq], gram_sec=round(gram_q, 1), fit_sec=round(fs, 1), n_sv=nsv, **metrics(yte, dec)))
    scores["quantum_tuned"] = dec
    # ---- final RBF fit at N (GPU Gram for the solver input; CPU sklearn Gram timed separately for the cost comparison)
    gam = br[0] * gs
    torch.cuda.synchronize(); tk = time.time()
    Rtr = L.gpu_rbf(Ftr, Ftr, gam); Rte = L.gpu_rbf(Fte, Ftr, gam); torch.cuda.synchronize(); gram_r = time.time() - tk
    tk = time.time(); _ = rbf_kernel(Ftr, Ftr, gamma=gam); _ = rbf_kernel(Fte, Ftr, gamma=gam); gram_rc = time.time() - tk; del _
    dec, fs, nsv = fit_kernel(Rtr, ytr, Rte, br[1]); del Rtr, Rte
    rows.append(dict(method="rbf_tuned", hyper=f"gamma_factor={br[0]};C={br[1]}", cv_auc=cvr[br], gram_sec=round(gram_r, 1), gram_cpu_sec=round(gram_rc, 1), fit_sec=round(fs, 1), n_sv=nsv, **metrics(yte, dec)))
    scores["rbf_tuned"] = dec
    # ---- tuned logistic regression: on the q features (every task) and on the full embedding (q == 8 task only)
    for name, A, B in [("logreg_q_tuned", Ftr, Fte)] + ([("logreg_full_tuned", Xtr, Xte)] if q == 8 else []):
        tk = time.time()
        pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=300))
        g = GridSearchCV(pipe, {"logisticregression__C": LR_GRID}, scoring="roc_auc", cv=folds, n_jobs=1, refit=False)
        g.fit(A[:nt], ytr[:nt]); Cb = g.best_params_["logisticregression__C"]
        pipe.set_params(logisticregression__C=Cb).fit(A, ytr); dec = pipe.decision_function(B)
        rows.append(dict(method=name, hyper=f"C={Cb}", cv_auc=float(g.best_score_), fit_sec=round(time.time() - tk, 1), n_sv=0, **metrics(yte, dec)))
        scores[name] = dec
    os.makedirs(SCORES, exist_ok=True)
    np.savez(f"{SCORES}/{tid(t)}.npz", **scores)
    for r in rows:
        r.update(base); r["tune_sec"] = round(t_tune, 1)
    json.dump(rows, open(f"{PARTS}/{tid(t)}.json", "w"))
    gc.collect(); torch.cuda.empty_cache()
    print(f"done {tid(t)} in {time.time()-t0:.0f}s: " + " ".join(f"{r['method']}={r['auc']:.4f}" for r in rows), flush=True)


def worker():
    import torch
    free_gb = torch.cuda.mem_get_info()[0] / 1e9
    print(f"worker job={os.environ.get('SLURM_JOB_ID')} gpu={torch.cuda.get_device_name(0)} free_gb={free_gb:.0f}", flush=True)
    if not os.path.exists(f"{L.WORK}/split.npz"):
        raise SystemExit("pool missing: run the probe or L.build_pool() first")
    while True:
        did = False
        for t in tasks():
            if t[0] in ("pub", "gradmatch_rep", "uncert_rep") and not os.path.exists(f"{L.WORK}/GO_{t[0]}"):
                continue                                           # these arms start only after their design is pushed (GO_<arm> marker file)
            if need_gb(t) > free_gb:
                continue
            if claim(t):
                try:
                    try:
                        run_task(t)
                    except RuntimeError as e:                    # CUDA out of memory (torch.OutOfMemoryError is a RuntimeError): free the cache, retry once
                        if "out of memory" not in str(e): raise
                        import gc, torch as _tt; gc.collect(); _tt.cuda.empty_cache(); run_task(t)
                except Exception as e:
                    print(f"FAILED {tid(t)}: {type(e).__name__} {str(e)[:200]}", flush=True)
                    open(f"{CLAIMS}/{tid(t)}.failed", "w").write(f"{type(e).__name__} {str(e)[:300]}")       # not retried by this or other workers
                    import torch as _t; _t.cuda.empty_cache()
                did = True
                break
        if not did:
            print("no claimable task left", flush=True); return


if __name__ == "__main__":
    if sys.argv[1] == "list":
        T = tasks(); print(len(T), "tasks;", sum(1 for t in T if t[0] == "large"), "large")
    else:
        worker()
