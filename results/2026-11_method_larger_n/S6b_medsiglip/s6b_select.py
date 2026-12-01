#!/usr/bin/env python
"""S6b: the ORIGINAL coreset selection (DeepCore Uncertainty / GradMatch, through the unchanged S6 module ../S6/s6_select.py) with the selection made on
MedSigLIP v2 embeddings instead of RAD-DINO.  See RUNBOOK_S6b.md.  Nothing patient-level is printed or committed; selections stay in WORK/s6b.

  python s6b_select.py worker            all 40 selections in the runbook order (resumable, finished ones are skipped)
  python s6b_select.py select METHOD N D one selection (METHOD in Uncertainty|GradMatch)
Environment: S6B_SMOKE=1 writes to WORK/s6b_smoke and to no file of this folder.
GradMatch always uses omp_fast of the S6 module (the fast solver); the per-class NNLS shortcut flags are saved."""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); S6 = os.path.abspath(os.path.join(HERE, "..", "S6")); sys.path.insert(0, S6)
import s6_select as S                                     # unchanged S6 code: omp_fast, ArrayDS, run_method, entropy_pct, torch.lstsq mapping
L = S.L
ENC = "medsiglip"; SMOKE = os.environ.get("S6B_SMOKE") == "1"
SEL = os.path.join(L.WORK, "s6b_smoke" if SMOKE else "s6b"); os.makedirs(SEL, exist_ok=True)
STATS = os.path.join(SEL, "sel_stats") if SMOKE else os.path.join(HERE, "sel_stats"); os.makedirs(STATS, exist_ok=True)
S.methods.GradMatch.orthogonal_matching_pursuit = S.omp_fast          # fast solver at every N (RUNBOOK_S6b.md, "Solver")
ORDER = [(m, N, d) for N in (2000, 2370, 8000) for m in ("Uncertainty", "GradMatch") for d in range(5)] + \
        [("Uncertainty", 16000, d) for d in range(5)] + [("GradMatch", 16000, d) for d in range(5)]


def select(method, N, d):
    f = f"{SEL}/sel_{method}_N{N}_d{d}.npy"
    if os.path.exists(f): print("exists", os.path.basename(f), flush=True); return
    p = np.load(f"{L.WORK}/pool_{ENC}.npz"); X = p["X"].astype(np.float32); dic = p["dicom_id"]; ins = p["y"]; pth = np.load(f"{L.WORK}/labels.npz")["path"]
    s = np.load(f"{L.WORK}/split.npz"); trp = s["train_pool"]; te = s["test"]
    assert (dic == np.load(f"{L.WORK}/pool_rad-dino.npz")["dicom_id"]).all(), "pool files are not in the same row order"
    ds = S.ArrayDS(X[trp], pth[trp], dic[trp])
    S.SHORT.clear(); t0 = time.time()
    ix = np.asarray(S.run_method(method, ds, N / len(trp), d)); g = trp[ix]; sec = time.time() - t0
    assert len(set(g.tolist())) == len(g) and not np.isin(g, te).any()
    row = dict(method=method, N_planned=N, draw=d, selection_encoder=ENC, n_selected=int(len(g)), private=float(ins[g].mean()), has_pathology=float(pth[g].mean()),
               entropy_pctile=S.entropy_pct(X, pth, trp, ix), pool_private=float(ins[trp].mean()), pool_has_pathology=float(pth[trp].mean()),
               seconds=round(sec, 1), solver=("omp_fast" if method == "GradMatch" else "n.a."), nnls_shortcut_used_per_class=list(S.SHORT), chance_overlap=float(len(g) / len(trp)))
    r = f"{L.WORK}/s6/sel_{method}_N{N}_d{d}.npy"                       # S6 selection of the same method, N and draw (RAD-DINO embeddings): share of rows in common
    if os.path.exists(r):
        b = np.load(r); row["overlap_share_with_raddino_selection"] = float(len(np.intersect1d(g, b)) / len(b))
    np.save(f + ".tmp.npy", g); os.replace(f + ".tmp.npy", f)
    json.dump(row, open(f"{STATS}/{method}_N{N}_d{d}.json", "w")); print(row, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        for m, N, d in ORDER: select(m, N, d)
        if all(os.path.exists(f"{SEL}/sel_{m}_N{N}_d{d}.npy") for m, N, d in ORDER): open(f"{SEL}/SEL_DONE", "w").write("1"); print("all 40 selections present", flush=True)
    else:
        select(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
