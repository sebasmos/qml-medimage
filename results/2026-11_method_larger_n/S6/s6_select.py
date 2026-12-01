#!/usr/bin/env python
"""S6: run the ORIGINAL coreset selection (DeepCore Uncertainty / GradMatch, called exactly as original_code/deepcore/main.py calls them) on
ORCD embeddings.  See RUNBOOK_S6.md.  Nothing patient-level is printed or committed; selections stay in ~/orcd/pool/s5_scale/s6/.

  python s6_select.py validate            seed 0..2 at fraction 0.08 on the reconstructed original pool, compare with the stored type 9 / 11 rows
  python s6_select.py select METHOD N D   METHOD in Uncertainty|GradMatch; N rows from the 36,837-row S5 training pool; seed = D
Original call (original_code/deepcore/main.py): methods.<M>(dst_train, args, fraction, seed, epochs=selection_epochs(10), selection_method=Entropy,
balance=True, ...).select().  Flags of run_20_seeds_#11_#9.sh: --optimizer SGD -se 10 --lr 0.01 --batch 128 --label has_pathology; every other
argument is the argparse default of main.py (model MLP, selection_lr 0.1, selection_momentum 0.9, selection weight decay 5e-4, nesterov, balance True).
The only deviation: torch.lstsq (removed from torch) is mapped to torch.linalg.lstsq, the same least-squares solve."""
import glob, itertools, json, os, sys, types
import numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(HERE, "..", "S5"))
sys.path.insert(0, os.path.expanduser("~/orcd/pool/envs/s6_src/DeepCore"))     # upstream DeepCore clone (PatrickZH/DeepCore, 74ec709), private location
import s5_lib as L
import deepcore.methods as methods
SEL = os.path.join(L.WORK, "s6"); os.makedirs(SEL, exist_ok=True)
TAG = os.environ.get("S6_TAG", ""); SHORT = []        # per OMP call: True if the NNLS shortcut was used


def omp_fast(self, A, b, budget, lam=1.):
    """Same orthogonal matching pursuit as DeepCore GradMatch.orthogonal_matching_pursuit (same atom choice rule, same regularised normal equations
    (A_i A_i^T + lam I) x = A_i b, same final NNLS), but the k x k system is solved by an incrementally updated Cholesky factor (O(k^2) per step instead
    of a fresh O(k^3) least squares), which is what makes N = 16,000 feasible in a 2 h job.  Validated against the original solver, see README_S6."""
    from scipy.optimize import nnls
    from scipy.linalg import lstsq as _unused  # noqa
    with torch.no_grad():
        d, n = A.shape; dev = A.device
        budget = 0 if budget <= 0 else min(budget, n)
        x = np.zeros(n, dtype=np.float32); resid = b.clone(); indices = []
        mask = torch.ones(n, dtype=bool, device=dev); all_idx = torch.arange(n, device=dev)
        Ab = torch.zeros(max(budget, 1), d, device=dev); G = torch.zeros(max(budget, 1), max(budget, 1), device=dev, dtype=torch.float64)
        L = torch.zeros(max(budget, 1), max(budget, 1), device=dev, dtype=torch.float64); rhs = torch.zeros(max(budget, 1), device=dev, dtype=torch.float64)
        for i in range(budget):
            proj = torch.matmul(A.T, resid)
            index = all_idx[mask][torch.argmax(proj[mask])]; indices.append(index.item()); mask[index] = False
            a = A[:, index]; k = len(indices)
            Ab[k - 1] = a
            g = (Ab[:k - 1] @ a).double() if k > 1 else torch.zeros(0, device=dev, dtype=torch.float64)
            G[k - 1, :k - 1] = g; G[:k - 1, k - 1] = g; G[k - 1, k - 1] = torch.dot(a, a).double() + lam; rhs[k - 1] = torch.dot(a, b).double()
            if k == 1:
                x_i = (proj[index] / torch.dot(a, a)).view(1); resid = b - a * x_i
                L[0, 0] = torch.sqrt(G[0, 0])
            else:
                y = torch.linalg.solve_triangular(L[:k - 1, :k - 1], g.view(-1, 1), upper=False).view(-1)
                L[k - 1, :k - 1] = y; L[k - 1, k - 1] = torch.sqrt(G[k - 1, k - 1] - y @ y)
                xs = torch.cholesky_solve(rhs[:k].view(-1, 1), L[:k, :k], upper=False).view(-1)
                resid = b - (Ab[:k].T.double() @ xs).float()
        if budget > 1:
            # the NNLS problem min 0.5 xGx - rhsx, x >= 0 has G positive definite (lam = 1), so its solution is unique; if the unconstrained solution xs is
            # strictly positive it satisfies the KKT conditions and IS the NNLS solution (scipy nnls at k = 8,000 takes hours); otherwise scipy nnls as in DeepCore.
            SHORT.append(bool((xs > 0).all()))
            if bool((xs > 0).all()): xx = xs.cpu().numpy()
            else: xx = nnls(G[:budget, :budget].cpu().numpy(), rhs[:budget].cpu().numpy())[0]
            x[indices] = xx
        elif budget == 1:
            x[indices[0]] = 1.
    return x


torch.lstsq = lambda B, A: (torch.linalg.lstsq(A, B).solution, None)


class ArrayDS(torch.utils.data.Dataset):
    """Stands in for the Subset of H5FolderDataset (original_code/deepcore/elixir.py): same attributes the methods read (targets, classes, imgs)."""
    def __init__(self, X, y, ids):
        self.X = torch.tensor(X, dtype=torch.float32); self.targets = np.asarray(y).astype(np.int64)
        self.classes = ["False", "True"]; self.imgs = [(i, int(t)) for i, t in zip(ids, self.targets)]
    def __len__(self): return len(self.targets)
    def __getitem__(self, i): return self.X[i], torch.tensor(self.targets[i], dtype=torch.long)


def make_args(n_feat):
    return types.SimpleNamespace(model="MLP", num_classes=2, channel=1, im_size=(1, n_feat), class_names=["False", "True"], device="cuda", gpu=None,
        workers=0, print_freq=10 ** 9, selection_epochs=10, selection_batch=128, selection_optimizer="SGD", selection_lr=0.1, selection_momentum=0.9,
        selection_weight_decay=5e-4, selection_nesterov=True, selection_test_interval=1, selection_test_fraction=1.0, balance=True, uncertainty="Entropy",
        submodular="GraphCut", submodular_greedy="LazyGreedy", batch=128, lr=0.01, optimizer="SGD", dataset="ELIXIR", label="has_pathology")


def run_method(method, ds, fraction, seed):
    args = make_args(ds.X.shape[1])
    kw = dict(epochs=args.selection_epochs, selection_method=args.uncertainty, balance=args.balance, greedy=args.submodular_greedy, function=args.submodular)
    return methods.__dict__[method](ds, args, fraction, seed, **kw).select()["indices"]


def entropy_pct(X, pth, pool, idx):
    """Mean percentile of the S5 proxy entropy (logistic, as in S5/s5_coreset_check.py) of rows idx within the pool (indices are positions in pool)."""
    prob, _ = L.proxy_probs(X, pth, pool, 0); e = -(prob * np.log(prob) + (1 - prob) * np.log(1 - prob)); return float(pd.Series(e).rank(pct=True).values[idx].mean())


def aldo_ids(enc, t, s):
    f = glob.glob(f"{L.BASE}/{L.ENC_DIR[enc]}/20-seeds/seed_{s}/data_type{t}_*.parquet")[0]
    return set(pd.read_parquet(f, columns=["dicom_id"]).dicom_id)


def validate():
    enc = "rad-dino"; p = np.load(f"{L.WORK}/pool_{enc}.npz"); dic = p["dicom_id"]; ins = p["y"]; X = p["X"].astype(np.float32); pth = np.load(f"{L.WORK}/labels.npz")["path"]
    A = {(t, s): aldo_ids(enc, t, s) for t in (9, 11) for s in range(20)}
    union = set().union(*A.values()); out = dict(union_9_11=len(union))
    # label check against the original metadata csv (filename, insurance, has_pathology)
    meta = pd.read_csv(f"{L.WORK}/orig_meta.csv").set_index("filename"); inm = np.array([d in meta.index for d in dic]); mm = meta.loc[dic[inm]]
    out.update(pool_rows_in_orig_csv=int(inm.sum()), has_pathology_agreement=float((mm.has_pathology.values.astype(int) == pth[inm]).mean()),
               orig_csv_has_pathology_rate=float(mm.has_pathology.mean()), mine_has_pathology_rate=float(pth[inm].mean()),
               insurance_agreement=float(((mm.insurance.values == "Private").astype(int) == ins[inm]).mean()))
    # original pool definition: sorted file names, np.random.seed(42), shuffle, 80 percent train (original_code/deepcore/elixir.py)
    order = np.where(np.isin(dic, list(union)))[0]; order = order[np.argsort(dic[order])]; N = len(order)
    np.random.seed(42); idx = np.arange(N); np.random.shuffle(idx); tr = order[idx[: int(N * 0.8)]]
    out.update(pool_N=N, train_split=len(tr), pool_private=float(ins[order].mean()), pool_path=float(pth[order].mean()))
    pool = tr; Xp = X[pool]; ds = ArrayDS(Xp, pth[pool], dic[pool]); rows = []; sel = {}
    for method, t in (("Uncertainty", 11), ("GradMatch", 9)):
        for s in range(3):
            ix = run_method(method, ds, 0.08, s); g = pool[np.asarray(ix)]; sel[(method, s)] = set(g.tolist())
            a0 = set(np.where(np.isin(dic, list(A[(t, s)])))[0].tolist()); inpool = len(a0 & set(pool.tolist())) / max(len(a0), 1)
            rows.append(dict(method=method, seed=s, n_selected=len(g), private=float(ins[g].mean()), has_pathology=float(pth[g].mean()), entropy_pctile=entropy_pct(X, pth, pool, np.asarray(ix)),
                             aldo_rows_n=len(a0), aldo_private=float(ins[list(a0)].mean()), aldo_has_pathology=float(pth[list(a0)].mean()), aldo_rows_inside_my_train_split=inpool,
                             overlap_with_aldo_same_seed=len(set(g.tolist()) & a0) / len(a0), chance_overlap=len(g) / len(pool)))
    for method, t in (("Uncertainty", 11), ("GradMatch", 9)):
        js = [len(sel[(method, a)] & sel[(method, b)]) / len(sel[(method, a)] | sel[(method, b)]) for a, b in itertools.combinations(range(3), 2)]
        ja = [len(A[(t, a)] & A[(t, b)]) / len(A[(t, a)] | A[(t, b)]) for a, b in itertools.combinations(range(3), 2)]
        out[f"{method}_seed_to_seed_jaccard_mine_vs_aldo"] = [float(np.mean(js)), float(np.mean(ja))]
    pd.DataFrame(rows).to_csv(f"{HERE}/validation_seed0to2.csv", index=False); json.dump(out, open(f"{HERE}/validation_pool.json", "w"), indent=1)
    print(json.dumps(out, indent=1)); print(pd.DataFrame(rows).round(4).to_string())


def select(method, N, d):
    if os.environ.get("S6_FAST_OMP") == "1" or os.path.exists(f"{SEL}/USED_FAST_OMP"):
        methods.GradMatch.orthogonal_matching_pursuit = omp_fast
    f = f"{SEL}/{TAG}sel_{method}_N{N}_d{d}.npy"
    if os.path.exists(f): print("exists", f); return
    enc = "rad-dino"; p = np.load(f"{L.WORK}/pool_{enc}.npz"); X = p["X"].astype(np.float32); dic = p["dicom_id"]; ins = p["y"]; pth = np.load(f"{L.WORK}/labels.npz")["path"]
    trp = np.load(f"{L.WORK}/split.npz")["train_pool"]; ds = ArrayDS(X[trp], pth[trp], dic[trp])
    ix = np.asarray(run_method(method, ds, N / len(trp), d)); g = trp[ix]; assert len(set(g.tolist())) == len(g)
    np.save(f, g)
    row = dict(method=method, N_planned=N, draw=d, n_selected=len(g), private=float(ins[g].mean()), has_pathology=float(pth[g].mean()), entropy_pctile=entropy_pct(X, pth, trp, ix),
               pool_private=float(ins[trp].mean()), pool_has_pathology=float(pth[trp].mean()))
    os.makedirs(f"{HERE}/sel_stats", exist_ok=True); json.dump(row, open(f"{HERE}/sel_stats/{TAG}{method}_N{N}_d{d}.json", "w")); print(row, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "validate": validate()
    elif sys.argv[1] == "worker":                       # resumable: python s6_select.py worker asc|desc ; skips finished selections
        if os.path.exists(f"{HERE}/omptest.json") and not os.path.exists(f"{SEL}/USED_FAST_OMP") and json.load(open(f"{HERE}/omptest.json")).get("pass"):
            open(f"{SEL}/USED_FAST_OMP", "w").write("1")          # fast solver adopted (rule in RUNBOOK/README_S6): validated against the original solver
        jobs = [(m, N, d) for N in (2370, 2000, 8000, 16000) for m in ("Uncertainty", "GradMatch") for d in range(5)]
        for m, N, d in (jobs if sys.argv[2] == "asc" else jobs[::-1]): select(m, N, d)
    else: select(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
