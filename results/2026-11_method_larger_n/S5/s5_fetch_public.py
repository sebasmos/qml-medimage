"""S5 public-dataset arm: fetch/cache five public binary tasks to ~/orcd/pool/s5_scale/pub_<name>.npz (X float32, y, fixed test and train-pool rows).
mnist_parity and fmnist_parity: label = (class index odd), from the cached R5 arrays; covtype_c2: Covertype class 2 versus the rest (sklearn, figshare);
higgs: OpenML 'higgs' (28 features); adult: OpenML 'adult' (one-hot of categoricals, income > 50K).  Test 6,000 rows stratified (seed 2026),
training pool min(rest, 36,837) rows (seed 2027), like the medical arm."""
import os, sys, numpy as np, pandas as pd
WORK = os.path.expanduser("~/orcd/pool/s5_scale"); os.makedirs(WORK, exist_ok=True)

def finish(name, X, y):
    X = np.asarray(X, np.float32); y = np.asarray(y).astype(int)
    rs = np.random.RandomState(2026)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    nt = int(round(6000 * y.mean()))
    te = np.sort(np.concatenate([rs.choice(pos, nt, replace=False), rs.choice(neg, 6000 - nt, replace=False)]))
    rest = np.setdiff1d(np.arange(len(y)), te)
    tr = np.sort(np.random.RandomState(2027).permutation(rest)[:36837])
    np.savez(f"{WORK}/pub_{name}.npz", X=X, y=y, test=te, train_pool=tr)
    print(name, "rows", len(y), "features", X.shape[1], "positive rate %.3f" % y.mean(), "train pool", len(tr), "test", len(te), flush=True)

for nm, f in (("mnist_parity", "mnist"), ("fmnist_parity", "fmnist")):
    d = np.load(os.path.expanduser(f"~/orcd/pool/r5_datasets/{f}.npz"), allow_pickle=True); print(nm, list(d.keys()))
    X = d["X"] if "X" in d else d[list(d.keys())[0]]; y = d["y"] if "y" in d else d[list(d.keys())[1]]
    finish(nm, X.reshape(len(X), -1) / 255.0, np.asarray(y).astype(int) % 2)
from sklearn.datasets import fetch_covtype, fetch_openml
try:
    c = fetch_covtype(data_home=f"{WORK}/skcache"); finish("covtype_c2", c.data, (c.target == 2).astype(int))
except Exception as e: print("covtype FAILED", repr(e)[:200])
try:
    h = fetch_openml("higgs", version=2, as_frame=False, data_home=f"{WORK}/skcache", parser="auto"); finish("higgs", h.data.astype(np.float64), (h.target.astype(str) == "1").astype(int))
except Exception as e: print("higgs FAILED", repr(e)[:200])
try:
    a = fetch_openml("adult", version=2, as_frame=True, data_home=f"{WORK}/skcache", parser="auto")
    Xa = pd.get_dummies(a.data, dtype=float); ya = (a.target.astype(str).str.contains(">50K")).astype(int).values
    finish("adult", Xa.values, ya)
except Exception as e: print("adult FAILED", repr(e)[:200])
