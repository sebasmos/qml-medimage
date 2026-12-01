"""R5 run: one (task, seed). Protocols: 'their' (cutn-qsvm literal preprocessing/split/C=1) and 'fair' (README.md).
Writes <out>/raw/<task>_s<seed>_results.csv (long format). Task index 0-7 via argv[1], seed via argv[2]."""
import os, sys, time, warnings
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from qml_exact import kernels
from qml_exact.svm import RBF_GRID
warnings.filterwarnings("ignore")

DATA = "/orcd/pool/005/sebasmos/r5_datasets"
NJ = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
NS = [200, 1000, 2000]
QS = [8, 16]
NTEST_FAIR = 1000
C_GRID = [0.01, 0.1, 1, 10, 100]
TASKS = [  # name, dataset, classes (None = 10-class)
    ("mnist_7v9", "mnist", (7, 9)), ("mnist_0v1", "mnist", (0, 1)), ("mnist_3v5", "mnist", (3, 5)),
    ("mnist_4v9", "mnist", (4, 9)), ("mnist_10c", "mnist", None),
    ("fmnist_shirt_v_tshirt", "fmnist", (0, 6)), ("fmnist_coat_v_pullover", "fmnist", (2, 4)), ("fmnist_10c", "fmnist", None)]
_cache = {}


def load(ds):
    if ds not in _cache:
        z = np.load(os.path.join(DATA, ds + ".npz")); _cache[ds] = (z["X"].astype(np.float64), z["y"].astype(int))
    return _cache[ds]


def prep(Ftr, Fte, q, leak):
    """StandardScaler -> PCA(q, full SVD) -> MinMax[-1,1]. All fitted on train only, except leak=True:
    MinMax fitted on train+test (the authors' data_prepare)."""
    sc = StandardScaler().fit(Ftr); a, b = sc.transform(Ftr), sc.transform(Fte)
    pca = PCA(n_components=q, svd_solver="full", random_state=0).fit(a); a, b = pca.transform(a), pca.transform(b)
    mm = MinMaxScaler((-1, 1)).fit(np.vstack([a, b]) if leak else a)
    return mm.transform(a), mm.transform(b)


def met(y, p, binary):
    r = dict(acc=float(accuracy_score(y, p)), macro_f1=float(f1_score(y, p, average="macro", zero_division=0)),
             acc_first5=float(accuracy_score(y[:5], p[:5])))
    r["f1_pos"] = float(f1_score(y, p, pos_label=1, zero_division=0)) if binary else np.nan
    return r


def evaluate(Ftr, ytr, Fte, yte, q, seed, base, binary, N_use=None):
    """All classifiers in bands A (C=1, no weights) and B (class_weight balanced). Ftr/ytr already sliced to N."""
    rows = []
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    Kcache = {}

    def add(name, band, clf_pred, t0):
        rows.append({**base, "q": q, "band": band, "classifier": name, **met(yte, clf_pred, binary), "sec": round(time.time() - t0, 2)})
    betas = [("qsvm_b1", 1.0)] + ([("qsvm_bw", kernels.beta_value("1/sqrt(q/16)", q))] if q != 16 else [])
    for name, beta in betas:
        t0 = time.time(); Kcache[name] = kernels.quantum_kernels(Ftr, Fte, beta=beta); Kcache[name + "_sec"] = time.time() - t0
    for band, cw in [("A", None), ("B", "balanced")]:
        scoring = "accuracy" if band == "A" else "balanced_accuracy"
        t0 = time.time(); add("linear", band, SVC(kernel="linear", C=1.0, class_weight=cw).fit(Ftr, ytr).predict(Fte), t0)
        t0 = time.time(); add("rbf", band, SVC(kernel="rbf", C=1.0, gamma="scale", class_weight=cw).fit(Ftr, ytr).predict(Fte), t0)
        t0 = time.time()
        gs = GridSearchCV(SVC(kernel="rbf", class_weight=cw), RBF_GRID, scoring=scoring, cv=cv, n_jobs=NJ).fit(Ftr, ytr)
        add("rbf_cv", band, gs.predict(Fte), t0); rows[-1]["hp"] = str(gs.best_params_)
        t0 = time.time(); add("logreg", band, LogisticRegression(C=1.0, class_weight=cw, max_iter=3000).fit(Ftr, ytr).predict(Fte), t0)
        for name, _ in betas:
            Ktr, Kte = Kcache[name]
            t0 = time.time(); add(name, band, SVC(kernel="precomputed", C=1.0, class_weight=cw).fit(Ktr, ytr).predict(Kte), t0)
            rows[-1]["sec"] = round(Kcache[name + "_sec"], 2)
        Ktr, Kte = Kcache["qsvm_b1"]   # QSVM with C tuned by CV (fairness to the quantum side)
        t0 = time.time()
        gq = GridSearchCV(SVC(kernel="precomputed", class_weight=cw), {"C": C_GRID}, scoring=scoring, cv=cv, n_jobs=NJ).fit(Ktr, ytr)
        add("qsvm_b1_cvC", band, gq.predict(Kte), t0); rows[-1]["hp"] = str(gq.best_params_)
    return rows


def theirs_split(X, y, classes, N, seed):
    """Authors: filter classes from OpenML order, take the FIRST MAX rows, 80/20 train_test_split(random_state)."""
    idx = np.arange(len(y)) if classes is None else np.where(np.isin(y, classes))[0]
    MAX = int(np.ceil(N / 0.8)); idx = idx[:MAX]
    return train_test_split(X[idx], y[idx], test_size=0.2, random_state=seed)


def relabel(y, classes):
    return y if classes is None else (y == classes[1]).astype(int)


def main(ti, seed):
    name, ds, classes = TASKS[ti]; binary = classes is not None
    X, y = load(ds)
    os.makedirs(os.path.join(HERE, "raw"), exist_ok=True)
    out = os.path.join(HERE, "raw", f"{name}_s{seed}_results.csv")
    allrows = []
    for N in NS:
        # ---- their protocol (leaky MinMax, first-rows pool, random_state=seed split, default C=1)
        Xa, Xb, ya, yb = theirs_split(X, y, classes, N, seed)
        Xa, Xb, ya, yb = Xa[:N], Xb, relabel(ya[:N], classes), relabel(yb, classes)
        # ---- fair protocol: stratified-by-draw N from official train rows, 1000 from official test rows, train-only fit
        rs = np.random.RandomState(1000 + seed)
        trn = np.arange(60000); tst = np.arange(60000, 70000)
        if classes is not None:
            trn = trn[np.isin(y[trn], classes)]; tst = tst[np.isin(y[tst], classes)]
        itr = rs.choice(trn, N, replace=False); ite = rs.choice(tst, NTEST_FAIR, replace=False)
        Xf, yf, Xg, yg = X[itr], relabel(y[itr], classes), X[ite], relabel(y[ite], classes)
        for proto, (A, ay, B, by, leak) in {"their": (Xa, ya, Xb, yb, True), "fair": (Xf, yf, Xg, yg, False)}.items():
            for q in QS:
                t0 = time.time()
                Ftr, Fte = prep(A, B, q, leak)
                base = dict(task=name, protocol=proto, seed=seed, N=N, n_test=len(by))
                allrows += evaluate(Ftr, ay, Fte, by, q, seed, base, binary)
                print(f"{name} s{seed} N{N} {proto} q{q} {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(allrows).to_csv(out, index=False)
    # ---- literal reproduction of the authors' script: mnist 7 vs 9, MAX=1000, random_state=255, first d train, full val
    if name == "mnist_7v9" and seed == 0:
        Xa, Xb, ya, yb = theirs_split(X, y, classes, 800, 255)   # MAX=1000 -> 800/200
        ya, yb = relabel(ya, classes), relabel(yb, classes)
        lit = []
        for q in QS:
            sc = StandardScaler().fit(Xa); a, b = sc.transform(Xa), sc.transform(Xb)
            pca = PCA(n_components=q, svd_solver="full", random_state=0).fit(a); a, b = pca.transform(a), pca.transform(b)
            mm = MinMaxScaler((-1, 1)).fit(np.vstack([a, b])); a, b = mm.transform(a), mm.transform(b)
            for d in [20, 40, 60, 80, 100, 200, 400, 600, 800]:
                base = dict(task=name, protocol="their_literal", seed=255, N=d, n_test=len(yb))
                lit += evaluate(a[:d], ya[:d], b, yb, q, 255, base, True)
        pd.DataFrame(lit).to_csv(os.path.join(HERE, "raw", "their_literal_results.csv"), index=False)
        print("their_literal done", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
