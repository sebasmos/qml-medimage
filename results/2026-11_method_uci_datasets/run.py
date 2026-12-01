"""R2 run: one dataset (name or datasets.csv row index), seeds 0-9, protocol of README.md (pre-registered).
Writes <out>/raw/<name>_results.csv (long format) and <out>/raw/<name>_geometry.csv."""
import os, sys, time, warnings
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from qml_exact import kernels, geometry, data as qdata
from qml_exact.svm import RBF_GRID
warnings.filterwarnings("ignore")

DATA = "/orcd/pool/005/sebasmos/r2_datasets"
SEEDS = list(range(10))
NJ = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))


def prepare(F_tr, F_te, q):
    """StandardScaler -> PCA(q, full SVD, random_state 0) -> MinMax[-1,1]; all fitted on TRAIN ONLY."""
    sc = StandardScaler().fit(F_tr)
    a, b = sc.transform(F_tr), sc.transform(F_te)
    pca = PCA(n_components=q, svd_solver="full", random_state=0).fit(a)
    a, b = pca.transform(a), pca.transform(b)
    mm = MinMaxScaler(feature_range=(-1, 1)).fit(a)
    return mm.transform(a), mm.transform(b)


def metr(y, pred, dec):
    return dict(bal_acc=float(balanced_accuracy_score(y, pred)), f1_min=float(f1_score(y, pred, pos_label=1, zero_division=0)),
                auc=float(roc_auc_score(y, dec)), n_pred_pos=int(np.sum(pred == 1)))


def fit_row(clf, Xtr, ytr, Xte, yte):
    t0 = time.time(); clf.fit(Xtr, ytr)
    dec = clf.decision_function(Xte) if hasattr(clf, "decision_function") else clf.predict_proba(Xte)[:, 1]
    r = metr(yte, clf.predict(Xte), dec); r["fit_sec"] = round(time.time() - t0, 2)
    return r


def main(name):
    df = pd.read_parquet(os.path.join(DATA, name + ".parquet"))
    y_all = df["_y"].values.astype(int); X_all = df.drop(columns="_y").values.astype(float)
    nf = X_all.shape[1]
    qs = [min(8, nf)] + ([16] if nf >= 16 else [])
    os.makedirs(os.path.join(HERE, "raw"), exist_ok=True)
    fres, fgeo = os.path.join(HERE, "raw", name + "_results.csv"), os.path.join(HERE, "raw", name + "_geometry.csv")
    for f in (fres, fgeo):
        if os.path.exists(f): os.remove(f)
    for seed in SEEDS:
        t0 = time.time(); rows, grows = [], []
        Xtr0, ytr, _, _, Xte0, yte = qdata.split_like_qsvm(X_all, y_all, seed)
        ytr, yte = np.asarray(ytr), np.asarray(yte)
        imp = SimpleImputer(strategy="median").fit(Xtr0)
        Xtr, Xte = imp.transform(Xtr0), imp.transform(Xte0)
        base = dict(dataset=name, seed=seed, n_train=len(ytr), n_test=len(yte))
        cv5 = StratifiedKFold(5, shuffle=True, random_state=seed); cv3 = StratifiedKFold(3, shuffle=True, random_state=seed)
        # ceilings on original features
        gs = GridSearchCV(RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=seed, n_jobs=NJ),
                          {"max_depth": [None, 8], "min_samples_leaf": [1, 3]}, scoring="balanced_accuracy", cv=cv3, refit=True)
        rows.append({**base, "q": 0, "classifier": "rf_orig", **fit_row(gs, Xtr, ytr, Xte, yte), "hp": str(gs.best_params_)})
        gs = GridSearchCV(HistGradientBoostingClassifier(class_weight="balanced", random_state=seed),
                          {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [8, 31]}, scoring="balanced_accuracy", cv=cv3, refit=True)
        rows.append({**base, "q": 0, "classifier": "gb_orig", **fit_row(gs, Xtr, ytr, Xte, yte), "hp": str(gs.best_params_)})
        for q in qs:
            Ftr, Fte = prepare(Xtr, Xte, q)
            b = {**base, "q": q}
            rows.append({**b, "classifier": "linear_bal", **fit_row(SVC(kernel="linear", C=1.0, class_weight="balanced", random_state=seed), Ftr, ytr, Fte, yte)})
            rows.append({**b, "classifier": "rbf_bal", **fit_row(SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=seed), Ftr, ytr, Fte, yte)})
            gs = GridSearchCV(SVC(kernel="rbf", class_weight="balanced", random_state=seed), RBF_GRID, scoring="balanced_accuracy", cv=cv5, n_jobs=NJ, refit=True)
            rows.append({**b, "classifier": "rbf_cv", **fit_row(gs, Ftr, ytr, Fte, yte), "hp": str(gs.best_params_)})
            for beta, tag in [(1.0, "qsvm_b1"), (0.25, "qsvm_b0.25")]:
                tk = time.time(); Ktr, Kte = kernels.quantum_kernels(Ftr, Fte, beta=beta); tk = time.time() - tk
                svc = SVC(kernel="precomputed", C=1.0, class_weight="balanced", random_state=seed).fit(Ktr, ytr)
                r = metr(yte, svc.predict(Kte), svc.decision_function(Kte)); r["fit_sec"] = round(tk, 2)
                rows.append({**b, "classifier": tag, **r})
                if beta == 1.0:  # geometry at beta = 1
                    N = len(ytr); y_pm = (2 * ytr - 1).astype(float)
                    from sklearn.metrics.pairwise import rbf_kernel
                    gamma = kernels.gamma_scale(Ftr)
                    kern = {"quantum": Ktr, "rbf_scale": rbf_kernel(Ftr, gamma=gamma), "linear": Ftr @ Ftr.T}
                    eig = {k: geometry.eigh_trace_normalised(v) for k, v in kern.items()}
                    g = {**b, **geometry.geometry_block(eig, y_pm, 1e-2 * N, "")}
                    conc = geometry.concentration(Ktr)
                    g.update({"eff_rank_q": conc["eff_rank"], "offdiag_mean_q": conc["offdiag_mean"], "offdiag_sd_q": conc["offdiag_sd"],
                              "eff_rank_rbf": geometry.eff_rank(kern["rbf_scale"]), "rbf_gamma": gamma})
                    grows.append(g)
                del Ktr, Kte
        pd.DataFrame(rows).to_csv(fres, mode="a", header=not os.path.exists(fres), index=False)
        pd.DataFrame(grows).to_csv(fgeo, mode="a", header=not os.path.exists(fgeo), index=False)
        print(f"{name} seed {seed} done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    arg = sys.argv[1]
    ds = pd.read_csv(os.path.join(HERE, "datasets.csv"))
    main(ds["name"].iloc[int(arg)] if arg.isdigit() else arg)
