"""P2, amendment A1 (15 Nov 2026, post hoc, after the gate was read): diagnostic for check 1 on equal inputs. No threshold, no change of the
gate decision. Reads training and validation studies only; same folds, seed and bootstrap as p2_gate.py. Writes gate_diagnostic.csv.

    /orcd/pool/005/sebasmos/envs/qml-embed/bin/python p2_diag.py
"""
import os, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import p2_lib as L

warnings.filterwarnings("ignore", category=ConvergenceWarning)
co = np.load(f"{L.PRIV}/cohort.npz"); ft = np.load(f"{L.PRIV}/feats.npz")
keep = (co["split"] < 2) & co["ok"]; split = co["split"][keep]; fold = co["fold"][keep]; subj = co["subject"][keep]
F = {k: ft[k][keep] for k in ("mean_all", "pca64_mean")}


def cv(make, grid, X, y, m):
    tr = m & (split == 0); va = m & (split == 1); inner = []
    for g in grid:
        a = []
        for k in range(3):
            i0 = tr & (fold != k); i1 = tr & (fold == k); a.append(roc_auc_score(y[i1], make(g).fit(X[i0], y[i0]).predict_proba(X[i1])[:, 1]))
        inner.append(np.mean(a))
    b = int(np.argmax(inner)); sc = make(grid[b]).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    return dict(val=float(roc_auc_score(y[va], sc)), inner=float(inner[b]), config=str(grid[b]), edge=int(b in (0, len(grid) - 1)), scores=sc)


def boot(y, a, b, sj, n=2000):
    r = np.random.RandomState(L.SEED); u = np.unique(sj); rows = [np.where(sj == p)[0] for p in u]; out = []
    for _ in range(n):
        ix = np.concatenate([rows[i] for i in r.randint(0, len(u), len(u))])
        if len(np.unique(y[ix])) < 2: continue
        out.append(roc_auc_score(y[ix], a[ix]) - roc_auc_score(y[ix], b[ix]))
    return float(np.percentile(out, 5)), float(np.percentile(out, 95))


def logreg(C): return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))
def gbdt(g): return HistGradientBoostingClassifier(max_iter=200, learning_rate=g[0], max_leaf_nodes=g[1], l2_regularization=1.0, class_weight="balanced", random_state=0)
def mlp(g): return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=g[0], alpha=g[1], max_iter=300, random_state=0))


GG = [(lr, lf) for lr in (0.03, 0.1) for lf in (7, 15)]; MG = [(hh, al) for hh in ((64,), (128, 64)) for al in (1e-3, 1e-1, 1.0, 10.0)]
rows = []
for t in L.TARGETS:
    y = co[t][keep]; m = y >= 0; va = m & (split == 1); yv = y[va]; sj = subj[va]
    R = dict(lin_pooled_1024=cv(logreg, L.C_LIN, F["mean_all"], y, m), lin_pooled_pca64=cv(logreg, L.C_LIN, F["pca64_mean"], y, m),
             gbdt_pooled_1024=cv(gbdt, GG, F["mean_all"], y, m), mlp_pooled_1024=cv(mlp, MG, F["mean_all"], y, m),
             gbdt_pooled_pca64=cv(gbdt, GG, F["pca64_mean"], y, m), mlp_pooled_pca64=cv(mlp, MG, F["pca64_mean"], y, m))
    for a, b in [("gbdt_pooled_1024", "lin_pooled_1024"), ("mlp_pooled_1024", "lin_pooled_1024"), ("gbdt_pooled_pca64", "lin_pooled_pca64"),
                 ("mlp_pooled_pca64", "lin_pooled_pca64"), ("lin_pooled_pca64", "lin_pooled_1024")]:
        lo, hi = boot(yv, R[a]["scores"], R[b]["scores"], sj)
        rows.append(dict(target=t, model=a, reference=b, auc_model=R[a]["val"], auc_reference=R[b]["val"], difference=R[a]["val"] - R[b]["val"], lo90=lo, hi90=hi,
                         config_model=R[a]["config"], model_on_grid_edge=R[a]["edge"], config_reference=R[b]["config"], reference_on_grid_edge=R[b]["edge"]))
    print(t, {k: round(v["val"], 4) for k, v in R.items()}, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(L.HERE, "gate_diagnostic.csv"), index=False, float_format="%.6g")
