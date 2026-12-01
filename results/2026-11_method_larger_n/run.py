#!/usr/bin/env python
"""N5 (Table 14): does the quantum-vs-classical picture change at 10x the data?  See README.md for the design.

  python run.py --label pe --encoder rad-dino --q 8 --workers 8 [--Ns 2000,5000,10000,20000] [--draws 5] [--out parts]
  python run.py --index 0-7 ...                  (task = label x encoder x q, see TASKS)
  python run.py --aggregate                      (parts/*.csv -> all_results.csv, comparison.csv, summary.md)
Embeddings and the cohort stay on ORCD; this script writes aggregates only (no id is printed or saved).
Resumable: a (N, draw) whose rows are already in the part file is skipped.
"""
import argparse, glob, os, sys, time
import numpy as np, pandas as pd
from scipy import stats as sps
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from qml_exact import data, kernels, stats, svm  # noqa: E402
from qve.process import data_prepare_cv  # noqa: E402

WORK = os.path.expanduser("~/orcd/pool/n5_larger_n")
LABELS = {"pe": "Pleural Effusion", "sd": "Support Devices"}
ENCODERS = ["rad-dino", "medsiglip"]
QS = [8, 16]
TASKS = [(l, e, q) for l in LABELS for e in ENCODERS for q in QS]
MODELS = ["qsvm_b1", "qsvm_b0.25", "linear", "rbf", "rbf_cv", "logreg"]
CV_MAX_N = 10000


def load_cohort(encoder):
    co = pd.read_parquet(f"{WORK}/cohort.parquet")
    parts = []
    for k in sorted(co["shard"].unique()):
        e = pd.read_parquet(f"{WORK}/embeddings/{encoder}/shard_{k}.parquet")
        parts.append(e)
    e = pd.concat(parts, ignore_index=True)
    assert (e["dicom_id"].astype(str).values == co["dicom_id"].astype(str).values).all(), "embedding order != cohort order"
    X = np.stack(e["embedding"].values).astype(np.float64)
    return X, co["pe"].values.astype(int), co["sd"].values.astype(int)


def metrics(y, pred, dec):
    f1 = float(f1_score(y, pred, zero_division=0))
    return {"f1": f1, "auc": float(roc_auc_score(y, dec)), "acc": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)), "recall": float(recall_score(y, pred, zero_division=0)),
            "n_pred_pos": int(np.sum(pred == 1)), "collapse": int(np.sum(pred == 1) == 0 or f1 == 0.0)}


def fit_pre(Ktr, ytr, Kte, yte, seed):
    t = time.time()
    clf = SVC(kernel="precomputed", C=1.0, class_weight="balanced", random_state=seed)
    clf.fit(Ktr, ytr)
    fit = time.time() - t
    r = metrics(yte, clf.predict(Kte), clf.decision_function(Kte))
    r.update(fit_sec=round(fit, 2), n_sv=int(clf.n_support_.sum()))
    return r


def fit_feat(kernel, Ftr, ytr, Fte, yte, seed):
    t = time.time()
    clf = SVC(kernel=kernel, C=1.0, gamma="scale", class_weight="balanced", random_state=seed, cache_size=2000)
    clf.fit(Ftr, ytr)
    fit = time.time() - t
    r = metrics(yte, clf.predict(Fte), clf.decision_function(Fte))
    r.update(fit_sec=round(fit, 2), n_sv=int(clf.n_support_.sum()))
    return r


def fit_logreg(Ftr, ytr, Fte, yte, seed):
    from sklearn.linear_model import LogisticRegression
    t = time.time()
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=seed)
    clf.fit(Ftr, ytr)
    fit = time.time() - t
    r = metrics(yte, clf.predict(Fte), clf.decision_function(Fte))
    r.update(fit_sec=round(fit, 2), n_sv=0)
    return r


def fit_rbf_cv(Ftr, ytr, Fte, yte, seed, workers):
    t = time.time()
    gs = GridSearchCV(SVC(kernel="rbf", class_weight="balanced", random_state=seed, cache_size=1000), svm.RBF_GRID, scoring="f1",
                      cv=StratifiedKFold(5, shuffle=True, random_state=seed), n_jobs=workers, refit=True)
    gs.fit(Ftr, ytr)
    fit = time.time() - t
    b = gs.best_estimator_
    r = metrics(yte, b.predict(Fte), b.decision_function(Fte))
    r.update(fit_sec=round(fit, 2), n_sv=int(b.n_support_.sum()), best_C=gs.best_params_["C"], best_gamma=str(gs.best_params_["gamma"]))
    return r


def run(label, encoder, q, Ns, draws, workers, out_dir, models_skip=()):
    os.makedirs(out_dir, exist_ok=True)
    fn = f"{out_dir}/{label}_{encoder}_q{q}.csv"
    rows = pd.read_csv(fn).to_dict("records") if os.path.exists(fn) else []
    done = {(r["N"], r["draw"]) for r in rows if r["model"] == "logreg"}               # a draw is complete only once logreg is in (added after the first 5-draw run)
    rows = [r for r in rows if (r["N"], r["draw"]) in done]                           # incomplete draws are recomputed from scratch (deterministic)
    X_all, pe, sd = load_cohort(encoder)
    y_all = {"pe": pe, "sd": sd}[label]
    print(f"[{label} {encoder} q={q}] cohort {X_all.shape} prevalence {y_all.mean():.4f}", flush=True)
    for N in Ns:
        for d in range(draws):
            if (N, d) in done:
                continue
            t0 = time.time()
            idx = np.random.RandomState(100 + d).permutation(len(y_all))[:N]       # same rows for all labels, encoders, q
            X, y = X_all[idx], y_all[idx]
            Xtr, ytr, _, _, Xte, yte = data.split_like_qsvm(X, y, d)                  # 80/10/10 stratified, validation part unused
            ytr, yte = np.asarray(ytr), np.asarray(yte)
            tp = time.time()
            Ftr, Fte = data_prepare_cv(q, Xtr, Xte, fix_leakage=True, pi_angles=False)   # scaler + PCA + MinMax[-1,1] on TRAIN only
            Ftr, Fte = np.asarray(Ftr, np.float64), np.asarray(Fte, np.float64)
            t_prep = time.time() - tp
            base = dict(label=label, encoder=encoder, q=q, N=N, draw=d, N_train=len(ytr), N_test=len(yte),
                        pos_train=int(ytr.sum()), pos_test=int(yte.sum()), prep_sec=round(t_prep, 1))
            out = []
            for bname, beta in [("qsvm_b1", 1.0), ("qsvm_b0.25", 0.25)]:
                tk = time.time()
                Ktr = kernels.mps_kernel(beta * Ftr, beta * Ftr, workers=workers, round8=False)
                np.fill_diagonal(Ktr, 1.0)
                Kte = kernels.mps_kernel(beta * Fte, beta * Ftr, workers=workers, round8=True)
                t_k = time.time() - tk
                r = fit_pre(Ktr, ytr, Kte, yte, d)
                r.update(model=bname, kernel_sec=round(t_k, 1))
                out.append(r)
                del Ktr, Kte
                print(f"  N={N} d={d} {bname}: F1 {r['f1']:.3f} AUC {r['auc']:.3f} kernel {t_k:.0f}s fit {r['fit_sec']:.0f}s", flush=True)
            for name, fnc in [("linear", lambda: fit_feat("linear", Ftr, ytr, Fte, yte, d)),
                              ("rbf", lambda: fit_feat("rbf", Ftr, ytr, Fte, yte, d)),
                              ("logreg", lambda: fit_logreg(Ftr, ytr, Fte, yte, d))]:
                r = fnc(); r.update(model=name, kernel_sec=0.0); out.append(r)
                print(f"  N={N} d={d} {name}: F1 {r['f1']:.3f} AUC {r['auc']:.3f} fit {r['fit_sec']:.0f}s", flush=True)
            if N <= CV_MAX_N:
                r = fit_rbf_cv(Ftr, ytr, Fte, yte, d, workers); r.update(model="rbf_cv", kernel_sec=0.0); out.append(r)
                print(f"  N={N} d={d} rbf_cv: F1 {r['f1']:.3f} AUC {r['auc']:.3f} grid {r['fit_sec']:.0f}s", flush=True)
            for r in out:
                rows.append({**base, **r})
            pd.DataFrame(rows).to_csv(fn, index=False)                                 # checkpoint
            print(f"  N={N} draw {d} done in {time.time() - t0:.0f}s", flush=True)
    print(f"wrote {fn} ({len(rows)} rows)", flush=True)


def aggregate(out_dir, here):
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{out_dir}/*.csv"))], ignore_index=True)
    df.to_csv(f"{here}/all_results.csv", index=False)
    keys = ["label", "encoder", "q", "N"]
    piv = {m: df[df.model == m].pivot_table(index=keys + ["draw"], values=["f1", "auc", "fit_sec"], aggfunc="first") for m in MODELS if (df.model == m).any()}
    rows = []
    for k, g in df.groupby(keys):
        row = dict(zip(keys, k))
        row["n_draws"] = int(g.draw.nunique()); row["N_train"] = int(g.N_train.iloc[0]); row["pos_rate_test"] = float((g.pos_test / g.N_test).mean())
        for m in MODELS:
            s = g[g.model == m].sort_values("draw")
            if len(s):
                row[f"{m}_f1"], row[f"{m}_f1_sd"] = s.f1.mean(), s.f1.std(ddof=1)
                row[f"{m}_auc"], row[f"{m}_auc_sd"] = s.auc.mean(), s.auc.std(ddof=1)
                row[f"{m}_fit_sec"] = s.fit_sec.mean()
                row[f"{m}_collapse"] = int(s.collapse.sum())
        for a in ["qsvm_b1", "qsvm_b0.25"]:
            for b in ["rbf", "linear", "rbf_cv", "logreg"]:
                sa, sb = g[g.model == a].sort_values("draw"), g[g.model == b].sort_values("draw")
                if len(sa) and len(sb) and len(sa) == len(sb):
                    for metric in ["f1", "auc"]:
                        ps = stats.paired_summary(sa[metric].values, sb[metric].values)
                        row[f"gap_{a}_minus_{b}_{metric}"] = ps["delta_mean"]
                        row[f"gap_{a}_minus_{b}_{metric}_ci_low"] = ps["ci_low_95"]
                        row[f"gap_{a}_minus_{b}_{metric}_ci_high"] = ps["ci_high_95"]
                        row[f"gap_{a}_minus_{b}_{metric}_wtl"] = f"{ps['wins']}/{ps['ties']}/{ps['losses']}"
                        row[f"gap_{a}_minus_{b}_{metric}_p_signflip2"] = ps["p_signflip_two_sided"]
        rows.append(row)
    comp = pd.DataFrame(rows)
    comp.to_csv(f"{here}/comparison.csv", index=False)
    # trend of the gap with N: OLS of the per-draw gap on log N (all draws), plus slope of the per-N mean gap
    tr = []
    for (lab, enc, q), g in df.groupby(["label", "encoder", "q"]):
        for a in ["qsvm_b1", "qsvm_b0.25"]:
            for b in ["rbf", "linear", "rbf_cv", "logreg"]:
                for metric in ["f1", "auc"]:
                    A = g[g.model == a].set_index(["N", "draw"])[metric]; B = g[g.model == b].set_index(["N", "draw"])[metric]
                    gap = (A - B).dropna()
                    if gap.index.get_level_values(0).nunique() < 3:
                        continue
                    ln = np.log(gap.index.get_level_values(0).values.astype(float))
                    lr = sps.linregress(ln, gap.values)
                    mean_gap = gap.groupby(level=0).mean()
                    lr2 = sps.linregress(np.log(mean_gap.index.values.astype(float)), mean_gap.values)
                    tr.append(dict(label=lab, encoder=enc, q=q, model_a=a, model_b=b, metric=metric, n_N=int(mean_gap.size),
                                   slope_per_ln_N=lr.slope, slope_se=lr.stderr, slope_p=lr.pvalue, slope_per_doubling=lr.slope * np.log(2),
                                   slope_of_mean_gap=lr2.slope, gap_smallest_N=mean_gap.iloc[0], gap_largest_N=mean_gap.iloc[-1]))
    pd.DataFrame(tr).to_csv(f"{here}/gap_trend.csv", index=False)
    print(f"all_results {len(df)} rows; comparison {len(comp)} rows; gap_trend {len(tr)} rows", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", choices=sorted(LABELS)); ap.add_argument("--encoder", choices=ENCODERS); ap.add_argument("--q", type=int)
    ap.add_argument("--index", type=int); ap.add_argument("--Ns", default="2000,5000,10000,20000"); ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--out", default=f"{WORK}/parts"); ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.out, HERE)
    else:
        if a.index is not None:
            a.label, a.encoder, a.q = TASKS[a.index]
        run(a.label, a.encoder, a.q, [int(x) for x in a.Ns.split(",")], a.draws, a.workers, a.out)
