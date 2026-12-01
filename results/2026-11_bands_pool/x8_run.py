#!/usr/bin/env python
"""X8: Bands A and B on random training draws from the 36,837-row S5 pool, scored on the fixed 6,000-row test set.
Design, arms, seeds and the fixed decision rules: RUNBOOK_X8.md (committed before the first production job).

  python x8_run.py list                      prints the 64 array tasks
  python x8_run.py task --index I [--smoke]  runs array task I (5 draws of one encoder x q x preprocessing cell); resumable
  python x8_run.py one --enc E --q Q --prep P --draw D --out DIR   one draw into DIR (smoke and timing)
  python x8_run.py step0                     aggregate patient-overlap count between the test set and the seed files

Exact CPU kernel (qml_exact.kernels.quantum_kernels, the code behind the 2,370-row band tables), no GPU.
Per-row files (predictions, decision scores, subset masks) go to PRIV on the cluster and never to git (PhysioNet DUA).
Nothing per-row is printed."""
import argparse, glob, json, os, sys, time, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PRIV = "/orcd/pool/005/sebasmos/x8_bands_pool"
S5W = "/orcd/pool/005/sebasmos/s5_scale"
BASE = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"
META = "/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-metadata.csv.gz"

ENCS = ["rad-dino", "medsiglip"]            # pool_<enc>.npz of S5; medsiglip = medsiglip-448-embeddings-v2
QS = [4, 8, 12, 16]
PREPS = ["trainfit", "paper"]               # MinMax fitted on train only (primary) or on train + test (the 2,370-row protocol)
N_DRAWS, N_TRAIN, DRAW_SEED0, BLOCK = 20, 1896, 8000, 5
MODELS = ["qsvm_unbal", "qsvm_bal", "svm_linear_unbal", "svm_linear_bal", "svm_rbf_unbal", "svm_rbf_bal"]


def tasks():
    """64 array tasks: encoder x q x preprocessing x block of 5 draws."""
    return [(e, q, p, b) for e in ENCS for q in QS for p in PREPS for b in range(N_DRAWS // BLOCK)]


def tid(enc, q, prep, d):
    return f"{enc}_q{q}_{prep}_d{d:02d}"


def _prep_fn():
    spec = importlib.util.spec_from_file_location("qve_process_x8", os.path.join(REPO, "qve", "process.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.data_prepare_cv


def load_pool(enc):
    p = np.load(f"{S5W}/pool_{enc}.npz"); s = np.load(f"{S5W}/split.npz")
    return p["X"].astype(np.float64), p["y"].astype(int), s["train_pool"], s["test"]


def draw_rows(trp, d):
    """Draw d: the first 1,896 rows of a seeded permutation of the 36,837 training-pool rows (same rows for both encoders and all q)."""
    return np.sort(np.random.RandomState(DRAW_SEED0 + d).permutation(trp)[:N_TRAIN])


def run_draw(enc, q, prep, d, out_dir, pool=None):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.svm import SVC
    sys.path.insert(0, REPO)
    from qml_exact import kernels
    name = tid(enc, q, prep, d)
    f_sc, f_js = os.path.join(out_dir, "scores", name + ".npz"), os.path.join(out_dir, "parts", name + ".json")
    if os.path.exists(f_sc) and os.path.exists(f_js):
        print(f"{name}: done, skipped", flush=True); return
    os.makedirs(os.path.dirname(f_sc), exist_ok=True); os.makedirs(os.path.dirname(f_js), exist_ok=True)
    t0 = time.time()
    X, y, trp, te = pool if pool is not None else load_pool(enc)
    tr = draw_rows(trp, d)
    assert len(np.intersect1d(tr, te)) == 0 and len(te) == 6000 and len(tr) == N_TRAIN
    Ftr, Fte = _prep_fn()(q, X[tr], X[te], fix_leakage=(prep == "trainfit"), pi_angles=False)
    Ftr, Fte = np.asarray(Ftr, np.float64), np.asarray(Fte, np.float64)
    ytr, yte = y[tr], y[te]
    t1 = time.time()
    Kq_tr, Kq_te = kernels.quantum_kernels(Ftr, Fte, beta=1.0)       # raw fidelity, 8 dp, unit diagonal on train; test block raw
    k_sec = time.time() - t1
    n = Kq_tr.shape[0]
    common = dict(encoder=enc, q=q, prep=prep, draw=d, n_train=int(len(tr)), n_test=int(len(te)), train_pos=int(ytr.sum()), test_pos=int(yte.sum()),
                  kernel_sec=round(k_sec, 1), kq_offdiag_mean_train=float((Kq_tr.sum() - np.trace(Kq_tr)) / (n * (n - 1))), kq_mean_test=float(Kq_te.mean()),
                  share_test_angles_outside_unit=float((np.abs(Fte) > 1 + 1e-12).mean()), gamma_scale=float(kernels.gamma_scale(Ftr)))
    spec = {"qsvm_unbal": (SVC(kernel="precomputed", C=1.0), True),
            "qsvm_bal": (SVC(kernel="precomputed", C=1.0, class_weight="balanced"), True),
            "svm_linear_unbal": (SVC(kernel="linear", C=1.0, random_state=d), False),
            "svm_linear_bal": (SVC(kernel="linear", C=1.0, class_weight="balanced", random_state=d), False),
            "svm_rbf_unbal": (SVC(kernel="rbf", C=1.0, gamma="scale", random_state=d), False),
            "svm_rbf_bal": (SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=d), False)}
    rows, P, S = [], np.zeros((len(MODELS), len(te)), np.uint8), np.zeros((len(MODELS), len(te)), np.float32)
    for i, m in enumerate(MODELS):
        clf, isq = spec[m]
        A, Bm = (Kq_tr, Kq_te) if isq else (Ftr, Fte)
        t2 = time.time(); clf.fit(A, ytr); fit_sec = time.time() - t2
        pred, dec, pred_tr = clf.predict(Bm), clf.decision_function(Bm), clf.predict(A)
        P[i], S[i] = pred, dec
        f1 = float(f1_score(yte, pred, pos_label=1, zero_division=0))
        rows.append({**common, "classifier": m, "test_f1": f1,
                     "test_precision": float(precision_score(yte, pred, pos_label=1, zero_division=0)),
                     "test_recall": float(recall_score(yte, pred, pos_label=1, zero_division=0)),
                     "test_accuracy": float(accuracy_score(yte, pred)), "test_auc": float(roc_auc_score(yte, dec)),
                     "n_pred_pos": int(pred.sum()), "collapse": int(pred.sum() == 0 or f1 == 0.0), "n_sv": int(clf.n_support_.sum()),
                     "train_f1": float(f1_score(ytr, pred_tr, pos_label=1, zero_division=0)), "fit_sec": round(fit_sec, 2)})
    tmp = f_sc[:-4] + f".tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, pred=P, dec=S, models=np.array(MODELS)); os.replace(tmp, f_sc)       # per-row, cluster only
    tmpj = f_js + f".tmp{os.getpid()}"
    json.dump(rows, open(tmpj, "w")); os.replace(tmpj, f_js)                                       # per-draw aggregates
    print(f"{name}: " + " ".join(f"{r['classifier']}={r['test_f1']:.3f}" for r in rows) + f" | kernel {k_sec:.0f}s total {time.time() - t0:.0f}s", flush=True)


def step0():
    """Aggregate count: test patients of the fixed 6,000-row test set that also appear in the stored seed files 0 to 19.
    Writes step0_patient_overlap.json (counts only) here and the per-row masks to PRIV/test_subsets.npz (cluster only)."""
    import pandas as pd
    folders = {"rad-dino": ("rad-dino-embeddings", ""), "medsiglip-v2": ("medsiglip-448-embeddings-v2", ""), "vit-b32-timm": ("vit-base-patch32-224-embeddings", "cls_embedding")}
    meta = pd.read_csv(META, usecols=["dicom_id", "subject_id"]).drop_duplicates("dicom_id").set_index("dicom_id")
    p = np.load(f"{S5W}/pool_rad-dino.npz"); s = np.load(f"{S5W}/split.npz")
    assert (p["dicom_id"] == np.load(f"{S5W}/pool_medsiglip.npz")["dicom_id"]).all()
    sub = meta.loc[p["dicom_id"], "subject_id"].values; y = p["y"].astype(int)
    te, trp = s["test"], s["train_pool"]; ste, yte = sub[te], y[te]
    out = dict(test_rows=int(len(te)), test_patients=int(len(np.unique(ste))), test_pos=int(yte.sum()), train_pool_rows=int(len(trp)),
               train_pool_patients=int(len(np.unique(sub[trp]))), test_train_pool_shared_patients=int(len(np.intersect1d(ste, sub[trp]))))
    sets, mism = {}, 0
    for enc, (folder, filt) in folders.items():
        for typ in ("type9", "type5", "type11"):
            for seed in range(20):
                fs = [f for f in sorted(glob.glob(f"{BASE}/{folder}/20-seeds/seed_{seed}/data_{typ}_*.parquet")) if filt in os.path.basename(f)]
                assert len(fs) == 1, (enc, typ, seed, len(fs))
                df = pd.read_parquet(fs[0], columns=["dicom_id", "subject_id"])
                via_meta = meta["subject_id"].reindex(df.dicom_id.values).values
                mism += int((via_meta != df.subject_id.values).sum())
                sets[(enc, typ, seed)] = np.unique(df.subject_id.values)
    out["seed_file_subject_id_disagreeing_with_metadata_rows"] = mism

    def uni(encs, typs, seeds):
        return np.unique(np.concatenate([sets[(e, t, sd)] for e in encs for t in typs for sd in seeds]))
    E3, E2 = list(folders), ["rad-dino", "medsiglip-v2"]
    defs = {"type9_seeds0to19_three_band_encoders": (E3, ["type9"], range(20)),
            "type9_seeds0to9_three_band_encoders": (E3, ["type9"], range(10)),
            "type9_seeds10to19_three_band_encoders": (E3, ["type9"], range(10, 20)),
            "type9_seeds0to19_rad-dino": (["rad-dino"], ["type9"], range(20)),
            "type9_seeds0to19_medsiglip-v2": (["medsiglip-v2"], ["type9"], range(20)),
            "type9_seeds0to19_vit-b32-timm": (["vit-b32-timm"], ["type9"], range(20)),
            "all_types_5_9_11_seeds0to19_three_encoders": (E3, ["type9", "type5", "type11"], range(20))}
    masks = {}
    for k, (encs, typs, seeds) in defs.items():
        u = uni(encs, typs, seeds); m = np.isin(ste, u); masks[k] = m
        out[k] = dict(distinct_patients_in_these_seed_files=int(len(u)), test_patients_also_in_seed_files=int(m.sum()), test_patients_absent=int((~m).sum()),
                      absent_pos=int(yte[~m].sum()), absent_prevalence=float(yte[~m].mean()) if (~m).any() else None,
                      present_prevalence=float(yte[m].mean()) if m.any() else None, train_pool_rows_also_in_seed_files=int(np.isin(sub[trp], u).sum()))
    out["test_prevalence"] = float(yte.mean())
    os.makedirs(PRIV, exist_ok=True)
    np.savez(f"{PRIV}/test_subsets.npz", absent_type9=~masks["type9_seeds0to19_three_band_encoders"], absent_alltypes=~masks["all_types_5_9_11_seeds0to19_three_encoders"], y_test=yte)
    json.dump(out, open(os.path.join(HERE, "step0_patient_overlap.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "task", "one", "step0"])
    ap.add_argument("--index", type=int); ap.add_argument("--enc"); ap.add_argument("--q", type=int); ap.add_argument("--prep")
    ap.add_argument("--draw", type=int); ap.add_argument("--out", default=PRIV)
    a = ap.parse_args()
    if a.cmd == "list":
        for i, t in enumerate(tasks()):
            print(i, *t)
    elif a.cmd == "step0":
        step0()
    elif a.cmd == "one":
        run_draw(a.enc, a.q, a.prep, a.draw, a.out)
    else:
        enc, q, prep, b = tasks()[a.index]
        pool = load_pool(enc)
        for d in range(b * BLOCK, (b + 1) * BLOCK):
            run_draw(enc, q, prep, d, a.out, pool)
