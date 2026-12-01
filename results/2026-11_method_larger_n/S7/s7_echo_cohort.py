"""S7 task C: build the MIMIC-IV-Echo cohort (study-level embeddings with the insurance label).  PhysioNet data: written only under
~/orcd/pool/s7_scale (never committed); only aggregate counts are printed.
Row = one echo study = mean of the clip embeddings (each clip embedding is already a mean over tokens).  Label = admission insurance of the
admission whose [admittime, dischtime] contains the study datetime (MIMIC date shifting is per patient, so the comparison is valid):
Private = 1, Medicare or Medicaid = 0, Other and studies outside any admission dropped (the same Private versus Medicaid/Medicare label as the CXR pool)."""
import glob, os, sys
import numpy as np, pandas as pd
B = "/orcd/pool/006/lceli_shared"
EMB = f"{B}/jepa-embeddings-mimiciv-echo/mimic-iv-echo-jepa-embeddings"
ADM = f"{B}/mimic-iv-clinical-dua/physionet.org/files/mimiciv/3.1/hosp/admissions.csv.gz"
OUT = os.path.expanduser("~/orcd/pool/s7_scale"); os.makedirs(OUT, exist_ok=True)
MODELS = sys.argv[1:] or ["vjepa2-vitl", "vjepa2.1-vitl-mimic-pt-100"]
adm = pd.read_csv(ADM, usecols=["subject_id", "admittime", "dischtime", "insurance"], parse_dates=["admittime", "dischtime"])
print("admissions", len(adm), adm.insurance.value_counts().to_dict(), flush=True)
for m in MODELS:
    Xs, meta = [], []
    for f in sorted(glob.glob(f"{EMB}/{m}/train-*.parquet")):
        df = pd.read_parquet(f, columns=["subject_id", "study_id", "study_datetime", "embedding"])
        E = np.stack(df.embedding.values).astype(np.float32)
        g = df.groupby("study_id", sort=True).indices
        for sid, ix in g.items():
            Xs.append(E[ix].mean(0)); meta.append((int(df.subject_id.values[ix[0]]), int(sid), df.study_datetime.values[ix[0]], len(ix)))
        print(m, os.path.basename(f), len(g), flush=True)
    X = np.stack(Xs); M = pd.DataFrame(meta, columns=["subject_id", "study_id", "study_datetime", "n_clips"]); M["study_datetime"] = pd.to_datetime(M.study_datetime)
    a2 = adm[adm.insurance.isin(["Private", "Medicare", "Medicaid"])]
    mg = M.reset_index().merge(a2, on="subject_id", how="inner")
    inside = (mg.study_datetime >= mg.admittime) & (mg.study_datetime <= mg.dischtime)
    dist = np.where(inside, 0.0, np.minimum((mg.admittime - mg.study_datetime).abs().dt.total_seconds(), (mg.dischtime - mg.study_datetime).abs().dt.total_seconds()))
    mg = mg.assign(dist=dist, inside=inside).sort_values(["index", "dist"]).drop_duplicates("index")      # admission containing the study, else the nearest in time
    ix = mg["index"].values; y = (mg.insurance.values == "Private").astype(int)
    pat = pd.read_csv(f"{B}/mimic-iv-clinical-dua/physionet.org/files/mimiciv/3.1/hosp/patients.csv.gz", usecols=["subject_id", "gender"]).set_index("subject_id")
    g = (pat.gender.reindex(mg.subject_id.values).values == "F").astype(int)
    sub = mg.subject_id.values
    print(f"{m}: studies {len(M)} patients {M.subject_id.nunique()} | with a Private/Medicare/Medicaid admission: studies {len(ix)} patients {len(set(sub))} "
          f"(inside an admission window {int(mg.inside.sum())}) | Private fraction {y.mean():.3f} | female fraction {g.mean():.3f} | studies per patient {len(sub)/len(set(sub)):.2f} | dim {X.shape[1]}", flush=True)
    np.savez(f"{OUT}/echo_{m}.npz", X=X[ix], ins=y, gender=g, inside=mg.inside.values.astype(int), subject=sub, study=mg.study_id.values)
