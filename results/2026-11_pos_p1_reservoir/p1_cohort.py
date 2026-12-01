"""P1 cohort (RUNBOOK.md): MIMIC-IV-Echo studies taken during a hospital admission, diagnosis labels of that admission, pinned patient split,
clip list for the frame-level extraction and the clip-level sequences. PhysioNet data: every per-row file goes to PRIV; this script prints
and writes aggregate counts only (cohort_counts.csv).

    /orcd/pool/005/sebasmos/envs/qml-embed/bin/python p1_cohort.py
"""
import glob, os
import numpy as np, pandas as pd
import p1_lib as L

os.makedirs(L.PRIV, exist_ok=True)
fs = sorted(glob.glob(L.EMB + "/train-*.parquet"))
df = pd.concat([pd.read_parquet(f, columns=["subject_id", "study_id", "dicom_id", "file_path", "acquisition_datetime", "study_datetime"]).assign(shard=i)
                for i, f in enumerate(fs)], ignore_index=True)
df["row"] = df.groupby("shard").cumcount()
n_all = dict(clips=len(df), studies=df.study_id.nunique(), patients=df.subject_id.nunique())
st = df.drop_duplicates("study_id")[["subject_id", "study_id", "study_datetime"]].copy(); st["study_datetime"] = pd.to_datetime(st.study_datetime)
adm = pd.read_csv(f"{L.HOSP}/admissions.csv.gz", usecols=["subject_id", "hadm_id", "admittime", "dischtime"], parse_dates=["admittime", "dischtime"])
mg = st.merge(adm, on="subject_id")
mg = mg[(mg.study_datetime >= mg.admittime) & (mg.study_datetime <= mg.dischtime)].sort_values(["study_id", "admittime"]).drop_duplicates("study_id")
dx = pd.read_csv(f"{L.HOSP}/diagnoses_icd.csv.gz", dtype=str); dx = dx[dx.hadm_id.isin(set(mg.hadm_id.astype(str)))]


def has(p9, p10):
    m = ((dx.icd_version == "9") & dx.icd_code.str.startswith(tuple(p9))) | ((dx.icd_version == "10") & dx.icd_code.str.startswith(tuple(p10)))
    return set(dx.hadm_id[m].astype(int))


sysf = has(["4282", "4284"], ["I502", "I504"]); diaf = has(["4283"], ["I503"]); anyf = has(["428"], ["I50"]); af = has(["4273"], ["I48"])
h = mg.hadm_id
mg["hf_any"] = h.isin(anyf).astype(int); mg["af"] = h.isin(af).astype(int)
mg["hf_sub"] = np.where(h.isin(sysf), 1, np.where(h.isin(diaf), 0, -1))      # 1 systolic or combined, 0 diastolic only, -1 not in this task
mg = mg.sort_values("study_id").reset_index(drop=True)

# pinned patient split: 20 percent of patients test, 25 percent of the rest validation, stratified by hf_any of the first study
pat = mg.sort_values(["subject_id", "study_datetime"]).drop_duplicates("subject_id")[["subject_id", "hf_any"]]
rs = np.random.RandomState(L.SEED); split = {}
for v in (0, 1):
    p = pat.subject_id.values[pat.hf_any.values == v].copy(); rs.shuffle(p)
    nt = int(round(L.TEST_FRAC * len(p))); nv = int(round(L.VAL_FRAC * (len(p) - nt)))
    for s in p[:nt]: split[s] = 2
    for s in p[nt:nt + nv]: split[s] = 1
    for s in p[nt + nv:]: split[s] = 0
mg["split"] = mg.subject_id.map(split).astype(int)

# clips of the cohort in acquisition order
c = df[df.study_id.isin(set(mg.study_id))].sort_values(["study_id", "acquisition_datetime", "dicom_id"]).reset_index(drop=True)
c["k"] = c.groupby("study_id").cumcount(); c["n"] = c.groupby("study_id").k.transform("size")


def pick(g, K):
    n = len(g)
    ix = np.arange(n) if n <= K else np.unique(np.round(np.linspace(0, n - 1, K)).astype(int))
    return g.iloc[ix]


r2 = pd.concat([pick(g, L.K_CLIPS) for _, g in c.groupby("study_id", sort=True)], ignore_index=True)
r2["path"] = [f"{L.MP4}/{p[:3]}/{p}" for p in r2.file_path]
ex = np.array([os.path.exists(p) for p in r2.path])
r2[["study_id", "shard", "row", "path"]].to_parquet(f"{L.PRIV}/clips_r2.parquet", index=False)

# R1: the stored clip vectors of a study in acquisition order, T_R1 evenly spaced clips; and the stored mean over all clips of the study
E = {}
for i, f in enumerate(fs):
    e = pd.read_parquet(f, columns=["embedding"]).embedding.values
    E[i] = np.stack(e).astype(np.float32)
sid = mg.study_id.values; pos = {s: i for i, s in enumerate(sid)}
mean_all = np.zeros((len(sid), 1024), np.float32); seq = np.zeros((len(sid), L.T_R1, 1024), np.float16); ok1 = np.zeros(len(sid), bool)
for s, g in c.groupby("study_id", sort=True):
    X = np.stack([E[a][b] for a, b in zip(g["shard"].values, g["row"].values)])
    mean_all[pos[s]] = X.mean(0)
    if len(g) >= L.T_R1:
        ix = np.round(np.linspace(0, len(g) - 1, L.T_R1)).astype(int); seq[pos[s]] = X[ix]; ok1[pos[s]] = True
np.savez(f"{L.PRIV}/cohort.npz", study=sid, subject=mg.subject_id.values, split=mg.split.values, hf_sub=mg.hf_sub.values, af=mg.af.values, hf_any=mg.hf_any.values,
         mean_all=mean_all, ok_r1=ok1)
np.save(f"{L.PRIV}/seq_r1.npy", seq)

rows = [dict(item="source", **n_all, note="all clips with a stored embedding")]
for name, m in [("cohort (study inside an admission)", np.ones(len(mg), bool)), ("train", mg.split.values == 0), ("validation", mg.split.values == 1),
                ("test (not read by the gate)", mg.split.values == 2)]:
    d = mg[m]
    rows.append(dict(item=name, clips=int(c.study_id.isin(set(d.study_id)).sum()), studies=len(d), patients=d.subject_id.nunique(),
                     note=f"hf_any {int(d.hf_any.sum())}; af {int(d.af.sum())}; hf_sub systolic {int((d.hf_sub == 1).sum())}, diastolic only {int((d.hf_sub == 0).sum())}"))
rows.append(dict(item="R2 clip list", clips=len(r2), studies=r2.study_id.nunique(), patients=np.nan, note=f"video file found for {int(ex.sum())} of {len(r2)} clips"))
rows.append(dict(item="R1 sequences", clips=int(ok1.sum()) * L.T_R1, studies=int(ok1.sum()), patients=np.nan, note=f"studies with at least {L.T_R1} clips"))
T = pd.DataFrame(rows); T.to_csv(os.path.join(L.HERE, "cohort_counts.csv"), index=False); print(T.to_string())
