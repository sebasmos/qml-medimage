"""P2 cohort and inputs (RUNBOOK.md). Same cohort, labels and pinned patient split as the P1 screen (studies inside an admission, diagnosis
codes of that admission, seed 20261115); here every stored clip vector of a study is kept as an unordered set.
PhysioNet data: every per-row file goes to PRIV; this script prints and writes aggregate counts only (cohort_counts.csv).

    /orcd/pool/005/sebasmos/envs/qml-embed/bin/python p2_cohort.py
"""
import glob, os
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import p2_lib as L

os.makedirs(L.PRIV, exist_ok=True)
fs = sorted(glob.glob(L.EMB + "/train-*.parquet"))
df = pd.concat([pd.read_parquet(f, columns=["subject_id", "study_id", "dicom_id", "acquisition_datetime", "study_datetime"]).assign(shard=i)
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
same = "not checked"
p1 = "/orcd/pool/005/sebasmos/p1_reservoir/cohort.npz"
if os.path.exists(p1):
    z = np.load(p1); same = str(bool(np.array_equal(z["study"], mg.study_id.values) and np.array_equal(z["split"], mg.split.values)))

# inner folds: 3 pinned patient folds inside the training patients (explicit assignment, no library splitter)
trp = np.sort(mg.subject_id[mg.split == 0].unique()); rs2 = np.random.RandomState(L.SEED + 1); pp = rs2.permutation(len(trp))
fold_of = {s: int(i % 3) for i, s in zip(np.argsort(pp), trp)}
mg["fold"] = [fold_of.get(s, -1) for s in mg.subject_id]

# every stored clip vector of the cohort
c = df[df.study_id.isin(set(mg.study_id))].sort_values(["study_id", "acquisition_datetime", "dicom_id"]).reset_index(drop=True)
pos = {s: i for i, s in enumerate(mg.study_id.values)}
c["si"] = c.study_id.map(pos).astype(int)
X = np.zeros((len(c), 1024), np.float32)
for i, f in enumerate(fs):
    e = np.stack(pd.read_parquet(f, columns=["embedding"]).embedding.values).astype(np.float32)
    m = (c["shard"].values == i); X[m] = e[c["row"].values[m]]; del e
si = c.si.values; S = len(mg); n_clips = np.bincount(si, minlength=S)
sp = mg.split.values; clip_tr = sp[si] == 0


def study_mean(M):
    out = np.zeros((S, M.shape[1]), np.float64); np.add.at(out, si, M); return (out / np.maximum(n_clips, 1)[:, None]).astype(np.float32)


mean_all = study_mean(X)
# label-free preprocessing fitted on the clips of the training studies
pca = PCA(n_components=64, svd_solver="randomized", random_state=L.SEED).fit(X[clip_tr])
Z = pca.transform(X).astype(np.float32); ev = pca.explained_variance_ratio_
sd = Z[clip_tr].std(0); Zs = Z / sd
del X

# full-data set features for the non-linearity check
pca64_mean = study_mean(Zs)
m2 = study_mean(Zs * Zs); std64 = np.sqrt(np.maximum(m2 - pca64_mean ** 2, 0))
mx = np.full((S, 64), -np.inf, np.float32); mn = np.full((S, 64), np.inf, np.float32)
np.maximum.at(mx, si, Zs); np.minimum.at(mn, si, Zs)
set_stats = np.hstack([pca64_mean, std64, mx, mn]).astype(np.float32)
rw = np.random.RandomState(L.SEED + 2); W = rw.normal(0, 1 / np.sqrt(32), (32, 1024)).astype(np.float32); b = rw.uniform(0, 2 * np.pi, 1024).astype(np.float32)
rff = np.zeros((S, 1024), np.float64)
for a in range(0, len(Zs), 20000):
    np.add.at(rff, si[a:a + 20000], np.sqrt(2 / 1024) * np.cos(Zs[a:a + 20000, :32] @ W + b))
rff_mean = (rff / np.maximum(n_clips, 1)[:, None]).astype(np.float32)

# pseudo-views: 4 global groups of clips (k-means on 16 components, fitted on training clips)
km = KMeans(n_clusters=L.V, n_init=10, random_state=L.SEED).fit(Z[clip_tr][:, :16])
lab = km.predict(Z[:, :16])
cnt = np.zeros((S, L.V)); np.add.at(cnt, (si, lab), 1)
pv16 = np.zeros((S, L.V, 16)); np.add.at(pv16, (si, lab), Z[:, :16]); miss = cnt == 0
pv16 = pv16 / np.maximum(cnt, 1)[:, :, None]
tr_s = sp == 0
for v in range(L.V):                                     # empty slot: training mean of that slot
    pv16[miss[:, v], v] = pv16[tr_s & ~miss[:, v], v].mean(0)
mu = pv16[tr_s].mean(0); sg = pv16[tr_s].std(0)
pv16s = (pv16 - mu) / sg                                 # standardised per slot and component
pv4 = pv16s[:, :, :L.BQ].astype(np.float32)
pv_concat = np.hstack([pv16s.reshape(S, -1), cnt / np.maximum(n_clips, 1)[:, None]]).astype(np.float32)

# unordered elements: 4 groups of the clips of each study (k-means on its own clips, 16 components); element order is arbitrary and shuffled
ok = n_clips >= L.MIN_CLIPS
u4 = np.zeros((S, L.V, L.BQ), np.float32); order = np.argsort(si, kind="stable"); starts = np.searchsorted(si[order], np.arange(S + 1))
ru = np.random.RandomState(L.SEED + 3); small = []
for s in range(S):
    if not ok[s]: continue
    Zi = Z[order[starts[s]:starts[s + 1]], :16]
    k = KMeans(n_clusters=L.V, n_init=4, random_state=L.SEED).fit(Zi)
    cen = k.cluster_centers_[ru.permutation(L.V), :L.BQ]; u4[s] = cen
    small.append(np.bincount(k.labels_, minlength=L.V).min())
mu_u = u4[tr_s & ok].reshape(-1, L.BQ).mean(0); sg_u = u4[tr_s & ok].reshape(-1, L.BQ).std(0)
u4 = ((u4 - mu_u) / sg_u).astype(np.float32)
pooled3 = study_mean(Zs[:, :L.BQ])

np.savez(f"{L.PRIV}/cohort.npz", study=mg.study_id.values, subject=mg.subject_id.values, split=sp, fold=mg.fold.values, ok=ok, n_clips=n_clips,
         hf_sub=mg.hf_sub.values, af=mg.af.values, hf_any=mg.hf_any.values)
np.savez(f"{L.PRIV}/feats.npz", mean_all=mean_all, pca64_mean=pca64_mean, set_stats=set_stats, rff_mean=rff_mean, pv_concat=pv_concat,
         pv4=pv4, u4=u4, pooled3=pooled3)

rows = [dict(item="source", clips=n_all["clips"], studies=n_all["studies"], patients=n_all["patients"], note="all clips with a stored embedding")]
for name, m in [("cohort (study inside an admission)", np.ones(S, bool)), ("train", sp == 0), ("validation", sp == 1), ("test (not read by the gate)", sp == 2)]:
    d = mg[m]
    rows.append(dict(item=name, clips=int(n_clips[m].sum()), studies=len(d), patients=d.subject_id.nunique(),
                     note=f"hf_any {int(d.hf_any.sum())}; af {int(d.af.sum())}; hf_sub systolic {int((d.hf_sub == 1).sum())}, diastolic only {int((d.hf_sub == 0).sum())}; "
                          f"with at least {L.MIN_CLIPS} clips {int(ok[m].sum())}"))
rows.append(dict(item="clips per study", clips=np.nan, studies=S, patients=np.nan,
                 note=f"median {np.median(n_clips):.0f}, 5th percentile {np.percentile(n_clips, 5):.0f}, 95th percentile {np.percentile(n_clips, 95):.0f}, minimum {n_clips.min()}"))
rows.append(dict(item="split and cohort identical to the P1 screen", clips=np.nan, studies=np.nan, patients=np.nan, note=same))
rows.append(dict(item="inner folds (training patients)", clips=np.nan, studies=int((sp == 0).sum()), patients=len(trp),
                 note="studies per fold " + ", ".join(str(int(((mg.fold.values == k))[sp == 0].sum())) for k in range(3))))
rows.append(dict(item="clip PCA (training clips)", clips=int(clip_tr.sum()), studies=np.nan, patients=np.nan,
                 note=f"variance share of 3 components {ev[:3].sum():.3f}, of 16 {ev[:16].sum():.3f}, of 64 {ev.sum():.3f}"))
rows.append(dict(item="pseudo-views (4 global clip groups)", clips=len(c), studies=S, patients=np.nan,
                 note="clip share per group " + ", ".join(f"{x:.3f}" for x in np.bincount(lab, minlength=L.V) / len(lab)) +
                      "; studies with an empty slot (filled with the training mean) " + ", ".join(str(int(x)) for x in miss.sum(0))))
rows.append(dict(item="unordered elements (4 groups per study)", clips=np.nan, studies=int(ok.sum()), patients=np.nan,
                 note=f"studies dropped for fewer than {L.MIN_CLIPS} clips {int((~ok).sum())}; median size of the smallest group {np.median(small):.0f}"))
T = pd.DataFrame(rows); T.to_csv(os.path.join(L.HERE, "cohort_counts.csv"), index=False); print(T.to_string())
