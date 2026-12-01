"""S8 metadata join (cluster only, nothing patient-level is printed or committed).
Builds ~/orcd/pool/s8_interp/meta.npz aligned row by row to the S5 pool (pool_<enc>.npz dicom_id order):
age at study, sex, race group, view position, portable flag, and the admission insurance of the admission containing the study.
Prints only aggregates (coverage, agreement with the pool label)."""
import os, numpy as np, pandas as pd
M = "/orcd/pool/006/lceli_shared/mimic-iv-clinical-dua/physionet.org/files/mimiciv/3.1/hosp"
CXR = "/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-metadata.csv.gz"
W = os.path.expanduser("~/orcd/pool/s5_scale"); OUT = os.path.expanduser("~/orcd/pool/s8_interp"); os.makedirs(OUT, exist_ok=True)
pool = np.load(f"{W}/pool_rad-dino.npz"); lab = np.load(f"{W}/labels.npz")
did = pool["dicom_id"]; y = pool["y"]
cx = pd.read_csv(CXR).drop_duplicates("dicom_id").set_index("dicom_id").reindex(did)
assert cx.subject_id.notna().all()
sid = cx.subject_id.astype(int).values
assert (cx.study_id.astype(int).values == lab["study_id"]).all(), "study_id mismatch with labels.npz"
pt = pd.read_csv(f"{M}/patients.csv.gz").set_index("subject_id")
ad = pd.read_csv(f"{M}/admissions.csv.gz", parse_dates=["admittime", "dischtime"])
sd = cx.StudyDate.astype(int).astype(str); st = cx.StudyTime.astype(float).astype(int).astype(str).str.zfill(6)
stt = pd.to_datetime(sd + st, format="%Y%m%d%H%M%S")
year = stt.dt.year.values
p = pt.reindex(sid)
age = p.anchor_age.values + (year - p.anchor_year.values)
sex = (p.gender.values == "F").astype(int)
def rgroup(r):
    r = str(r).upper()
    if "HISPANIC" in r or "LATINO" in r or "SOUTH AMERICAN" in r: return "hispanic"
    if "BLACK" in r: return "black"
    if "ASIAN" in r: return "asian"
    if "WHITE" in r: return "white"
    return "other"
ad["rg"] = ad.race.map(rgroup)
mode = ad.groupby("subject_id").rg.agg(lambda s: s.value_counts().index[0])
race = mode.reindex(sid).fillna("other").values
# admission containing the study (else nearest admission start), insurance mapped Private = 1
a = ad[ad.subject_id.isin(set(sid))][["subject_id", "admittime", "dischtime", "insurance"]]
byp = {k: g for k, g in a.groupby("subject_id")}
ins_adm = np.full(len(sid), -1); inside = np.zeros(len(sid), bool)
for i, (s, t) in enumerate(zip(sid, stt)):
    g = byp.get(s)
    if g is None: continue
    m = (g.admittime <= t) & (g.dischtime >= t)
    if m.any(): r = g[m].iloc[0]; inside[i] = True
    else: r = g.iloc[(g.admittime - t).abs().argmin()]
    ins_adm[i] = int(r.insurance == "Private")
view = cx.ViewPosition.fillna("NA").astype(str).values
view = np.where(np.isin(view, ["PA", "AP", "LATERAL", "LL"]), np.where(view == "LL", "LATERAL", view), "other")
desc = cx.PerformedProcedureStepDescription.fillna("").str.upper().values
portable = np.array(["PORTABLE" in d for d in desc]).astype(int)
np.savez(f"{OUT}/meta.npz", age=age.astype(float), sex_f=sex, race=race, view=view, portable=portable, ins_adm=ins_adm, inside=inside, subject_id=sid)
ok = ins_adm >= 0
print("n", len(y), "age mean %.1f sd %.1f min %d max %d" % (np.nanmean(age), np.nanstd(age), np.nanmin(age), np.nanmax(age)), "age nan", int(np.isnan(age).sum()))
print("female share %.3f" % sex.mean(), "portable share %.3f" % portable.mean())
print("race", pd.Series(race).value_counts(normalize=True).round(3).to_dict()); print("view", pd.Series(view).value_counts(normalize=True).round(3).to_dict())
print("study inside an admission %.3f, any admission %.3f" % (inside.mean(), ok.mean()))
print("agreement of pool label with containing-admission insurance: %.4f (inside only %.4f)" % ((ins_adm[ok] == y[ok]).mean(), (ins_adm[inside] == y[inside]).mean()))
print("Private share pool %.3f, by age>=65: %.3f / <65: %.3f" % (y.mean(), y[age >= 65].mean(), y[age < 65].mean()))
