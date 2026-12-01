#!/usr/bin/env python
"""F1 (see RUNBOOK_F1.md): partial correlations and partial R2 with sex and race control, patient-clustered bootstrap.
  python f1_run.py [--boot 2000]
Per-row S8 scores and MIMIC admissions are read on the cluster only; only aggregate CSVs are written next to this file."""
import json, os, sys, warnings
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
S9B = os.path.abspath(os.path.join(HERE, "..", "..", "2026-11_method_interpretability", "S9b"))
sys.path.insert(0, S9B)
import s9b_cpu as S          # reuses cov_batch, pcor, rss, rank, part_arrays (same code as S9b)
import s8_lib as L
warnings.filterwarnings("ignore")
ENCS, QS, NS, DRAWS = S.ENCS, S.QS, S.NS, S.DRAWS
ADM = "/orcd/pool/006/lceli_shared/mimic-iv-clinical-dua/physionet.org/files/mimiciv/3.1/hosp/admissions.csv.gz"
MISSING = ("UNKNOWN", "UNABLE TO OBTAIN", "PATIENT DECLINED TO ANSWER")


def rgroup(r):
    r = str(r).upper()
    if "HISPANIC" in r or "LATINO" in r or "SOUTH AMERICAN" in r: return "hispanic"
    if "BLACK" in r: return "black"
    if "ASIAN" in r: return "asian"
    if "WHITE" in r: return "white"
    return "other"


def recorded_race(sids):
    """Most frequent recorded group among non-missing admissions per patient; NaN if none."""
    ad = pd.read_csv(ADM, usecols=["subject_id", "race"])
    ad = ad[ad.subject_id.isin(set(sids))]
    raw = ad.race.fillna("UNKNOWN").str.upper()
    print("raw race values among admissions of the pool patients (aggregate):", raw.value_counts().to_dict(), flush=True)
    ad = ad[~raw.isin(MISSING)]
    ad["rg"] = ad.race.map(rgroup)
    mode = ad.groupby("subject_id").rg.agg(lambda s: s.value_counts().index[0])
    return pd.Series(sids).map(mode).values        # NaN where no non-missing admission


def cluster_weights(B, pid, seed=0):
    """Patient-clustered resampling as integer row weights: row 0 = observed; draw patients with replacement."""
    up, inv = np.unique(pid, return_inverse=True); P = len(up); n = len(pid)
    rs = np.random.RandomState(seed); W = np.empty((B + 1, n)); W[0] = 1.0
    for b in range(1, B + 1):
        cnt = np.bincount(rs.randint(0, P, P), minlength=P).astype(float)
        W[b] = cnt[inv]
    return W


def ci_abs(M, absval):
    A = np.abs(M) if absval else M
    return A[0], np.nanpercentile(A[1:], 5, axis=0), np.nanpercentile(A[1:], 95, axis=0)


def main(B):
    meta = L.load_meta(); sid_all = meta["subject_id"]
    rg_all = recorded_race(sid_all)                                   # per pool row
    te = None; keep = None; W = None; info = None
    rows_p, rows_r, rows_n = [], [], []
    for enc in ENCS:
        for q in QS:
            for N in NS:
                acc_p, acc_r = {}, {}
                for d in range(DRAWS):
                    import s8_run as R8
                    A = S.part_arrays(enc, q, N, d)
                    if te is None:
                        te = R8.setup(enc, q, N, d)["te"]
                        te_split = np.load(f"{S.L5.WORK}/split.npz")["test"]
                        assert len(te) == len(te_split) and (np.sort(te) == np.sort(te_split)).all()
                        race = rg_all[te]; keep = pd.notna(race); pid = sid_all[te]
                        tab = pd.DataFrame(dict(race=pd.Series(race).fillna("MISSING"), pid=pid))
                        for g, s in tab.groupby("race"):
                            rows_n.append(dict(race=g, test_rows=len(s), test_patients=s.pid.nunique(), retained=g != "MISSING"))
                        rows_n.append(dict(race="TOTAL", test_rows=len(te), test_patients=len(np.unique(pid)), retained=True))
                        rows_n.append(dict(race="RETAINED", test_rows=int(keep.sum()), test_patients=len(np.unique(pid[keep])), retained=True))
                        W = cluster_weights(B, pid[keep]); rk = race[keep]
                        dum = {g: (rk == g).astype(float) for g in ("black", "hispanic", "asian", "other")}
                        print("retained rows", int(keep.sum()), "of", len(te), "patients", len(np.unique(pid[keep])), flush=True)
                    k = keep
                    age, sex, ap, por = A["age"][k], A["sex_f"][k], A["ap"][k], A["portable"][k]
                    for xname, x, absv in (("decision_quantum", A["dq"][k], False), ("top_component", A["top"][k], True)):
                        V = np.column_stack([S.rank(x), S.rank(age), ap, por, sex, dum["black"], dum["hispanic"], dum["asian"], dum["other"]]).astype(float)
                        C = S.cov_batch(W, V)
                        st = dict(zero_age=S.corr(C, 0, 1), p_ctrl_ap_portable=S.pcor(C, 0, 1, [2, 3]), p_ctrl_ap_portable_sex_race=S.pcor(C, 0, 1, [2, 3, 4, 5, 6, 7, 8]))
                        for s_, v in st.items():
                            acc_p.setdefault((xname, s_), []).append(v)
                    ag = (age - age.mean()) / age.std()
                    for rname, y in (("quantum", A["dq"][k]), ("rbf", A["dr"][k])):
                        for variant in ("linear", "poly"):
                            cols = [ag] if variant == "linear" else [ag, ag ** 2]; na = len(cols)
                            Vr = np.column_stack([(y - y.mean()) / y.std()] + cols + [sex, dum["black"], dum["hispanic"], dum["asian"], dum["other"], ap, por]).astype(float)
                            C = S.cov_batch(W, Vr)
                            g = dict(age=list(range(1, 1 + na)), sex=[1 + na], race=list(range(2 + na, 6 + na)), view=[6 + na], portable=[7 + na])
                            full = [c for v in g.values() for c in v]
                            r_full = S.rss(C, 0, full); res = {"r2_full": 1 - r_full / C[:, 0, 0]}
                            for gn, cs in g.items():
                                r_wo = S.rss(C, 0, [c for c in full if c not in cs]); res["partial_r2_" + gn] = (r_wo - r_full) / r_wo
                            for kk, v in res.items():
                                acc_r.setdefault((rname, variant, kk), []).append(v)
                    print("F1", enc, q, N, d, flush=True)
                for (xname, s_), lst in acc_p.items():
                    M = np.mean([np.abs(v) if xname == "top_component" else v for v in lst], axis=0)   # mean over draws (top component: |.| per draw)
                    pt, lo, hi = ci_abs(M, True)
                    sgn = float(np.sign(np.mean(lst, axis=0)[0]))
                    rows_p.append(dict(enc=enc, q=q, N=N, x=xname, stat=s_, abs_point=pt, lo90=lo, hi90=hi, sign=sgn))
                for (rname, variant, kk), lst in acc_r.items():
                    M = np.mean(lst, axis=0); pt, lo, hi = ci_abs(M, False)
                    rows_r.append(dict(enc=enc, q=q, N=N, score=rname, age_term=variant, stat=kk, point=pt, lo90=lo, hi90=hi))
    pd.DataFrame(rows_p).to_csv(f"{HERE}/partial_cells_F1.csv", index=False)
    pd.DataFrame(rows_r).to_csv(f"{HERE}/regression_cells_F1.csv", index=False)
    pd.DataFrame(rows_n).to_csv(f"{HERE}/race_counts_F1.csv", index=False)


if __name__ == "__main__":
    B = int(sys.argv[sys.argv.index("--boot") + 1]) if "--boot" in sys.argv else 2000
    main(B)
