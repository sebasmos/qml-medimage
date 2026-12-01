#!/usr/bin/env python
"""S7 aggregation: all_results.csv, A (richer input), B (Covertype 20 draws), C (second cohort), reading.csv.  Reads parts/*.json (aggregates)
and per-row scores in ~/orcd/pool/s7_scale/scores (cluster only); writes only aggregate csv and png under S7/."""
import glob, json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s7_lib as L
from s7_run import tid
EQ = 0.005; B = 1000
S5S = os.path.join(L.WORK, "scores"); S7S = os.path.join(L.WORK7, "scores")
S5P = os.path.join(HERE, "..", "S5", "parts")


def boot(y, SA, SB, groups=None, two_level=False, seed=0):
    """Cluster bootstrap of mean_over_draws[AUC(a) - AUC(b)] on the same test rows.  groups: cluster id per test row (patients; None = each row is
    a cluster).  two_level also resamples the draws (rows of SA, SB) with replacement.  Returns point, 5th, 95th percentile, one-sided p(gap <= EQ)."""
    rs = np.random.RandomState(seed); n = len(y); D = len(SA)
    if groups is None:
        starts = None
    else:
        u, inv = np.unique(groups, return_inverse=True); members = [np.where(inv == k)[0] for k in range(len(u))]
    pt = np.mean([L.auc_fast(y, a) - L.auc_fast(y, b) for a, b in zip(SA, SB)])
    reps = np.empty(B)
    for i in range(B):
        if groups is None:
            ix = rs.randint(0, n, n)
        else:
            ix = np.concatenate([members[k] for k in rs.randint(0, len(u), len(u))])
        dd = rs.randint(0, D, D) if two_level else range(D)
        yy = y[ix]
        if yy.sum() in (0, len(yy)):
            reps[i] = np.nan; continue
        reps[i] = np.mean([L.auc_fast(yy, SA[j][ix]) - L.auc_fast(yy, SB[j][ix]) for j in dd])
    return pt, float(np.nanpercentile(reps, 5)), float(np.nanpercentile(reps, 95)), float(np.nanmean(reps <= EQ))


def load_parts():
    R = []
    for f in sorted(glob.glob(os.path.join(HERE, "parts", "*.json"))):
        R += json.load(open(f))
    return pd.DataFrame(R)


def scores(dirp, name, key):
    p = os.path.join(dirp, name + ".npz")
    return np.load(p)[key] if os.path.exists(p) else None


def main():
    R = load_parts(); R.to_csv(os.path.join(HERE, "all_results.csv"), index=False)
    out = []
    # ------------------------------------------------------------------ A: richer input
    A = R[R.arm == "rich"]
    if len(A):
        p5 = np.load(f"{L.WORK}/split.npz"); lab = {e: np.load(f"{L.WORK}/pool_{e}.npz")["y"] for e in ("rad-dino", "medsiglip")}
        rows = []
        from s7_run import tasks
        tl = [t for t in tasks() if t[0] == "rich"]
        for enc in ("rad-dino", "medsiglip"):
            y = lab[enc][p5["test"]]
            for dreq in [64, 128, 256, "full"]:
                for N in [2000, 8000, 16000, "full"]:
                    ts = [t for t in tl if t[2] == enc and t[3] == dreq and t[4] == N]
                    done = [t for t in ts if os.path.exists(os.path.join(HERE, "parts", tid(t) + ".json"))]
                    if not done:
                        continue
                    SQ = [scores(S7S, tid(t), "quantum_tuned") for t in done]; SR = [scores(S7S, tid(t), "rbf_tuned") for t in done]
                    SLd = [scores(S7S, tid(t), "logreg_d_tuned") for t in done]
                    SF = [scores(S5S, f"large_ins_{enc}_8_{N}_{t[5]}", "logreg_full_tuned") for t in done]
                    pr = [json.load(open(os.path.join(HERE, "parts", tid(t) + ".json"))) for t in done]
                    get = lambda m, k: float(np.mean([[r[k] for r in rr if r["method"] == m][0] for rr in pr]))
                    rec = dict(encoder=enc, d=dreq, N=N, n_draws=len(done), auc_quantum=get("quantum_tuned", "auc"), auc_rbf=get("rbf_tuned", "auc"), auc_logreg_d=get("logreg_d_tuned", "auc"),
                               cv_quantum=get("quantum_tuned", "cv_auc"), cv_rbf=get("rbf_tuned", "cv_auc"))
                    pt, lo, hi, pv = boot(y, SQ, SR); rec.update(gap_q_rbf=pt, gap_lo90=lo, gap_hi90=hi, p_gap_le_0005=pv)
                    if all(s is not None for s in SF):
                        rec["auc_logreg_full_S5"] = float(np.mean([L.auc_fast(y, s) for s in SF]))
                        pt2, lo2, hi2, _ = boot(y, SQ, SF); rec.update(gap_q_logregfull=pt2, gap_q_logregfull_lo90=lo2, gap_q_logregfull_hi90=hi2)
                    rows.append(rec)
        T = pd.DataFrame(rows); T.to_csv(os.path.join(HERE, "A_richer_input.csv"), index=False)
        # reading A at the full pool: d chosen by the quantum inner-CV AUC per encoder
        for enc in ("rad-dino", "medsiglip"):
            f = T[(T.encoder == enc) & (T.N == "full")]
            if len(f):
                b = f.loc[f.cv_quantum.idxmax()]
                out.append(dict(item="A_closes_gap_to_logreg", encoder=enc, d_cv=b.d, auc_quantum=b.auc_quantum, auc_logreg_full=b.get("auc_logreg_full_S5"),
                                diff=b.auc_quantum - b.get("auc_logreg_full_S5", np.nan), supported=bool(b.auc_quantum >= b.get("auc_logreg_full_S5", np.nan) - EQ)))
                out.append(dict(item="A_beats_rbf_same_features", encoder=enc, d_cv=b.d, gap=b.gap_q_rbf, lo90=b.gap_lo90, hi90=b.gap_hi90, supported=bool(b.gap_lo90 > EQ)))
    W = R[R.arm == "richwide"]
    if len(W):
        p5 = np.load(f"{L.WORK}/split.npz"); rows = []
        for enc in ("rad-dino", "medsiglip"):
            y = np.load(f"{L.WORK}/pool_{enc}.npz")["y"][p5["test"]]
            for N in (16000, "full"):
                ts = [("richwide", "ins", enc, "full", N, dr) for dr in range(1 if N == "full" else 3)]
                SQ = [scores(S7S, tid(t), "quantum_tuned") for t in ts]; SR = [scores(S7S, tid(t), "rbf_tuned") for t in ts]
                SF = [scores(S5S, f"large_ins_{enc}_8_{N}_{t[5]}", "logreg_full_tuned") for t in ts]
                pr = [json.load(open(os.path.join(HERE, "parts", tid(t) + ".json"))) for t in ts]
                get = lambda mm, k: float(np.mean([[r[k] for r in rr if r["method"] == mm][0] for rr in pr]))
                pt, lo, hi, pv = boot(y, SQ, SR); pt2, lo2, hi2, _ = boot(y, SQ, SF)
                rows.append(dict(encoder=enc, N=N, auc_quantum=get("quantum_tuned", "auc"), auc_rbf=get("rbf_tuned", "auc"), auc_logreg_full_S5=float(np.mean([L.auc_fast(y, s_) for s_ in SF])),
                                 gap_q_rbf=pt, gap_lo90=lo, gap_hi90=hi, gap_q_logregfull=pt2, gap_q_logregfull_lo90=lo2, gap_q_logregfull_hi90=hi2,
                                 bw_edge_quantum=get("quantum_tuned", "bw_edge"), bw_edge_rbf=get("rbf_tuned", "bw_edge")))
        pd.DataFrame(rows).to_csv(os.path.join(HERE, "A_richer_input_wide.csv"), index=False)
    # ------------------------------------------------------------------ B: Covertype
    for arm_b, fn_b in (("cov", "B_covertype.csv"), ("covwide", "B_covertype_wide.csv"), ("covwide2", "B_covertype_wide2.csv")):
        C = R[R.arm == arm_b]
        if len(C):
            p = np.load(f"{L.WORK}/pub_covtype_c2.npz"); y = p["y"][p["test"]]
            rec = []
            cvq = C[C.method == "quantum_tuned"].groupby("q").cv_auc.agg(["mean", "std", "count"])
            for q in sorted(C.q.unique()):
                ts = [(arm_b, "covtype_c2", "pub", int(q), 36837, int(dr)) for dr in sorted(C[C.q == q].draw.unique())]
                SQ = [scores(S7S, tid(t), "quantum_tuned") for t in ts]; SR = [scores(S7S, tid(t), "rbf_tuned") for t in ts]
                gaps = np.array([L.auc_fast(y, a) - L.auc_fast(y, b) for a, b in zip(SQ, SR)])
                pt, lo, hi, pv = boot(y, SQ, SR); pt2, lo2, hi2, pv2 = boot(y, SQ, SR, two_level=True)
                from scipy import stats
                tint = stats.t.interval(0.90, len(gaps) - 1, loc=gaps.mean(), scale=stats.sem(gaps)) if len(gaps) > 2 else (np.nan, np.nan)
                rec.append(dict(q=int(q), n_draws=len(ts), gap=pt, lo90_testrows=lo, hi90_testrows=hi, lo90_two_level=lo2, hi90_two_level=hi2, lo90_draws_t=tint[0], hi90_draws_t=tint[1],
                                gap_sd_over_draws=float(gaps.std(ddof=1)), n_draws_positive=int((gaps > 0).sum()), cv_quantum_mean=float(cvq.loc[q, "mean"]),
                                auc_quantum=float(np.mean([L.auc_fast(y, a) for a in SQ])), auc_rbf=float(np.mean([L.auc_fast(y, b) for b in SR]))))
            T = pd.DataFrame(rec); T.to_csv(os.path.join(HERE, fn_b), index=False)
            qcv = int(T.loc[T.cv_quantum_mean.idxmax(), "q"]); r16 = T[T.q == 16]
            if len(r16):
                r = r16.iloc[0]
                out.append(dict(item="B_" + arm_b + "_advantage_q16", n_draws=int(r.n_draws), gap=r.gap, lo90_testrows=r.lo90_testrows, lo90_two_level=r.lo90_two_level, q_cv=qcv,
                                supported=bool(r.lo90_testrows > EQ and r.lo90_two_level > EQ and qcv == 16 and r.n_draws >= 20)))
    cc = R[R.arm == "covcheck"]
    if len(cc):
        chk = []
        for _, r in cc[cc.method.isin(["quantum_tuned", "rbf_tuned"])].iterrows():
            f = os.path.join(S5P, f"pub_covtype_c2_pub_{r.q}_full_0.json")
            if os.path.exists(f):
                ref = [x for x in json.load(open(f)) if x["method"] == r.method]
                chk.append(dict(q=r.q, method=r.method, auc_S7=r.auc, auc_S5=ref[0]["auc"], diff=r.auc - ref[0]["auc"]))
        pd.DataFrame(chk).to_csv(os.path.join(HERE, "B_reproduction_check.csv"), index=False)
    # ------------------------------------------------------------------ C: echo cohort
    E = R[R.arm == "echo"]
    if len(E):
        import s7_echo
        from s7_run import tasks
        tl = [t for t in tasks() if t[0] == "echo"]; rows = []
        for lab in s7_echo.LABELS:
            for m in s7_echo.MODELS:
                P = np.load(f"{L.WORK7}/echo_{m}.npz"); trp, te = s7_echo.split(P["subject"], P["ins"] if lab == "ins" else P["gender"])
                y = P[lab][te]; grp = P["subject"][te]
                for dreq in s7_echo.DS:
                    for N in s7_echo.NS:
                        done = [t for t in tl if t[1] == lab and t[2] == m and t[3] == dreq and t[4] == N and os.path.exists(os.path.join(HERE, "parts", tid(t) + ".json"))]
                        if not done:
                            continue
                        SQ = [scores(S7S, tid(t), "quantum_tuned") for t in done]; SR = [scores(S7S, tid(t), "rbf_tuned") for t in done]; SL = [scores(S7S, tid(t), "logreg_d_tuned") for t in done]
                        pr = [json.load(open(os.path.join(HERE, "parts", tid(t) + ".json"))) for t in done]
                        get = lambda mm, k: float(np.mean([[r[k] for r in rr if r["method"] == mm][0] for rr in pr]))
                        rec = dict(label=lab, encoder=m, d=dreq, N=N, n_draws=len(done), n_test_rows=len(te), n_test_patients=len(set(grp)), auc_quantum=get("quantum_tuned", "auc"),
                                   auc_rbf=get("rbf_tuned", "auc"), auc_logreg_d=get("logreg_d_tuned", "auc"), cv_quantum=get("quantum_tuned", "cv_auc"))
                        pt, lo, hi, pv = boot(y, SQ, SR, groups=grp); rec.update(gap_q_rbf=pt, gap_lo90=lo, gap_hi90=hi)
                        pt, lo, hi, pv = boot(y, SQ, SL, groups=grp); rec.update(gap_q_logreg=pt, gap_q_logreg_lo90=lo, gap_q_logreg_hi90=hi)
                        rows.append(rec)
        T = pd.DataFrame(rows); T.to_csv(os.path.join(HERE, "C_echo.csv"), index=False)
        for (lab, m), g in T[T.N == "full"].groupby(["label", "encoder"]):
            b = g.loc[g.cv_quantum.idxmax()]
            out.append(dict(item="C_echo_quantum_vs_rbf", label=lab, encoder=m, d_cv=b.d, gap=b.gap_q_rbf, lo90=b.gap_lo90, hi90=b.gap_hi90, supported=bool(b.gap_lo90 > EQ),
                            auc_quantum=b.auc_quantum, auc_logreg_d=b.auc_logreg_d, diff_to_logreg=b.gap_q_logreg))
    pd.DataFrame(out).to_csv(os.path.join(HERE, "reading.csv"), index=False)
    print(pd.DataFrame(out).to_string())


if __name__ == "__main__":
    main()
