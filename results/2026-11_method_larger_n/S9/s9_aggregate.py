#!/usr/bin/env python
"""S9 aggregation: applies the fixed readings of RUNBOOK_S9.md to whatever production tasks exist, writes csv tables, reading.csv and README_S9.md ('incomplete: N of M' when needed).
Reads parts/*.json (aggregates) and per-row scores in ~/orcd/pool/s9_scale/scores (cluster only); writes aggregates only."""
import glob, json, os, sys, subprocess
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s9_lib as L
import s9_run as R
EQ = 0.005; B = 1000
S9S = os.path.join(L.WORK9, "scores"); S7D = os.path.join(HERE, "..", "S7")
EXPECT = {"cov": 80, "echo": 80, "fair": 2, "lr": 2, "covtune": 5}


def boot(y, SA, SB, groups=None, two_level=False, seed=0):
    """Cluster bootstrap of mean_over_draws[AUC(a) - AUC(b)] on the same test rows (S7 code).  Returns point, 5th, 95th percentile."""
    rs = np.random.RandomState(seed); n = len(y); D = len(SA)
    if groups is not None:
        u, inv = np.unique(groups, return_inverse=True); members = [np.where(inv == k)[0] for k in range(len(u))]
    pt = np.mean([L.auc_fast(y, a) - L.auc_fast(y, b) for a, b in zip(SA, SB)])
    reps = np.empty(B)
    for i in range(B):
        ix = rs.randint(0, n, n) if groups is None else np.concatenate([members[k] for k in rs.randint(0, len(u), len(u))])
        dd = rs.randint(0, D, D) if two_level else range(D)
        yy = y[ix]
        if yy.sum() in (0, len(yy)):
            reps[i] = np.nan; continue
        reps[i] = np.mean([L.auc_fast(yy, SA[j][ix]) - L.auc_fast(yy, SB[j][ix]) for j in dd])
    return float(pt), float(np.nanpercentile(reps, 5)), float(np.nanpercentile(reps, 95))


def sc(name, key):
    p = os.path.join(S9S, name + ".npz")
    return np.load(p)[key] if os.path.exists(p) else None


def part(t):
    f = os.path.join(HERE, "parts", R.tid(t) + ".json")
    return json.load(open(f)) if os.path.exists(f) else None


def get(rows, m, k):
    return [r[k] for r in rows if r["method"] == m][0]


def fmt(x, nd=4):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{nd}f}"


def main():
    out = []; md = []
    T = R.tasks(); cnt = {a: sum(1 for t in T if t[0] == a and part(t)) for a in EXPECT}
    n_done = sum(cnt.values()); n_tot = sum(EXPECT.values())
    failed = [R.tid(t) for t in T if os.path.exists(os.path.join(R.CLAIMS, R.tid(t) + ".failed"))]
    status = "complete" if n_done == n_tot else f"incomplete: {n_done} of {n_tot}"
    allrows = [r for t in T for r in (part(t) or [])]
    pd.DataFrame(allrows).to_csv(os.path.join(HERE, "all_results.csv"), index=False)
    A = pd.DataFrame(allrows)
    G = json.load(open(R.GRIDS)) if os.path.exists(R.GRIDS) else {}
    # ---------------------------------------------------------------- pilots
    pil = []
    for d in ("cov", "echo", "fair"):
        f = os.path.join(HERE, f"pilot_{d}.json")
        if os.path.exists(f):
            p = json.load(open(f)); fin = p["final"]
            pil.append(dict(domain=d, rounds_used=fin["rounds_used"], quantum_grid=fin["q_bw"], rbf_grid=fin["r_bw"], C_quantum=f'{fin["C_q"][0]}..{fin["C_q"][-1]}', C_rbf=f'{fin["C_r"][0]}..{fin["C_r"][-1]}',
                            final_rates=json.dumps(fin["final_rates"]), round0_rates=json.dumps(p["log"][0]["rates"])))
    pd.DataFrame(pil).to_csv(os.path.join(HERE, "pilot_summary.csv"), index=False)
    # ---------------------------------------------------------------- (a) Covertype
    if len(A):
        e = A[A.method.isin(["quantum_tuned", "rbf_tuned"])].groupby(["arm", "q", "method"])[["bw_edge", "C_edge"]].mean().reset_index(); e.to_csv(os.path.join(HERE, "edge_rates.csv"), index=False)
    s7b = pd.read_csv(os.path.join(S7D, "B_covertype.csv")).set_index("q") if os.path.exists(os.path.join(S7D, "B_covertype.csv")) else None
    C = A[A.arm == "cov"] if len(A) else A
    if len(C):
        p = np.load(f"{L.WORK}/pub_covtype_c2.npz"); y = p["y"][p["test"]]; rec = []
        cvq = C[C.method == "quantum_tuned"].groupby("q").cv_auc.mean()
        from scipy import stats
        for q in sorted(C.q.unique()):
            ts = [t for t in T if t[0] == "cov" and t[3] == int(q) and part(t)]
            SQ = [sc(R.tid(t), "quantum_tuned") for t in ts]; SR = [sc(R.tid(t), "rbf_tuned") for t in ts]
            gaps = np.array([L.auc_fast(y, a) - L.auc_fast(y, b) for a, b in zip(SQ, SR)])
            pt, lo, hi = boot(y, SQ, SR); _, lo2, hi2 = boot(y, SQ, SR, two_level=True)
            ti = stats.t.interval(0.90, len(gaps) - 1, loc=gaps.mean(), scale=stats.sem(gaps)) if len(gaps) > 2 else (np.nan, np.nan)
            sub = C[C.q == q]
            rec.append(dict(q=int(q), n_draws=len(ts), gap=pt, lo90_testrows=lo, hi90_testrows=hi, lo90_two_level=lo2, hi90_two_level=hi2, lo90_draws_t=ti[0], hi90_draws_t=ti[1], gap_sd_over_draws=float(gaps.std(ddof=1)) if len(gaps) > 1 else np.nan,
                            n_draws_positive=int((gaps > 0).sum()), cv_quantum_mean=float(cvq.loc[q]), auc_quantum=float(np.mean([L.auc_fast(y, a) for a in SQ])), auc_rbf=float(np.mean([L.auc_fast(y, b) for b in SR])),
                            edge_quantum_bw=float(sub[sub.method == "quantum_tuned"].bw_edge.mean()), edge_rbf_bw=float(sub[sub.method == "rbf_tuned"].bw_edge.mean()),
                            edge_quantum_C=float(sub[sub.method == "quantum_tuned"].C_edge.mean()), edge_rbf_C=float(sub[sub.method == "rbf_tuned"].C_edge.mean()),
                            gap_S7_primary=(float(s7b.loc[q, "gap"]) if s7b is not None and q in s7b.index else np.nan)))
        Tc = pd.DataFrame(rec); Tc.to_csv(os.path.join(HERE, "A_covertype.csv"), index=False)
        qcv = int(Tc.loc[Tc.cv_quantum_mean.idxmax(), "q"]); r = Tc[Tc.q == qcv].iloc[0]
        sup = bool(r.lo90_testrows > EQ and r.lo90_two_level > EQ and r.n_draws >= 20)
        out.append(dict(item="a_covertype_advantage_at_cv_q", q_cv=qcv, n_draws=int(r.n_draws), gap=r.gap, lo90_testrows=r.lo90_testrows, lo90_two_level=r.lo90_two_level, supported=sup))
        md.append("### (a) Covertype, frozen interior grids, 20 independent draws, 36,837 rows\n\n| q | draws | gap quantum minus RBF | test-row 90% | two-level 90% | positive draws | SD over draws | edge hits bw (Q/R) | S7 primary gap |\n|---|---|---|---|---|---|---|---|---|")
        for _, x in Tc.iterrows():
            md.append(f"| {int(x.q)} | {int(x.n_draws)} | {fmt(x.gap)} | [{fmt(x.lo90_testrows)}, {fmt(x.hi90_testrows)}] | [{fmt(x.lo90_two_level)}, {fmt(x.hi90_two_level)}] | {int(x.n_draws_positive)} | {x.gap_sd_over_draws:.4f} | {x.edge_quantum_bw:.2f} / {x.edge_rbf_bw:.2f} | {fmt(x.gap_S7_primary)} |")
        md.append(f"\nFixed reading: q chosen by inner CV = {qcv}; lower bounds {fmt(r.lo90_testrows)} (test rows) and {fmt(r.lo90_two_level)} (two-level), threshold +0.005, draws {int(r.n_draws)}: **quantum advantage on Covertype {'SUPPORTED' if sup else 'NOT supported'}**.\n")
    CT = A[A.arm == "covtune"] if len(A) else A
    if len(CT):
        rows = []
        p = np.load(f"{L.WORK}/pub_covtype_c2.npz"); y = p["y"][p["test"]]
        for dr in sorted(CT.draw.unique()):
            t12 = ("covtune", "covtype_c2", "pub", 16, R.COV_N, int(dr)); t4 = ("cov", "covtype_c2", "pub", 16, R.COV_N, int(dr))
            a = part(t12); b = part(t4)
            if not a:
                continue
            g12 = get(a, "quantum_tuned", "auc") - get(a, "rbf_tuned", "auc")
            rows.append(dict(draw=int(dr), gap_tune12000=g12, gap_tune4000=(get(b, "quantum_tuned", "auc") - get(b, "rbf_tuned", "auc")) if b else np.nan, q_hyper_12000=get(a, "quantum_tuned", "hyper"),
                             q_hyper_4000=get(b, "quantum_tuned", "hyper") if b else "", r_hyper_12000=get(a, "rbf_tuned", "hyper"), r_hyper_4000=get(b, "rbf_tuned", "hyper") if b else ""))
        Tt = pd.DataFrame(rows); Tt.to_csv(os.path.join(HERE, "A_covtune_exploratory.csv"), index=False)
        md.append(f"Exploratory (not in any reading), tuning on 12,000 instead of 4,000 rows, q = 16, {len(Tt)} draws: mean gap {Tt.gap_tune12000.mean():+.4f} versus {Tt.gap_tune4000.mean():+.4f} with 4,000 tuning rows (`A_covtune_exploratory.csv` lists the selected bandwidths).\n")
    # ---------------------------------------------------------------- (b) echo
    E = A[A.arm == "echo"] if len(A) else A
    if len(E):
        rows = []
        for lab in R.ECHO_LABELS:
            for m in R.ECHO_MODELS:
                P = np.load(f"{L.ECHO}/echo_{m}.npz"); trp, te = R.echo_split(P["subject"], P["ins"] if lab == "ins" else P["gender"])
                y = P[lab][te]; grp = P["subject"][te]
                for dreq in R.ECHO_DS:
                    for N in R.ECHO_NS:
                        done = [t for t in T if t[0] == "echo" and t[1] == lab and t[2] == m and t[3] == dreq and t[4] == N and part(t)]
                        if not done:
                            continue
                        SQ = [sc(R.tid(t), "quantum_tuned") for t in done]; SR = [sc(R.tid(t), "rbf_tuned") for t in done]; SL = [sc(R.tid(t), "logreg_d_tuned") for t in done]
                        pr = [part(t) for t in done]; mean = lambda mm, k: float(np.mean([get(rr, mm, k) for rr in pr]))
                        rec = dict(label=lab, encoder=m, d=dreq, N=N, n_draws=len(done), n_test_rows=len(te), n_test_patients=len(set(grp)), auc_quantum=mean("quantum_tuned", "auc"), auc_rbf=mean("rbf_tuned", "auc"),
                                   auc_logreg_d=mean("logreg_d_tuned", "auc"), cv_quantum=mean("quantum_tuned", "cv_auc"), edge_quantum=mean("quantum_tuned", "bw_edge"), edge_rbf=mean("rbf_tuned", "bw_edge"))
                        pt, lo, hi = boot(y, SQ, SR, groups=grp); rec.update(gap_q_rbf=pt, gap_lo90=lo, gap_hi90=hi)
                        pt, lo, hi = boot(y, SQ, SL, groups=grp); rec.update(gap_q_logreg=pt, gap_q_logreg_lo90=lo, gap_q_logreg_hi90=hi)
                        rows.append(rec)
        Te = pd.DataFrame(rows); Te.to_csv(os.path.join(HERE, "B_echo.csv"), index=False)
        s7c = pd.read_csv(os.path.join(S7D, "C_echo.csv")) if os.path.exists(os.path.join(S7D, "C_echo.csv")) else None
        md.append("### (b) MIMIC-IV-Echo, patient-grouped inner folds, interior grids (full pool, d* by group-CV AUC)\n\n| label | encoder | d* | quantum AUC | quantum minus RBF [90% patient-cluster] | verdict vs RBF | quantum minus logistic regression | level with LR | bw edge Q/R | S7 gap |\n|---|---|---|---|---|---|---|---|---|---|")
        for (lab, m), g in Te[Te.N == "full"].groupby(["label", "encoder"]):
            b = g.loc[g.cv_quantum.idxmax()]
            verdict = "BEATS" if b.gap_lo90 > EQ else ("equivalent" if (b.gap_lo90 > -EQ and b.gap_hi90 < EQ) else "inconclusive")
            level = bool(b.auc_quantum >= b.auc_logreg_d - EQ)
            s7g = np.nan
            if s7c is not None:
                q7 = s7c[(s7c.label == lab) & (s7c.encoder == m) & (s7c.N.astype(str) == "full") & (s7c.d.astype(str) == str(b.d))]
                s7g = float(q7.gap_q_rbf.iloc[0]) if len(q7) else np.nan
            out.append(dict(item="b_echo_quantum_vs_rbf", label=lab, encoder=m, d_cv=b.d, gap=b.gap_q_rbf, lo90=b.gap_lo90, hi90=b.gap_hi90, supported=bool(b.gap_lo90 > EQ), level_with_logreg=level, diff_to_logreg=b.gap_q_logreg))
            md.append(f"| {lab} | {m} | {b.d} | {b.auc_quantum:.4f} | {fmt(b.gap_q_rbf)} [{fmt(b.gap_lo90)}, {fmt(b.gap_hi90)}] | {verdict} | {fmt(b.gap_q_logreg)} | {'yes' if level else 'no'} | {b.edge_quantum:.2f} / {b.edge_rbf:.2f} | {fmt(s7g)} |")
        md.append(f"\nBandwidth edge-hit rate over all {len(E)//3} echo tasks: quantum {E[E.method=='quantum_tuned'].bw_edge.mean():.2f}, RBF {E[E.method=='rbf_tuned'].bw_edge.mean():.2f} (S7: 0.91 and 0.91).\n")
    # ---------------------------------------------------------------- (c) fairness at the full pool
    F = A[A.arm.isin(["fair", "lr"])] if len(A) else A
    if len(F):
        s7a = pd.read_csv(os.path.join(S7D, "A_richer_input.csv")) if os.path.exists(os.path.join(S7D, "A_richer_input.csv")) else None
        md.append("### (c) Full embedding, full pool (36,837 rows), everything tuned at the full N\n\n| encoder | quantum (same protocol) | tuned RBF SVM | LR balanced | LR unweighted | best classical | matches (within 0.005) | quantum minus best classical [90%] | exceeds (lower bound above 0) | S7 quantum (tuned on 4,000) | S5/S7 LR |\n|---|---|---|---|---|---|---|---|---|---|---|")
        rows = []
        for enc in R.ENCS:
            tf = ("fair", "ins", enc, "full", "full", 0); tl = ("lr", "ins", enc, "full", "full", 0)
            if not (part(tf) and part(tl)):
                continue
            p5 = np.load(f"{L.WORK}/split.npz"); y = np.load(f"{L.WORK}/pool_{enc}.npz")["y"][p5["test"]]
            S = {"quantum_fair": sc(R.tid(tf), "quantum_tuned"), "rbf_svm": sc(R.tid(tf), "rbf_tuned"), "lr_balanced": sc(R.tid(tl), "lr_balanced"), "lr_unweighted": sc(R.tid(tl), "lr_unweighted")}
            au = {k: L.auc_fast(y, v) for k, v in S.items()}; cl = {k: au[k] for k in ("rbf_svm", "lr_balanced", "lr_unweighted")}; bestk = max(cl, key=cl.get)
            pt, lo, hi = boot(y, [S["quantum_fair"]], [S[bestk]])
            matches = bool(au["quantum_fair"] >= cl[bestk] - EQ); exceeds = bool(lo > 0)
            pf, lf = part(tf), part(tl)
            q7 = np.nan; l5 = np.nan
            if s7a is not None:
                z = s7a[(s7a.encoder == enc) & (s7a.N == "full") & (s7a.d == "full")]
                if len(z): q7 = float(z.auc_quantum.iloc[0]); l5 = float(z.auc_logreg_full_S5.iloc[0])
            rows.append(dict(encoder=enc, **{f"auc_{k}": v for k, v in au.items()}, best_classical=bestk, diff=pt, lo90=lo, hi90=hi, matches=matches, exceeds=exceeds, auc_S7_quantum=q7, auc_S5_logreg=l5,
                             quantum_hyper=get(pf, "quantum_tuned", "hyper"), quantum_bw_edge=get(pf, "quantum_tuned", "bw_edge"), quantum_C_edge=get(pf, "quantum_tuned", "C_edge"), rbf_hyper=get(pf, "rbf_tuned", "hyper"),
                             rbf_bw_edge=get(pf, "rbf_tuned", "bw_edge"), rbf_C_edge=get(pf, "rbf_tuned", "C_edge"), lr_balanced_C=get(lf, "lr_balanced", "hyper"), lr_unweighted_C=get(lf, "lr_unweighted", "hyper"),
                             lr_balanced_edge=get(lf, "lr_balanced", "bw_edge"), lr_unweighted_edge=get(lf, "lr_unweighted", "bw_edge"),
                             cv_quantum=get(pf, "quantum_tuned", "cv_auc"), cv_rbf=get(pf, "rbf_tuned", "cv_auc"), cv_lr_balanced=get(lf, "lr_balanced", "cv_auc"), cv_lr_unweighted=get(lf, "lr_unweighted", "cv_auc")))
            out.append(dict(item="c_quantum_vs_best_classical", encoder=enc, best_classical=bestk, diff=pt, lo90=lo, hi90=hi, matches=matches, supported=exceeds))
            md.append(f"| {enc} | {au['quantum_fair']:.4f} | {au['rbf_svm']:.4f} | {au['lr_balanced']:.4f} | {au['lr_unweighted']:.4f} | {bestk} | {'yes' if matches else 'no'} | {fmt(pt)} [{fmt(lo)}, {fmt(hi)}] | {'yes' if exceeds else 'no'} | {q7:.4f} | {l5:.4f} |")
        pd.DataFrame(rows).to_csv(os.path.join(HERE, "C_fairness.csv"), index=False)
        md.append("\nEdge flags, selected settings and inner-CV AUCs are in `C_fairness.csv`.\n")
    # ---------------------------------------------------------------- (d) validation
    vd = []
    fe = os.path.join(HERE, "validation", "D_exact_reference.json"); fh = os.path.join(HERE, "validation", "D_highprec.json")
    if os.path.exists(fe):
        X = pd.DataFrame(json.load(open(fe))); X.to_csv(os.path.join(HERE, "D_exact_reference.csv"), index=False)
        if "max_abs_diff" in X:
            g = X.dropna(subset=["max_abs_diff"]).groupby(["method", "q"]).agg(pairs=("pairs", "sum"), max_abs_diff=("max_abs_diff", "max"), max_rel_diff=("max_rel_diff", "max")).reset_index()
            md.append("### (d1) Transfer-matrix Triton kernel against Qiskit Aer exact references (gate-level circuit)\n\n| reference | q | pairs | max abs diff | max rel diff (K > 1e-12) |\n|---|---|---|---|---|")
            for _, x in g.iterrows():
                md.append(f"| {x.method} | {int(x.q)} | {int(x.pairs)} | {x.max_abs_diff:.2e} | {x.max_rel_diff:.2e} |")
            sv = g[g.method == "statevector"].q.max() if (g.method == "statevector").any() else None
            md.append(f"\nLargest exact statevector check: q = {sv}. Largest matrix-product-state check: q = {g[g.method=='mps'].q.max() if (g.method=='mps').any() else None}. Aer's own MPS has an accuracy floor of about 1e-13 (it differs from the statevector by that much at q = 6, 12 in the pre-run test), so MPS differences of that size are the reference's limit.")
        if "error" in X:
            err = X[X.error.notna()]
            if len(err): md.append("Failures: " + "; ".join(f"{r.method} q={r.q} {r.regime}: {r.error}" for r in err.itertuples()))
        md.append("")
    if os.path.exists(fh):
        H = pd.DataFrame(json.load(open(fh))); H.to_csv(os.path.join(HERE, "D_highprec.csv"), index=False)
        md.append("### (d2) Monte Carlo consistency at d = 768 and 1152 (2,000 random pairs per set; float128 for all, mpmath 60 digits for 12)\n\n| set | max abs vs float128 | max rel vs float128 | max abs vs mpmath | max rel vs mpmath | float128 vs mpmath (abs) |\n|---|---|---|---|---|---|")
        for r in H.itertuples():
            md.append(f"| {r.set} | {r.max_abs_triton_vs_float128:.2e} | {r.max_rel_triton_vs_float128:.2e} | {r.max_abs_triton_vs_mpmath:.2e} | {r.max_rel_triton_vs_mpmath:.2e} | {r.max_abs_float128_vs_mpmath:.2e} |")
        md.append("")
    pd.DataFrame(out).to_csv(os.path.join(HERE, "reading.csv"), index=False)
    # ---------------------------------------------------------------- README
    amend = open(os.path.join(HERE, "amendments.md")).read() if os.path.exists(os.path.join(HERE, "amendments.md")) else "None. No amendment was written; the design in RUNBOOK_S9.md is the design that ran."
    jobs = subprocess.run("sacct -n -X -S 2026-11-09 -u $USER --format=JobID,JobName%20,State%14,Elapsed -P 2>/dev/null | grep -E '\\|S9_'", shell=True, capture_output=True, text=True).stdout.strip()
    pilots_md = "\n".join(f"* {r['domain']}: {r['rounds_used']} round(s); quantum grid {r['quantum_grid']}; RBF grid {r['rbf_grid']}; C quantum {r['C_quantum']}, C RBF {r['C_rbf']}; edge-hit rates at the end {r['final_rates']}, at round 0 {r['round0_rates']}" for r in pil)
    txt = f"""# S9 (round 7): gaps found by the independent review of S7

Status: **{status}** (tasks finished per arm: {cnt}, expected {EXPECT}; failed claims: {failed or 'none'}).
Design, fixed readings and the grid-extension rule: `RUNBOOK_S9.md` (commit fb133e43, before any run). Code was committed (90cf314b) before the pilots. Grids were frozen in `grids.json` (pushed before production).

## Frozen grids (pilots used inner-CV AUC only)
{pilots_md}

## Results by the pre-written readings
{chr(10).join(md)}

## Amendments
{amend}

## Jobs
{jobs or 'see logs/'}
Per-row scores, caches and the echo cohort stay on the cluster (`~/orcd/pool/s9_scale`, PhysioNet data); only aggregates are committed.
"""
    open(os.path.join(HERE, "README_S9.md"), "w").write(txt)
    print(txt[:3000])


if __name__ == "__main__":
    main()
