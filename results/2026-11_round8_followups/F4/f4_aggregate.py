#!/usr/bin/env python
"""F4 aggregation: applies the fixed reading of RUNBOOK_F4.md to the 80 echo tasks in parts/, writes aggregates only (no per-row data)."""
import json, os, sys, subprocess
sys.dont_write_bytecode = True
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import f4_run as F
R, L = F.R, F.L
from s9_aggregate import boot
EQ = 0.005; EDGE = 0.10
S9B = pd.read_csv(os.path.join(F.S9, "B_echo.csv"))


def part(t):
    f = os.path.join(R.PARTS, R.tid(t) + ".json")
    return json.load(open(f)) if os.path.exists(f) else None


def sc(name, key):
    return np.load(os.path.join(R.SCORES, name + ".npz"))[key]


def get(rows, m, k):
    return [r[k] for r in rows if r["method"] == m][0]


def fmt(x):
    return f"{x:+.4f}"


def main():
    T = [t for t in R.tasks() if t[0] == "echo"]
    done = [t for t in T if part(t)]
    G = json.load(open(R.GRIDS))["echo"]
    rows = [r for t in done for r in part(t)]
    A = pd.DataFrame(rows); A.to_csv(os.path.join(HERE, "all_results_F4.csv"), index=False)
    # ---- edge rates over all production tasks
    er = []
    for m, Cg in (("quantum_tuned", G["C_q"]), ("rbf_tuned", G["C_r"])):
        S = A[A.method == m]; Cv = S.hyper.str.extract(r"C=([0-9.eE+-]+)")[0].astype(float)
        top = float((Cv == Cg[-1]).mean()); bot = float((Cv == Cg[0]).mean())
        er.append(dict(method=m, n_tasks=len(S), C_grid=f"{Cg[0]}..{Cg[-1]} ({len(Cg)} points)", C_edge_any=float(S.C_edge.mean()), C_edge_top=top, C_edge_bottom=bot, bw_edge=float(S.bw_edge.mean()),
                       selected_C_counts=json.dumps({str(k): int(v) for k, v in Cv.value_counts().sort_index().items()})))
    L_ = A[A.method == "logreg_d_tuned"]
    er.append(dict(method="logreg_d_tuned", n_tasks=len(L_), C_grid="1e-5..1e2 (15 points)", C_edge_any=float(L_.bw_edge.mean()), C_edge_top=np.nan, C_edge_bottom=np.nan, bw_edge=np.nan, selected_C_counts=""))
    ER = pd.DataFrame(er); ER.to_csv(os.path.join(HERE, "edge_rates_F4.csv"), index=False)
    # ---- per cell
    out = []
    for lab in R.ECHO_LABELS:
        for m in R.ECHO_MODELS:
            P = np.load(f"{L.ECHO}/echo_{m}.npz"); trp, te = R.echo_split(P["subject"], P["ins"] if lab == "ins" else P["gender"])
            y = P[lab][te]; grp = P["subject"][te]
            for dreq in R.ECHO_DS:
                for N in R.ECHO_NS:
                    dn = [t for t in done if t[1] == lab and t[2] == m and t[3] == dreq and t[4] == N]
                    if not dn:
                        continue
                    SQ = [sc(R.tid(t), "quantum_tuned") for t in dn]; SR = [sc(R.tid(t), "rbf_tuned") for t in dn]; SL = [sc(R.tid(t), "logreg_d_tuned") for t in dn]
                    pr = [part(t) for t in dn]; mean = lambda mm, k: float(np.mean([get(rr, mm, k) for rr in pr]))
                    rec = dict(label=lab, encoder=m, d=dreq, N=N, n_draws=len(dn), n_test_rows=len(te), n_test_patients=len(set(grp)), auc_quantum=mean("quantum_tuned", "auc"), auc_rbf=mean("rbf_tuned", "auc"),
                               auc_logreg_d=mean("logreg_d_tuned", "auc"), cv_quantum=mean("quantum_tuned", "cv_auc"), cv_rbf=mean("rbf_tuned", "cv_auc"),
                               edge_quantum_bw=mean("quantum_tuned", "bw_edge"), edge_rbf_bw=mean("rbf_tuned", "bw_edge"), edge_quantum_C=mean("quantum_tuned", "C_edge"), edge_rbf_C=mean("rbf_tuned", "C_edge"))
                    pt, lo, hi = boot(y, SQ, SR, groups=grp); rec.update(gap_q_rbf=pt, gap_lo90=lo, gap_hi90=hi)
                    pt, lo, hi = boot(y, SQ, SL, groups=grp); rec.update(gap_q_logreg=pt, gap_q_logreg_lo90=lo, gap_q_logreg_hi90=hi)
                    s = S9B[(S9B.label == lab) & (S9B.encoder == m) & (S9B.d.astype(str) == str(dreq)) & (S9B.N.astype(str) == str(N))]
                    rec.update(S9_gap_q_rbf=float(s.gap_q_rbf.iloc[0]) if len(s) else np.nan, S9_auc_quantum=float(s.auc_quantum.iloc[0]) if len(s) else np.nan, S9_auc_rbf=float(s.auc_rbf.iloc[0]) if len(s) else np.nan)
                    out.append(rec)
    Te = pd.DataFrame(out); Te.to_csv(os.path.join(HERE, "B_echo_F4.csv"), index=False)
    cells = []
    for (lab, m), g in Te[Te.N.astype(str) == "full"].groupby(["label", "encoder"]):
        b = g.loc[g.cv_quantum.idxmax()]
        eq = bool(abs(b.gap_q_rbf) < EQ and b.gap_lo90 > -EQ and b.gap_hi90 < EQ)
        cells.append(dict(label=lab, encoder=m, d_star=b.d, auc_quantum=b.auc_quantum, auc_rbf=b.auc_rbf, gap=b.gap_q_rbf, lo90=b.gap_lo90, hi90=b.gap_hi90, equivalent=eq,
                          gap_q_logreg=b.gap_q_logreg, S9_gap=b.S9_gap_q_rbf, S9_auc_quantum=b.S9_auc_quantum))
    Cc = pd.DataFrame(cells); Cc.to_csv(os.path.join(HERE, "reading_F4.csv"), index=False)
    q = ER[ER.method == "quantum_tuned"].iloc[0]; r = ER[ER.method == "rbf_tuned"].iloc[0]
    c_ok = bool(q.C_edge_any <= EDGE and r.C_edge_any <= EDGE); eq_all = bool(len(Cc) == 4 and Cc.equivalent.all())
    at_cap = (q.C_edge_top > EDGE or r.C_edge_top > EDGE) and G["C_q"][-1] == 10000000 and G["C_r"][-1] == 10000000
    complete = len(done) == len(T)
    if not complete:
        verdict = f"INCOMPLETE: {len(done)} of {len(T)} tasks"
    elif eq_all and c_ok:
        verdict = "ECHO FULLY FIXED (equivalent in all four cells, C edge-hit rate at most 10 percent for both kernels)"
    elif at_cap:
        verdict = "NOT fully fixed: C still hits the 1e7 cap in more than 10 percent of tasks; the optimum is the hard-margin limit (equivalence reported anyway)"
    elif not c_ok:
        verdict = "NOT fully fixed: C edge-hit rate above 10 percent"
    else:
        verdict = "NOT fully fixed: C is interior but at least one cell is not equivalent"
    md = ["| label | encoder | d* | quantum AUC | RBF AUC | quantum minus RBF [90% patient-cluster] | equivalent (+-0.005) | quantum minus LR | S9 gap |", "|---|---|---|---|---|---|---|---|---|"]
    for _, x in Cc.iterrows():
        md.append(f"| {x.label} | {x.encoder} | {x.d_star} | {x.auc_quantum:.4f} | {x.auc_rbf:.4f} | {fmt(x.gap)} [{fmt(x.lo90)}, {fmt(x.hi90)}] | {'yes' if x.equivalent else 'no'} | {fmt(x.gap_q_logreg)} | {fmt(x.S9_gap)} |")
    emd = ["| kernel | C grid | C edge (either end) | top edge | bottom edge | bandwidth edge | selected C (count) |", "|---|---|---|---|---|---|---|"]
    for _, x in ER[ER.method != "logreg_d_tuned"].iterrows():
        emd.append(f"| {x.method} | {x.C_grid} | {x.C_edge_any:.3f} | {x.C_edge_top:.3f} | {x.C_edge_bottom:.3f} | {x.bw_edge:.3f} | {x.selected_C_counts} |")
    pil = json.load(open(os.path.join(HERE, "pilot_echo.json")))
    pr_ = "; ".join(f"round {l['round']}: C edge q {l['rates']['q']['C']:.2f} r {l['rates']['r']['C']:.2f}, bw edge q {l['rates']['q']['bandwidth']:.2f} r {l['rates']['r']['bandwidth']:.2f}" for l in pil["log"])
    jobs = subprocess.run("sacct -n -X -S 2026-11-10 -u $USER --format=JobID,JobName%20,State%14,Elapsed -P 2>/dev/null | grep -E '\\|F4_'", shell=True, capture_output=True, text=True).stdout.strip()
    amend = open(os.path.join(HERE, "amendments.md")).read() if os.path.exists(os.path.join(HERE, "amendments.md")) else "None. The design in RUNBOOK_F4.md is the design that ran."
    txt = f"""# F4: MIMIC-IV-Echo with the C grid extended until interior

Status: {len(done)} of {len(T)} production tasks finished. Design and fixed reading: `RUNBOOK_F4.md` (committed before any run).

## Outcome
**{verdict}.**

Frozen grids (`grids.json`, pilot on the 32 S9 echo pilot tasks, inner-CV AUC only): quantum bandwidth factors {G['q_bw'][0]:g}..{G['q_bw'][-1]:g} ({len(G['q_bw'])} points), C {G['C_q'][0]}..{G['C_q'][-1]} ({len(G['C_q'])} points); RBF bandwidth {G['r_bw'][0]:g}..{G['r_bw'][-1]:g} ({len(G['r_bw'])} points), C {G['C_r'][0]}..{G['C_r'][-1]} ({len(G['C_r'])} points). Pilot rounds: {pr_}.

## Edge-hit rates over the {len(done)} production tasks
{chr(10).join(emd)}

Tuned logistic regression (reference, grid unchanged from S9): C edge rate {float(L_.bw_edge.mean()):.3f}.

## Quantum against tuned RBF, full pool (d* by the quantum inner-CV AUC)
{chr(10).join(md)}

Equivalent = gap and its 90 percent patient-clustered interval inside +-0.005. Cells equivalent: {int(Cc.equivalent.sum()) if len(Cc) else 0} of {len(Cc)}.

## Amendments
{amend}

## Jobs
{jobs or 'see logs/'}
Per-row scores, caches and the echo cohort stay on the cluster (`_private/`, PhysioNet data); only aggregates are committed.
"""
    open(os.path.join(HERE, "README_F4.md"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
