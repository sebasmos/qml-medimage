#!/usr/bin/env python
"""F4b aggregation: the fixed reading of F4 (../F4/RUNBOOK_F4.md, 'Fixed reading F4') applied unchanged to each variant, then the readings of RUNBOOK_F4b.md.
Same statistics as ../F4/f4_aggregate.py (same bootstrap routine, seed and number of resamples).  Writes aggregates only; nothing under ../F4 is written.
  python f4b_aggregate.py
"""
import json, os, sys
sys.dont_write_bytecode = True
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import f4b_run as F
R, L, B = F.R, F.L, F.B
from s9_aggregate import boot
EQ = 0.005; EDGE = 0.10
KEY = ["method", "label", "encoder", "q", "N", "draw"]


def direction(lo, hi):
    return "quantum ahead" if lo > 0 else ("quantum behind" if hi < 0 else "tie")


def one(v):
    part, grid = F.configure(v)
    T = [t for t in R.tasks() if t[0] == "echo"]
    pj = lambda t: json.load(open(os.path.join(R.PARTS, R.tid(t) + ".json")))
    done = [t for t in T if os.path.exists(os.path.join(R.PARTS, R.tid(t) + ".json"))]
    assert len(done) == len(T) == 80, f"{v}: {len(done)} of {len(T)} tasks"
    G = json.load(open(R.GRIDS))["echo"]
    A = pd.DataFrame([r for t in done for r in pj(t)]); A.insert(0, "variant", v); A.to_csv(os.path.join(HERE, f"all_results_{v}.csv"), index=False)
    er = []
    for m, Cg, bg in (("quantum_tuned", G["C_q"], G["q_bw"]), ("rbf_tuned", G["C_r"], G["r_bw"])):
        S = A[A.method == m]; Cv = S.hyper.str.extract(r"C=([0-9.eE+-]+)")[0].astype(float)
        er.append(dict(variant=v, method=m, n_tasks=len(S), C_grid=f"{Cg[0]}..{Cg[-1]} ({len(Cg)} points)", bw_grid=f"{bg[0]:g}..{bg[-1]:g} ({len(bg)} points)",
                       C_edge_any=float(S.C_edge.mean()), C_edge_top=float((Cv == Cg[-1]).mean()), C_edge_bottom=float((Cv == Cg[0]).mean()),
                       bw_edge=float(S.bw_edge.mean()), bw_lowest_n=int((S.bw_index == 0).sum()), bw_highest_n=int((S.bw_index == len(bg) - 1).sum()),
                       bw_at_or_below_F4_lowest_n=int((S.bw_index <= len(bg) - 11).sum()), bw_new_points_n=int((S.bw_index < len(bg) - 11).sum()),
                       C_top_n=int((Cv == Cg[-1]).sum()), lowest_bw_and_top_C_n=int(((S.bw_index.values == 0) & (Cv.values == Cg[-1])).sum()),
                       selected_C_counts=json.dumps({str(k): int(n) for k, n in Cv.value_counts().sort_index().items()}),
                       selected_bw_index_counts=json.dumps({str(int(k)): int(n) for k, n in S.bw_index.value_counts().sort_index().items()})))
    L_ = A[A.method == "logreg_d_tuned"]
    er.append(dict(variant=v, method="logreg_d_tuned", n_tasks=len(L_), C_grid="1e-5..1e2 (15 points)", C_edge_any=float(L_.bw_edge.mean())))
    ER = pd.DataFrame(er); ER.to_csv(os.path.join(HERE, f"edge_rates_{v}.csv"), index=False)
    out = []
    sc = lambda name, key: np.load(os.path.join(R.SCORES, name + ".npz"))[key]
    get = lambda rows, m, k: [r[k] for r in rows if r["method"] == m][0]
    for lab in R.ECHO_LABELS:
        for m in R.ECHO_MODELS:
            P = np.load(f"{L.ECHO}/echo_{m}.npz"); trp, te = R.echo_split(P["subject"], P["ins"] if lab == "ins" else P["gender"])
            y = P[lab][te]; grp = P["subject"][te]
            for dreq in R.ECHO_DS:
                for N in R.ECHO_NS:
                    dn = [t for t in done if t[1] == lab and t[2] == m and t[3] == dreq and t[4] == N]
                    SQ = [sc(R.tid(t), "quantum_tuned") for t in dn]; SR = [sc(R.tid(t), "rbf_tuned") for t in dn]; SL = [sc(R.tid(t), "logreg_d_tuned") for t in dn]
                    pr = [pj(t) for t in dn]; mean = lambda mm, k: float(np.mean([get(rr, mm, k) for rr in pr]))
                    rec = dict(variant=v, label=lab, encoder=m, d=dreq, N=N, n_draws=len(dn), n_test_rows=len(te), n_test_patients=len(set(grp)), auc_quantum=mean("quantum_tuned", "auc"),
                               auc_rbf=mean("rbf_tuned", "auc"), auc_logreg_d=mean("logreg_d_tuned", "auc"), cv_quantum=mean("quantum_tuned", "cv_auc"), cv_rbf=mean("rbf_tuned", "cv_auc"),
                               edge_quantum_bw=mean("quantum_tuned", "bw_edge"), edge_rbf_bw=mean("rbf_tuned", "bw_edge"), edge_quantum_C=mean("quantum_tuned", "C_edge"), edge_rbf_C=mean("rbf_tuned", "C_edge"),
                               hyper_quantum=" / ".join(get(rr, "quantum_tuned", "hyper") for rr in pr), hyper_rbf=" / ".join(get(rr, "rbf_tuned", "hyper") for rr in pr))
                    pt, lo, hi = boot(y, SQ, SR, groups=grp); rec.update(gap_q_rbf=pt, gap_lo90=lo, gap_hi90=hi)
                    pt, lo, hi = boot(y, SQ, SL, groups=grp); rec.update(gap_q_logreg=pt, gap_q_logreg_lo90=lo, gap_q_logreg_hi90=hi)
                    rec["equivalent"] = bool(abs(rec["gap_q_rbf"]) < EQ and rec["gap_lo90"] > -EQ and rec["gap_hi90"] < EQ)
                    rec["direction"] = direction(rec["gap_lo90"], rec["gap_hi90"])
                    out.append(rec)
    Te = pd.DataFrame(out); Te.to_csv(os.path.join(HERE, f"B_echo_{v}.csv"), index=False)
    cells = []
    for (lab, m), g in Te[Te.N.astype(str) == "full"].groupby(["label", "encoder"]):
        b = g.loc[g.cv_quantum.idxmax()]
        cells.append(dict(variant=v, partition=part, grid=grid, label=lab, encoder=m, d_star=b.d, auc_quantum=b.auc_quantum, auc_rbf=b.auc_rbf, auc_logreg=b.auc_logreg_d, gap=b.gap_q_rbf, lo90=b.gap_lo90,
                          hi90=b.gap_hi90, equivalent=bool(b.equivalent), direction=b.direction, gap_q_logreg=b.gap_q_logreg, gap_q_logreg_lo90=b.gap_q_logreg_lo90, gap_q_logreg_hi90=b.gap_q_logreg_hi90,
                          cv_quantum=b.cv_quantum, cv_rbf=b.cv_rbf, hyper_quantum=b.hyper_quantum, hyper_rbf=b.hyper_rbf, edge_quantum_bw=b.edge_quantum_bw, edge_rbf_bw=b.edge_rbf_bw,
                          edge_quantum_C=b.edge_quantum_C, edge_rbf_C=b.edge_rbf_C))
    Cc = pd.DataFrame(cells); Cc.to_csv(os.path.join(HERE, f"reading_{v}.csv"), index=False)
    return A, ER, Te, Cc


def main():
    res = {v: one(v) for v in F.VARIANTS}
    # Amendment 3: the committed F4 files are read with exact (round-trip) float parsing; the default parser of pandas can be one unit in the last place off
    rc = lambda n: pd.read_csv(os.path.join(F.F4, n), float_precision="round_trip")
    F4A = rc("all_results_F4.csv"); F4R = rc("reading_F4.csv"); F4E = rc("edge_rates_F4.csv"); F4B = rc("B_echo_F4.csv")
    # ---- control: p1g0 against the committed F4 files
    A0 = res["p1g0"][0]; mg = A0.astype({"N": str}).merge(F4A.astype({"N": str}), on=KEY, suffixes=("", "_F4")); assert len(mg) == len(F4A) == 240
    R0 = res["p1g0"][3].merge(F4R, on=["label", "encoder"], suffixes=("", "_F4")); B0 = res["p1g0"][2].astype({"N": str, "d": str}).merge(F4B.astype({"N": str, "d": str}), on=["label", "encoder", "d", "N"], suffixes=("", "_F4"))
    ctl = dict(rows=len(mg), max_abs_diff_auc=float((mg.auc - mg.auc_F4).abs().max()), max_abs_diff_cv_auc=float((mg.cv_auc - mg.cv_auc_F4).abs().max()), hyper_mismatches=int((mg.hyper != mg.hyper_F4).sum()),
               reading_cells=len(R0), reading_max_abs_diff=float(max((R0[c] - R0[c + "_F4"]).abs().max() for c in ("auc_quantum", "auc_rbf", "gap", "lo90", "hi90"))),
               reading_equivalent_mismatches=int((R0.equivalent != R0.equivalent_F4).sum()), B_rows=len(B0),
               B_max_abs_diff=float(max((B0[c] - B0[c + "_F4"]).abs().max() for c in ("gap_q_rbf", "gap_lo90", "gap_hi90", "gap_q_logreg"))))
    # Amendment 3: the same control on the part files themselves (json, no text round trip)
    T = [t for t in R.tasks() if t[0] == "echo"]; pd_ = pm = 0; worst = 0.0
    for t in T:
        new = json.load(open(os.path.join(HERE, "parts", "p1g0", R.tid(t) + ".json"))); old = json.load(open(os.path.join(F.F4PARTS, R.tid(t) + ".json")))
        for a, b in zip(new, old):
            pd_ += 1; d = max(abs(a["auc"] - b["auc"]), abs(a["cv_auc"] - b["cv_auc"]), abs(a["f1"] - b["f1"])); worst = max(worst, d)
            pm += int(a["method"] != b["method"] or a["hyper"] != b["hyper"] or a["bw_index"] != b["bw_index"] or a["n_sv"] != b["n_sv"])
    ctl.update(parts_rows=pd_, parts_max_abs_diff=worst, parts_mismatches=pm)
    ctl["reproduced"] = bool(pd_ == 240 and worst == 0 and pm == 0 and ctl["max_abs_diff_auc"] == 0 and ctl["max_abs_diff_cv_auc"] == 0 and ctl["hyper_mismatches"] == 0 and ctl["reading_max_abs_diff"] == 0 and ctl["B_max_abs_diff"] == 0 and ctl["reading_equivalent_mismatches"] == 0)
    pd.DataFrame([ctl]).to_csv(os.path.join(HERE, "control_vs_F4.csv"), index=False)
    # ---- reading cells of every variant, with the committed F4 rows first
    f4 = F4R.rename(columns={}).copy(); f4.insert(0, "variant", "F4_reported"); f4["partition"] = "p1"; f4["grid"] = "g0"; f4["direction"] = [direction(a, b) for a, b in zip(f4.lo90, f4.hi90)]
    RD = pd.concat([f4[["variant", "partition", "grid", "label", "encoder", "d_star", "auc_quantum", "auc_rbf", "gap", "lo90", "hi90", "equivalent", "direction", "gap_q_logreg"]]] + [res[v][3] for v in F.VARIANTS], ignore_index=True)
    RD.to_csv(os.path.join(HERE, "reading_all_variants.csv"), index=False)
    # ---- summary per variant
    S = []
    f4q = F4E[F4E.method == "quantum_tuned"].iloc[0]; f4r = F4E[F4E.method == "rbf_tuned"].iloc[0]
    S.append(dict(variant="F4_reported", partition="p1", grid="g0", cells_equivalent=int(F4R.equivalent.sum()), cells=len(F4R), equivalent_cells="; ".join(f"{a}|{b}" for a, b, e in zip(F4R.label, F4R.encoder, F4R.equivalent) if e),
                  cells_quantum_ahead=sum(a > 0 for a in F4R.lo90), cells_quantum_behind=sum(b < 0 for b in F4R.hi90), max_abs_gap_cells=float(F4R.gap.abs().max()),
                  C_edge_quantum=float(f4q.C_edge_any), C_edge_rbf=float(f4r.C_edge_any), bw_edge_quantum=float(f4q.bw_edge), bw_edge_rbf=float(f4r.bw_edge),
                  rows32_equivalent=int(((F4B.gap_q_rbf.abs() < EQ) & (F4B.gap_lo90 > -EQ) & (F4B.gap_hi90 < EQ)).sum()), rows32_quantum_ahead=int((F4B.gap_lo90 > 0).sum()), rows32_quantum_behind=int((F4B.gap_hi90 < 0).sum()),
                  rows32_max_abs_gap=float(F4B.gap_q_rbf.abs().max())))
    for v in F.VARIANTS:
        A, ER, Te, Cc = res[v]; q = ER[ER.method == "quantum_tuned"].iloc[0]; r = ER[ER.method == "rbf_tuned"].iloc[0]
        d = A.astype({"N": str}).merge(A0.astype({"N": str}), on=KEY, suffixes=("", "_p1g0"))
        ch = lambda m: d[d.method == m]
        S.append(dict(variant=v, partition=Cc.partition.iloc[0], grid=Cc.grid.iloc[0], cells_equivalent=int(Cc.equivalent.sum()), cells=len(Cc), equivalent_cells="; ".join(f"{a}|{b}" for a, b, e in zip(Cc.label, Cc.encoder, Cc.equivalent) if e),
                      cells_quantum_ahead=int((Cc.lo90 > 0).sum()), cells_quantum_behind=int((Cc.hi90 < 0).sum()), max_abs_gap_cells=float(Cc.gap.abs().max()),
                      C_edge_quantum=float(q.C_edge_any), C_edge_rbf=float(r.C_edge_any), bw_edge_quantum=float(q.bw_edge), bw_edge_rbf=float(r.bw_edge),
                      C_top_n_quantum=int(q.C_top_n), C_top_n_rbf=int(r.C_top_n), bw_lowest_n_quantum=int(q.bw_lowest_n), bw_lowest_n_rbf=int(r.bw_lowest_n), bw_highest_n_quantum=int(q.bw_highest_n), bw_highest_n_rbf=int(r.bw_highest_n),
                      bw_new_points_n_quantum=int(q.bw_new_points_n), bw_new_points_n_rbf=int(r.bw_new_points_n),
                      bw_at_or_below_F4_lowest_n_quantum=int(q.bw_at_or_below_F4_lowest_n), bw_at_or_below_F4_lowest_n_rbf=int(r.bw_at_or_below_F4_lowest_n),
                      lowest_bw_and_top_C_n_quantum=int(q.lowest_bw_and_top_C_n), lowest_bw_and_top_C_n_rbf=int(r.lowest_bw_and_top_C_n),
                      rows32_equivalent=int(Te.equivalent.sum()), rows32_quantum_ahead=int((Te.gap_lo90 > 0).sum()), rows32_quantum_behind=int((Te.gap_hi90 < 0).sum()), rows32_max_abs_gap=float(Te.gap_q_rbf.abs().max()),
                      tasks_other_hyper_than_p1g0_quantum=int((ch("quantum_tuned").hyper != ch("quantum_tuned").hyper_p1g0).sum()), tasks_other_hyper_than_p1g0_rbf=int((ch("rbf_tuned").hyper != ch("rbf_tuned").hyper_p1g0).sum()),
                      mean_auc_change_vs_p1g0_quantum=float((ch("quantum_tuned").auc - ch("quantum_tuned").auc_p1g0).mean()), mean_auc_change_vs_p1g0_rbf=float((ch("rbf_tuned").auc - ch("rbf_tuned").auc_p1g0).mean()),
                      max_abs_auc_change_vs_p1g0_quantum=float((ch("quantum_tuned").auc - ch("quantum_tuned").auc_p1g0).abs().max()), max_abs_auc_change_vs_p1g0_rbf=float((ch("rbf_tuned").auc - ch("rbf_tuned").auc_p1g0).abs().max()),
                      logreg_C_edge=float(ER[ER.method == "logreg_d_tuned"].C_edge_any.iloc[0])))
    SM = pd.DataFrame(S); SM.to_csv(os.path.join(HERE, "summary_variants.csv"), index=False)
    # ---- readings of RUNBOOK_F4b.md
    new = SM[SM.variant.isin(["p2g0", "p1g1", "p2g1"])]; ref = SM[SM.variant == "F4_reported"].iloc[0]
    cnt = sorted(int(x) for x in new.cells_equivalent)
    always = sorted(set.intersection(*[set(x.equivalent_cells.split("; ")) - {""} for _, x in SM.iterrows()])); ever = sorted(set.union(*[set(x.equivalent_cells.split("; ")) - {""} for _, x in SM.iterrows()]))
    r1 = "same count and same cells as F4" if all((x.cells_equivalent == ref.cells_equivalent and x.equivalent_cells == ref.equivalent_cells) for _, x in new.iterrows()) else (
        f"count between {cnt[0]} and {cnt[-1]} of 4 over the three new variants (F4: {int(ref.cells_equivalent)} of 4); the equivalent cells are not the same in every variant: "
        f"equivalent in every variant: {always}; equivalent in at least one: {ever}")
    g1 = SM[SM.variant.isin(["p1g1", "p2g1"])]
    r2 = "bandwidth interior on the extended grid (lowest point in at most 10 percent of tasks, both kernels, both partitions)" if bool(((g1.bw_lowest_n_quantum <= 8) & (g1.bw_lowest_n_rbf <= 8)).all()) else "bandwidth not interior after two more points"
    per = RD.groupby(["label", "encoder"]).direction.agg(lambda s: "quantum ahead" if (s == "quantum ahead").all() else ("quantum behind" if (s == "quantum behind").all() else "tie"))
    r3 = {f"{a}|{b}": d for (a, b), d in per.items()}
    out = dict(control_reproduces_F4=ctl["reproduced"], R1_equivalence_count=r1, R2_bandwidth=r2, R3_direction_per_cell=r3,
               cells_equivalent={x.variant: int(x.cells_equivalent) for _, x in SM.iterrows()},
               all_four_met_in_every_new_variant=bool((new.cells_equivalent == 4).all()), C_edge_at_most_0p10_every_new_variant=bool(((new.C_edge_quantum <= EDGE) & (new.C_edge_rbf <= EDGE)).all()))
    json.dump(out, open(os.path.join(HERE, "reading_F4b.json"), "w"), indent=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(json.dumps(ctl, indent=1)); print(json.dumps(out, indent=1))
    print(RD[["variant", "label", "encoder", "d_star", "auc_quantum", "auc_rbf", "gap", "lo90", "hi90", "equivalent", "direction"]].to_string())
    for _, x in SM.iterrows():
        print(json.dumps({k: (v if not isinstance(v, float) else round(v, 6)) for k, v in x.dropna().items()}, default=str))


if __name__ == "__main__":
    main()
