#!/usr/bin/env python
"""F1 readings and tables from partial_cells_F1.csv, regression_cells_F1.csv, race_counts_F1.csv (aggregates only). Writes readings_F1.md and tables_F1.md."""
import os, pandas as pd
H = os.path.dirname(os.path.abspath(__file__))
P = pd.read_csv(f"{H}/partial_cells_F1.csv"); R = pd.read_csv(f"{H}/regression_cells_F1.csv"); RC = pd.read_csv(f"{H}/race_counts_F1.csv")
out = ["# F1 readings (computed from the CSVs by f1_report.py; thresholds as in RUNBOOK_F1.md)\n"]
tab = ["# F1 tables\n", "## Race counts in the 6,000 test rows (every test row is its own patient)\n", RC.to_markdown(index=False), ""]
def tri(df, key):
    ok_pt = (df.abs_point >= 0.3).all(); ok_lo = (df.lo90 >= 0.3).all()
    return "supported" if ok_pt and ok_lo else ("mixed" if ok_pt else "not supported")
for rd, x in (("F1a", "top_component"), ("F1b", "decision_quantum")):
    out.append(f"## {rd} ({x}, control AP, portable, sex, race)\n")
    for enc in ("rad-dino", "medsiglip"):
        d = P[(P.enc == enc) & (P.x == x) & (P.stat == "p_ctrl_ap_portable_sex_race")]
        out.append(f"* {enc}: {tri(d, x)} (min point {d.abs_point.min():.3f}, min lower bound {d.lo90.min():.3f}, cells with point >= 0.3: {(d.abs_point>=0.3).sum()}/6, with bound >= 0.3: {(d.lo90>=0.3).sum()}/6)")
    out.append("")
    t = P[P.x == x].copy(); t["cell"] = t.q.astype(str) + "/" + t.N.astype(str)
    for s, lab in (("p_ctrl_ap_portable", "control AP + portable (S9b set, retained rows)"), ("p_ctrl_ap_portable_sex_race", "control AP + portable + sex + race"), ("zero_age", "no control")):
        tt = t[t.stat == s]
        tab += [f"## {x}: |partial correlation with age|, {lab}; point [90% clustered bootstrap]\n"]
        rows = []
        for enc in ("rad-dino", "medsiglip"):
            e = tt[tt.enc == enc]; rows.append([enc] + [f"{r.abs_point:.3f} [{r.lo90:.3f}, {r.hi90:.3f}]" for r in e.itertuples()])
        tab += [pd.DataFrame(rows, columns=["encoder"] + list(tt[tt.enc == "rad-dino"].cell)).to_markdown(index=False), ""]
# F1c
out.append("## F1c (age largest partial R2 and >= 0.10, full model with sex, race, view, portable; quantum decision, age linear)\n")
G = ["age", "view", "sex", "race", "portable"]
for variant in ("linear", "poly"):
    for score in ("quantum", "rbf"):
        rows = []
        for enc in ("rad-dino", "medsiglip"):
            for (q, N), d in R[(R.enc == enc) & (R.score == score) & (R.age_term == variant)].groupby(["q", "N"]):
                g = {s: d[d.stat == "partial_r2_" + s].iloc[0] for s in G}
                age = g["age"]; largest = all(age.point > g[s].point for s in G if s != "age")
                rows.append(dict(enc=enc, q=q, N=N, r2_full=float(d[d.stat == "r2_full"].point.iloc[0]), **{f"pR2_{s}": g[s].point for s in G}, age_lo90=age.lo90, age_hi90=age.hi90, age_largest=largest, age_ge_010=age.point >= 0.10, passes=bool(largest and age.point >= 0.10)))
        df = pd.DataFrame(rows)
        tab += [f"## partial R2 of the {score} decision function, age term {variant}\n", df.round(3).to_markdown(index=False), ""]
        if variant == "linear" and score == "quantum":
            for enc in ("rad-dino", "medsiglip"):
                n = int(df[df.enc == enc].passes.sum()); v = "supported" if n == 6 else ("mixed" if n else "not supported")
                e = df[df.enc == enc]; nxt = [G[1:][int(r[[f"pR2_{x}" for x in G[1:]]].values.astype(float).argmax())] for _, r in e.iterrows()]
                out.append(f"* {enc}: {v} ({n}/6 cells pass; age partial R2 {e.pR2_age.min():.3f} to {e.pR2_age.max():.3f}, min lower bound {e.age_lo90.min():.3f}; next largest group per cell: {', '.join(nxt)})")
open(f"{H}/readings_F1.md", "w").write("\n".join(out) + "\n"); open(f"{H}/tables_F1.md", "w").write("\n".join(tab) + "\n")
print("\n".join(out))
