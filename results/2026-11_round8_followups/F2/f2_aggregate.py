#!/usr/bin/env python
"""F2 aggregation (see RUNBOOK_F2.md).  Aggregates only are written next to this file; per-row scores are read in place on the cluster.
  python f2_aggregate.py f2a                       reading F2a from parts/*.json
  python f2_aggregate.py disagree --prec c64|c128  S8 R5 statistics (s8_aggregate.job_dis) and S9b pooled statistics (s9b_cpu.run_disagree) on the chosen score set
  python f2_aggregate.py report                    reading F2b (both precisions, reproduction gate, verdict changes), writes readings_F2.md
c64 = the stored S8 scores (reproduction gate), c128 = the F2 refit scores (RBF scores identical in both)."""
import glob, json, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PAR = os.path.join(REPO, "results", "2026-11_method_interpretability"); S9B = os.path.join(PAR, "S9b")
sys.path.insert(0, S9B); sys.path.insert(0, PAR); sys.path.insert(0, REPO)
ENCS = ["rad-dino", "medsiglip"]; QS = [8, 12, 16]; NS = [2000, 8000]; DRAWS = 5
CELLS = [(e, q, n) for e in ENCS for q in QS for n in NS]
RACE = ["white", "black", "hispanic", "asian", "other"]; SHARES = ["sex_f"] + RACE + ["ap", "portable"]


def cellrule(vals):
    vals = list(vals)
    return "supported" if all(vals) and len(vals) == 6 else ("not supported" if not any(vals) else "mixed")


# ------------------------------------------------------------------ F2a
def f2a():
    rows = [json.load(open(p)) for p in sorted(glob.glob(f"{HERE}/parts/Q_*.json"))]
    D = pd.DataFrame(rows).sort_values(["enc", "q", "N", "d"]); D["pass_auc"] = D.auc_diff.abs() <= 5e-4; D["pass_flip"] = D.sign_flip_share <= 0.005; D["pass_jaccard"] = D.jaccard >= 0.8
    D["pass_all"] = D.pass_auc & D.pass_flip & D.pass_jaccard; D["gate_ok"] = D.gate_c128_vs_s5 <= 5e-4
    keep = ["enc", "q", "N", "d", "prec", "auc_c128", "auc_c64", "auc_s5", "auc_diff", "gate_c128_vs_s5", "gate_ok", "sign_flip_share", "max_abs_dec_diff", "corr", "set_c64", "set_c128", "set_inter", "set_union",
            "jaccard", "both_empty", "pass_auc", "pass_flip", "pass_jaccard", "pass_all", "sec"]
    D[keep].to_csv(f"{HERE}/f2a_tasks.csv", index=False)
    out = ["# F2a: is complex64 adequate (fixed in RUNBOOK_F2.md)", "", f"Tasks completed: {len(D)} of 60.", ""]
    n = len(D)
    out += [f"* All three conditions: {int(D.pass_all.sum())} of {n} tasks pass.",
            f"* |AUC(c128) - AUC(c64)| <= 5e-4: {int(D.pass_auc.sum())} of {n} (largest {D.auc_diff.abs().max():.2e}).",
            f"* Decision-sign flips <= 0.5 percent: {int(D.pass_flip.sum())} of {n} (largest {100*D.sign_flip_share.max():.3f} percent).",
            f"* Jaccard of the disagreement sets >= 0.8: {int(D.pass_jaccard.sum())} of {n} (smallest {D.jaccard.min():.3f}; both sets empty in {int(D.both_empty.sum())} tasks).",
            f"* Gate |AUC(c128) - S5 AUC| <= 5e-4: {int(D.gate_ok.sum())} of {n} (largest {D.gate_c128_vs_s5.max():.2e}).",
            f"* Verdict: complex64 is {'ADEQUATE for all 60 tasks' if (n == 60 and D.pass_all.all()) else 'NOT adequate overall (not all 60 tasks pass)'}.", ""]
    out += ["## By encoder", ""]
    for e in ENCS:
        s = D[D.enc == e]; out.append(f"* {e}: {int(s.pass_all.sum())} of {len(s)} pass (AUC {int(s.pass_auc.sum())}, flips {int(s.pass_flip.sum())}, Jaccard {int(s.pass_jaccard.sum())})")
    out += ["", "## By (encoder, q, N) cell, passing tasks of 5 draws", ""]
    for (e, q, N) in CELLS:
        s = D[(D.enc == e) & (D.q == q) & (D.N == N)]
        out.append(f"* {e} q={q} N={N}: {int(s.pass_all.sum())} of {len(s)}; max |AUC diff| {s.auc_diff.abs().max():.1e}, max flips {100*s.sign_flip_share.max():.3f} percent, min Jaccard {s.jaccard.min():.3f}, set sizes c64 {s.set_c64.min()} to {s.set_c64.max()}")
    F = D[~D.pass_all]
    out += ["", f"## Failing tasks ({len(F)})", ""]
    if not len(F): out.append("None.")
    for _, r in F.iterrows():
        why = [k for k, v in (("AUC", r.pass_auc), ("flips", r.pass_flip), ("Jaccard", r.pass_jaccard)) if not v]
        out.append(f"* {r.enc} q={r.q} N={r.N} draw {r.d}: fails {', '.join(why)}; AUC diff {r.auc_diff:+.2e}, flips {100*r.sign_flip_share:.3f} percent, Jaccard {r.jaccard:.3f} (sets {r.set_c64} and {r.set_c128}, overlap {r.set_inter})")
    open(f"{HERE}/readings_F2a.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))


# ------------------------------------------------------------------ disagreement statistics on one score set
def disagree(prec):
    import s8_lib as L
    base = L.W8; sub = os.path.join(base, "f2" if prec == "c128" else "f2c64")
    os.makedirs(sub, exist_ok=True)
    for nm, tgt in (("meta.npz", os.path.join(base, "meta.npz")),) + ((("scores", os.path.join(base, "scores")),) if prec == "c64" else ()):
        p = os.path.join(sub, nm)
        if not os.path.lexists(p): os.symlink(tgt, p)
    if prec == "c128" and not os.path.lexists(os.path.join(sub, "scores")): raise SystemExit("run the F2 tasks first")
    L.W8 = sub                                                                       # all later imports read meta and scores from this folder
    sys.argv = [sys.argv[0]]                                                         # s8_aggregate parses --boot at import: keep its default (the original run)
    import s8_aggregate as A
    A.have = lambda *a: True
    rows = [A.job_dis(c) for c in CELLS]
    out = f"{HERE}/disagree_{prec}"; os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{out}/r5_disagreement.csv", index=False); print("r5 done", prec, flush=True)
    import s9b_cpu as S9
    S9.HERE = out
    S9.run_disagree(1000)
    print("pooled done", prec, flush=True)


# ------------------------------------------------------------------ F2b
def r5_flags(x, keys):
    return [f for f in keys if abs(x["d_" + f]) >= 0.05 and (x["d_" + f + "_lo90"] > 0 or x["d_" + f + "_hi90"] < 0)]


def r5_table(D):
    rows = []
    for _, x in D.iterrows():
        fl = r5_flags(x, SHARES); fr = r5_flags(x, ["sex_f"] + RACE)
        rows.append(dict(enc=x.enc, q=x.q, N=x.N, size=x["size"], smd_age=x.smd_age, smd_lo=x.smd_age_lo90, smd_hi=x.smd_age_hi90, flags=",".join(fl) or "none", flags_age_sex_race=",".join(fr) or "none",
                         R5=bool(abs(x.smd_age) >= 0.2 or fl), R5_age_sex_race=bool(abs(x.smd_age) >= 0.2 or fr)))
    return pd.DataFrame(rows)


def d1_table(G):
    G = G.copy(); G["D1"] = (G.pooled_size >= 300) & (G.smd_age.abs() >= 0.2) & ((G.smd_age_lo90 > 0) | (G.smd_age_hi90 < 0)) & (G.ks_age > G.ks_null95)
    return G


def maxdiff(a, b):
    m = a.merge(b, on=["enc", "q", "N"], suffixes=("_a", "_b")); worst = 0.0; col = ""
    for c in a.columns:
        if c in ("enc", "q", "N") or not np.issubdtype(a[c].dtype, np.number) or c + "_b" not in m: continue
        v = np.abs(m[c + "_a"].astype(float) - m[c + "_b"].astype(float)).max()
        if v > worst: worst, col = float(v), c
    return worst, col


def report():
    r = {p: pd.read_csv(f"{HERE}/disagree_{p}/r5_disagreement.csv") for p in ("c64", "c128")}; g = {p: pd.read_csv(f"{HERE}/disagree_{p}/disagree_cells.csv") for p in ("c64", "c128")}
    out = ["# F2b: do the disagreement verdicts change with complex128 (fixed in RUNBOOK_F2.md)", ""]
    # reproduction gate
    s8 = pd.read_csv(f"{PAR}/disagreement.csv"); s9 = pd.read_csv(f"{S9B}/disagree_cells.csv")
    w8, c8 = maxdiff(r["c64"], s8.rename(columns={"size": "size"})); w9, c9 = maxdiff(g["c64"], s9)
    out += ["## Reproduction gate (new code on the stored complex64 scores against the stored tables)", "",
            f"* S8 `disagreement.csv`: largest absolute difference over all numeric columns {w8:.2e} (column {c8}); gate 1e-9: {'met' if w8 <= 1e-9 else 'NOT met'}.",
            f"* S9b `disagree_cells.csv`: largest absolute difference {w9:.2e} (column {c9}); gate 1e-9: {'met' if w9 <= 1e-9 else 'NOT met'}.", ""]
    # R5
    T = {p: r5_table(r[p]) for p in r}; stored = pd.read_csv(f"{PAR}/readings_cells.csv"); stored = stored[stored.reading == "R5"]
    out += ["## (i) S8 R5: disagreement set differs (|age SMD| >= 0.2 or a share gap >= 5 points with interval excluding 0)", ""]
    ch = []
    for key, lab in (("R5", "all shares (S8 rule)"), ("R5_age_sex_race", "age, sex, race only (sensitivity, view and portable removed)")):
        out.append(f"### Version: {lab}")
        for e in ENCS:
            v = {p: cellrule(T[p][T[p].enc == e][key]) for p in T}; n = {p: int(T[p][T[p].enc == e][key].sum()) for p in T}
            extra = ""
            if key == "R5": sv = stored[stored.enc == e].holds; extra = f"; S8 stored: {cellrule(sv)} ({int(sv.sum())} of 6)"
            out.append(f"* {e}: complex64 {v['c64']} ({n['c64']} of 6), complex128 {v['c128']} ({n['c128']} of 6){extra}; verdict {'CHANGES' if v['c64'] != v['c128'] else 'unchanged'}")
            if v["c64"] != v["c128"]: ch.append(f"R5 {key} {e}")
        for (e, q, N) in CELLS:
            a = T["c64"][(T["c64"].enc == e) & (T["c64"].q == q) & (T["c64"].N == N)].iloc[0]; b = T["c128"][(T["c128"].enc == e) & (T["c128"].q == q) & (T["c128"].N == N)].iloc[0]
            flag = "  <-- cell flips" if a[key] != b[key] else ""
            out.append(f"  - {e} q={q} N={N}: c64 {'YES' if a[key] else 'no'} (age SMD {a.smd_age:+.3f}; {a['flags' if key == 'R5' else 'flags_age_sex_race']}; size {a['size']:.4f}); c128 {'YES' if b[key] else 'no'} (age SMD {b.smd_age:+.3f}; {b['flags' if key == 'R5' else 'flags_age_sex_race']}; size {b['size']:.4f}){flag}")
            if a[key] != b[key]: ch.append(f"R5 {key} cell {e} q={q} N={N}")
        out.append("")
    # R-D1
    Dd = {p: d1_table(g[p]) for p in g}
    out += ["## (ii) S9b R-D1 stricter age test, pooled over 5 draws (size >= 300, |SMD| >= 0.2 with interval excluding 0, KS above its permutation-null 95th percentile)", ""]
    for e in ENCS:
        v = {p: cellrule(Dd[p][Dd[p].enc == e].D1) for p in Dd}; n = {p: int(Dd[p][Dd[p].enc == e].D1.sum()) for p in Dd}
        out.append(f"* {e}: complex64 {v['c64']} ({n['c64']} of 6), complex128 {v['c128']} ({n['c128']} of 6); S9b stored: {'mixed (1 of 6)' if e == 'medsiglip' else 'not supported (0 of 6)'}; verdict {'CHANGES' if v['c64'] != v['c128'] else 'unchanged'}")
        if v["c64"] != v["c128"]: ch.append(f"R-D1 {e}")
    for (e, q, N) in CELLS:
        a = Dd["c64"][(Dd["c64"].enc == e) & (Dd["c64"].q == q) & (Dd["c64"].N == N)].iloc[0]; b = Dd["c128"][(Dd["c128"].enc == e) & (Dd["c128"].q == q) & (Dd["c128"].N == N)].iloc[0]
        flag = "  <-- cell flips" if a.D1 != b.D1 else ""
        out.append(f"  - {e} q={q} N={N}: c64 {'YES' if a.D1 else 'no'} (pooled size {int(a.pooled_size)}, age SMD {a.smd_age:+.3f} [{a.smd_age_lo90:+.3f}, {a.smd_age_hi90:+.3f}], KS {a.ks_age:.3f} vs null {a.ks_null95:.3f}); "
                   f"c128 {'YES' if b.D1 else 'no'} (pooled size {int(b.pooled_size)}, age SMD {b.smd_age:+.3f} [{b.smd_age_lo90:+.3f}, {b.smd_age_hi90:+.3f}], KS {b.ks_age:.3f} vs null {b.ks_null95:.3f}){flag}")
        if a.D1 != b.D1: ch.append(f"R-D1 cell {e} q={q} N={N}")
    out += ["", "## Summary", "", f"* Encoder-level verdict changes or cell flips: {len(ch)}" + ("; " + "; ".join(ch) if ch else " (none)")]
    open(f"{HERE}/readings_F2b.md", "w").write("\n".join(out) + "\n")
    pd.concat([T[p].assign(prec=p) for p in T]).to_csv(f"{HERE}/f2b_r5_cells.csv", index=False)
    pd.concat([Dd[p].assign(prec=p) for p in Dd]).to_csv(f"{HERE}/f2b_rd1_cells.csv", index=False)
    print("\n".join(out))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "f2a": f2a()
    elif cmd == "disagree": disagree(sys.argv[sys.argv.index("--prec") + 1])
    else: report()
