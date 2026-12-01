#!/usr/bin/env python
"""S8 aggregation: parts/*.json and private per-row scores -> aggregate CSVs, readings, figures.  Runs on the cluster (per-row scores never leave it);
every output file contains aggregates only.  python s8_aggregate.py [--boot B]"""
import glob, json, os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
import s5_lib as L5, s8_lib as L
from scipy.stats import rankdata
ENCS = ["rad-dino", "medsiglip"]; QS = [8, 12, 16]; NS = [2000, 8000]; DRAWS = range(5)
B = int(sys.argv[sys.argv.index("--boot") + 1]) if "--boot" in sys.argv else 1000
OUT = HERE
SRC = {"quantum": ("F", "dq"), "rbf": ("F", "dr"), "lr": ("F", "dl"), "age": ("F", "ref_age"), "age_sex": ("F", "ref_age_sex"), "meta_all": ("F", "ref_meta_all"),
       "lr_all": ("P", "lr_all"), "lr_single": ("P", "lr_single"), "lr_pair": ("P", "lr_pair"), "pqk_rbf": ("P", "pqk_rbf"), "nocx": ("P", "nocx")}
CONTRASTS = [("quantum", "age"), ("quantum", "age_sex"), ("quantum", "meta_all"), ("quantum", "rbf"), ("quantum", "lr"), ("quantum", "nocx"),
             ("lr_all", "lr_single"), ("lr_pair", "lr_single"), ("quantum", "lr_all"), ("pqk_rbf", "lr_all")]
CELLS = [(e, q, n) for e in ENCS for q in QS for n in NS]
SC = os.path.join(L.W8, "scores")


def tid(*a):
    return "_".join(str(x) for x in a)


def load_part(st, e, q, n, d):
    p = f"{HERE}/parts/{tid(st, e, q, n, d)}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def scores(st, e, q, n, d, key):
    return np.load(f"{SC}/{tid(st, e, q, n, d)}.npz")[key]


def cell_y():
    s = np.load(f"{L5.WORK}/split.npz"); p = np.load(f"{L5.WORK}/pool_rad-dino.npz")
    return s["test"], p["y"][s["test"]]


TE, YTE = cell_y(); META = L.load_meta(); MT = L.meta_matrix(META, TE)


def have(e, q, n):
    return all(os.path.exists(f"{SC}/{tid('F', e, q, n, d)}.npz") and os.path.exists(f"{SC}/{tid('P', e, q, n, d)}.npz") for d in DRAWS)


def job_gap(a):
    e, q, n, na, nb = a
    if not have(e, q, n): return None
    Sa = np.stack([scores(*SRC[na][:1], e, q, n, d, SRC[na][1]) for d in DRAWS]); Sb = np.stack([scores(*SRC[nb][:1], e, q, n, d, SRC[nb][1]) for d in DRAWS])
    pt, lo, hi, _ = L5.boot_gap(YTE, Sa, Sb, B=B, seed=0)
    return dict(enc=e, q=q, N=n, a=na, b=nb, auc_a=float(np.mean([L.auc(YTE, s) for s in Sa])), auc_b=float(np.mean([L.auc(YTE, s) for s in Sb])), gap=pt, lo90=lo, hi90=hi)


def boot_mean(stat_fn, n, B, seed=1):
    rs = np.random.RandomState(seed); pt = stat_fn(np.arange(n)); reps = np.array([stat_fn(rs.randint(0, n, n)) for _ in range(B)])
    return pt, float(np.nanpercentile(reps, 5)), float(np.nanpercentile(reps, 95))


def job_ent(a):
    e, q, n = a
    if not have(e, q, n): return None
    ent = np.stack([scores("F", e, q, n, d, "ent") for d in DRAWS]); dq = np.stack([scores("F", e, q, n, d, "dq") for d in DRAWS])
    def rho(ix): return float(np.mean([L.spearman(ent[d][ix], np.abs(dq[d][ix])) for d in range(5)]))
    def aucerr(ix):
        r = []
        for d in range(5):
            err = ((dq[d][ix] > 0).astype(int) != YTE[ix]).astype(int)
            r.append(L.auc(err, ent[d][ix]) if 0 < err.sum() < len(err) else np.nan)
        return float(np.nanmean(r))
    r0, rlo, rhi = boot_mean(rho, len(YTE), min(B, 300)); a0, alo, ahi = boot_mean(aucerr, len(YTE), min(B, 300))
    tert = []
    for d in range(5):
        cut = np.quantile(ent[d], [1 / 3, 2 / 3]); g = np.digitize(ent[d], cut); err = ((dq[d] > 0).astype(int) != YTE).astype(int)
        tert.append([float(err[g == t].mean()) for t in range(3)] + [float(np.abs(dq[d])[g == t].mean()) for t in range(3)])
    tm = np.mean(tert, 0)
    dec = []
    for d in range(5):
        g = np.minimum((rankdata(ent[d]) - 1) * 10 // len(ent[d]), 9).astype(int); err = ((dq[d] > 0).astype(int) != YTE).astype(int)
        dec.append([float(np.abs(dq[d])[g == t].mean()) for t in range(10)] + [float(err[g == t].mean()) for t in range(10)])
    dm = np.mean(dec, 0)
    return dict(enc=e, q=q, N=n, rho_margin=r0, rho_lo90=rlo, rho_hi90=rhi, auc_ent_error=a0, auc_lo90=alo, auc_hi90=ahi,
                err_t1=tm[0], err_t2=tm[1], err_t3=tm[2], margin_t1=tm[3], margin_t2=tm[4], margin_t3=tm[5], deciles_margin=dm[:10].tolist(), deciles_error=dm[10:].tolist())


def job_dis(a):
    e, q, n = a
    if not have(e, q, n): return None
    dq = np.stack([scores("F", e, q, n, d, "dq") for d in DRAWS]); dr = np.stack([scores("F", e, q, n, d, "dr") for d in DRAWS])
    dis = (dq > 0) != (dr > 0)
    feats = ["sex_f", "white", "black", "hispanic", "asian", "other", "ap", "portable"]
    def stats(ix):
        out = {}; sz = []; smd = []; share = {f: [] for f in feats}; y_ = YTE[ix]; ag = MT["age"][ix]
        for d in range(5):
            m = dis[d][ix]
            if m.sum() < 5 or (~m).sum() < 5: continue
            sz.append(m.mean()); sd = np.sqrt((ag[m].var() + ag[~m].var()) / 2); smd.append((ag[m].mean() - ag[~m].mean()) / sd)
            for f in feats: share[f].append(MT[f][ix][m].mean() - MT[f][ix][~m].mean())
        out["size"] = np.mean(sz); out["smd_age"] = np.mean(smd)
        for f in feats: out["d_" + f] = np.mean(share[f])
        return out
    n_ = len(YTE); pt = stats(np.arange(n_)); rs = np.random.RandomState(3); reps = [stats(rs.randint(0, n_, n_)) for _ in range(min(B, 300))]
    row = dict(enc=e, q=q, N=n)
    for k in pt:
        v = np.array([r[k] for r in reps]); row[k] = float(pt[k]); row[k + "_lo90"] = float(np.percentile(v, 5)); row[k + "_hi90"] = float(np.percentile(v, 95))
    # levels inside the set (draw mean), for the report
    ag = MT["age"]; row["age_mean_dis"] = float(np.mean([ag[dis[d]].mean() for d in range(5)])); row["age_mean_agree"] = float(np.mean([ag[~dis[d]].mean() for d in range(5)]))
    row["age_median_dis"] = float(np.mean([np.median(ag[dis[d]]) for d in range(5)])); row["age_ge65_dis"] = float(np.mean([(ag[dis[d]] >= 65).mean() for d in range(5)]))
    row["age_ge65_all"] = float((ag >= 65).mean()); row["private_dis"] = float(np.mean([YTE[dis[d]].mean() for d in range(5)]))
    for nm, dd in (("quantum", dq), ("rbf", dr)):
        row["acc_" + nm + "_in_set"] = float(np.mean([((dd[d][dis[d]] > 0).astype(int) == YTE[dis[d]]).mean() for d in range(5)]))
    for f in feats:
        row["lvl_" + f + "_dis"] = float(np.mean([MT[f][dis[d]].mean() for d in range(5)])); row["lvl_" + f + "_all"] = float(MT[f].mean())
    return row


def spearman_vec(a, b):
    return L.spearman(np.asarray(a), np.asarray(b))


def main():
    P = {(st, e, q, n, d): load_part(st, e, q, n, d) for st in "FP" for e in ENCS for q in QS for n in NS for d in DRAWS}
    P = {k: v for k, v in P.items() if v is not None}
    print("parts", len(P), flush=True)
    # ---- gates
    g = [dict(stage=k[0], enc=k[1], q=k[2], N=k[3], d=k[4], **({f"gate_{m}": v["gate"][m] for m in v["gate"]} | {"gate_ok": v["gate_ok"]} if k[0] == "F" else {"gate_pauli_vs_mps": v["gate_pauli_vs_mps"]})) for k, v in P.items()]
    pd.DataFrame(g).to_csv(f"{OUT}/gates.csv", index=False)
    # ---- AUC cells
    rows = []
    for (e, q, n) in CELLS:
        F = [P.get(("F", e, q, n, d)) for d in DRAWS]; Pp = [P.get(("P", e, q, n, d)) for d in DRAWS]
        if any(x is None for x in F + Pp): continue
        r = dict(enc=e, q=q, N=n)
        for m in ("quantum", "rbf", "lr", "ref_age", "ref_age_sex", "ref_meta_all"): r["auc_" + m] = np.mean([x["auc"][m] for x in F]); r["sd_" + m] = np.std([x["auc"][m] for x in F])
        for m in ("lr_all", "lr_single", "lr_pair", "pqk_rbf", "nocx"): r["auc_" + m] = np.mean([x["res"][m]["auc"] for x in Pp]); r["sd_" + m] = np.std([x["res"][m]["auc"] for x in Pp])
        r["gate_max"] = max(max(x["gate"].values()) for x in F); r["beta_mean"] = np.mean([x["beta"] for x in F])
        rows.append(r)
    A = pd.DataFrame(rows); A.to_csv(f"{OUT}/auc_cells.csv", index=False)
    # ---- importance per qubit
    rows = []
    for (e, q, n) in CELLS:
        F = [P.get(("F", e, q, n, d)) for d in DRAWS]
        if any(x is None for x in F): continue
        for m in ("quantum", "rbf", "lr"):
            for k in range(q):
                r = dict(enc=e, q=q, N=n, model=m, qubit=k)
                for key in ("pi", "occ", "shap"): v = [x["imp"][m][key][k] for x in F]; r[key] = np.mean(v); r[key + "_sd"] = np.std(v)
                r["shap_se_perm"] = float(np.mean([x["imp"][m]["shap_se"][k] for x in F]))
                rows.append(r)
    I = pd.DataFrame(rows)
    if len(I):
        I["shap_share"] = I.groupby(["enc", "q", "N", "model"]).shap.transform(lambda s: s / s.sum()); I["pi_share"] = I.groupby(["enc", "q", "N", "model"]).pi.transform(lambda s: s.clip(lower=0) / max(s.clip(lower=0).sum(), 1e-12))
    I.to_csv(f"{OUT}/importance_qubit.csv", index=False)
    # ---- components and metadata
    rows = []
    for (e, q, n) in CELLS:
        F = [P.get(("F", e, q, n, d)) for d in DRAWS]
        if any(x is None for x in F): continue
        for k in range(q):
            r = dict(enc=e, q=q, N=n, qubit=k, evr=np.mean([x["comp"]["evr"][k] for x in F]))
            for key in F[0]["comp"]:
                if key != "evr": r["abs_" + key] = np.mean([abs(x["comp"][key][k]) for x in F])
            rows.append(r)
    C = pd.DataFrame(rows); C.to_csv(f"{OUT}/components_meta.csv", index=False)
    # ---- explicit feature map
    rows_t, rows_q = [], []
    for (e, q, n) in CELLS:
        Pp = [P.get(("P", e, q, n, d)) for d in DRAWS]
        if any(x is None for x in Pp): continue
        for t, nm in enumerate(L.TYPES):
            rows_t.append(dict(enc=e, q=q, N=n, type=nm, coef_share=np.mean([x["coef_type_share"][t] for x in Pp]), perm_pi=np.mean([x["perm_type_pi"][t] for x in Pp])))
        for k in range(q):
            rows_q.append(dict(enc=e, q=q, N=n, qubit=k, coef_share=np.mean([x["coef_qubit_share"][k] for x in Pp]), perm_pi=np.mean([x["perm_qubit_pi"][k] for x in Pp]),
                               nocx_negl_share=np.mean([x["nocx_negl_share"][k] for x in Pp]), nocx_shap=np.mean([x["nocx_imp"]["shap"][k] for x in Pp]), nocx_pi=np.mean([x["nocx_imp"]["pi"][k] for x in Pp])))
    PT = pd.DataFrame(rows_t); PQ = pd.DataFrame(rows_q); PT.to_csv(f"{OUT}/pauli_type_importance.csv", index=False); PQ.to_csv(f"{OUT}/pauli_qubit_importance.csv", index=False)
    # ---- entanglement summary, spectra, strata, factorisation
    rows = []
    for (e, q, n) in CELLS:
        F = [P.get(("F", e, q, n, d)) for d in DRAWS]
        if any(x is None for x in F): continue
        r = dict(enc=e, q=q, N=n)
        for key in F[0]["ent"]: r["ent_" + key] = np.mean([x["ent"][key] for x in F])
        for m in ("quantum", "rbf"):
            for key in ("eff_rank", "top10_mass", "top1_mass", "n_above_1e6"): r[f"spec_{m}_{key}"] = np.mean([x["spec"][m][key] for x in F])
        for s in ("lt65", "ge65"):
            for key in F[0]["strata"][s]: r[f"{s}_{key}"] = np.mean([x["strata"][s].get(key, np.nan) for x in F])
        for m in ("quantum", "rbf", "lr"): r["rho_dec_age_" + m] = np.mean([x["rho_dec_age"][m] for x in F])
        rows.append(r)
    EN = pd.DataFrame(rows); EN.to_csv(f"{OUT}/entanglement_spectrum_strata.csv", index=False)
    rows = []
    for e in ENCS:
        T = load_part("T", e, 8, 2000, 0)
        if T:
            for k, v in T["res"].items(): rows.append(dict(enc=e, kernel_beta=k, **v))
    FT = pd.DataFrame(rows); FT.to_csv(f"{OUT}/factorisation_test.csv", index=False)
    # ---- bootstrap jobs (cluster only)
    with Pool(8) as pool:
        gaps = [r for r in pool.map(job_gap, [(e, q, n, a, b) for (e, q, n) in CELLS for a, b in CONTRASTS]) if r]
        ents = [r for r in pool.map(job_ent, CELLS) if r]; diss = [r for r in pool.map(job_dis, CELLS) if r]
    G = pd.DataFrame(gaps); G.to_csv(f"{OUT}/contrasts.csv", index=False)
    pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("deciles")} for r in ents]).to_csv(f"{OUT}/entropy_margin.csv", index=False)
    pd.DataFrame([{**{"enc": r["enc"], "q": r["q"], "N": r["N"]}, **{f"margin_dec{i}": r["deciles_margin"][i] for i in range(10)}, **{f"error_dec{i}": r["deciles_error"][i] for i in range(10)}} for r in ents]).to_csv(f"{OUT}/entropy_deciles.csv", index=False)
    D = pd.DataFrame(diss); D.to_csv(f"{OUT}/disagreement.csv", index=False)
    # ---- agreement (R1) with control
    rows = []
    for (e, q, n) in CELLS:
        s = I[(I.enc == e) & (I.q == q) & (I.N == n)] if len(I) else I
        if not len(s): continue
        v = {m: s[s.model == m].sort_values("qubit") for m in ("quantum", "rbf", "lr")}
        r = dict(enc=e, q=q, N=n)
        for key in ("pi", "shap"):
            r[f"sp_{key}_q_rbf"] = spearman_vec(v["quantum"][key], v["rbf"][key]); r[f"sp_{key}_q_lr"] = spearman_vec(v["quantum"][key], v["lr"][key]); r[f"sp_{key}_rbf_lr"] = spearman_vec(v["rbf"][key], v["lr"][key])
            for m in ("quantum", "rbf", "lr"): r[f"sp_{key}_{m}_vs_component_rank"] = spearman_vec(v[m][key], -np.arange(q))
        rows.append(r)
    AG = pd.DataFrame(rows); AG.to_csv(f"{OUT}/agreement.csv", index=False)
    # ---- fixed readings
    R = []
    def cellrule(vals):
        return "supported" if all(vals) and len(vals) == 6 else ("not supported" if not any(vals) else "mixed") if len(vals) == 6 else f"incomplete ({len(vals)} of 6 cells)"
    def add(rid, e, q, n, holds, detail): R.append(dict(reading=rid, enc=e, q=q, N=n, holds=bool(holds), detail=detail))
    for (e, q, n) in CELLS:
        F = [P.get(("F", e, q, n, d)) for d in DRAWS]; Pp = [P.get(("P", e, q, n, d)) for d in DRAWS]
        if any(x is None for x in F + Pp): continue
        a = AG[(AG.enc == e) & (AG.q == q) & (AG.N == n)].iloc[0]; add("R1", e, q, n, a.sp_pi_q_rbf >= 0.8, f"Spearman PI quantum vs RBF {a.sp_pi_q_rbf:.3f}; vs LR {a.sp_pi_q_lr:.3f}; control quantum vs component rank {a.sp_pi_quantum_vs_component_rank:.3f}")
        tops = [int(np.argmax(x["imp"]["quantum"]["shap"])) for x in F]; rho_top = np.mean([abs(x["comp"]["rho_age"][t]) for x, t in zip(F, tops)])
        au = A[(A.enc == e) & (A.q == q) & (A.N == n)].iloc[0]; dd = au.auc_quantum - au.auc_ref_age
        add("R3", e, q, n, rho_top >= 0.3 or abs(dd) <= 0.02, f"top-component |rho_age| {rho_top:.3f}; AUC quantum {au.auc_quantum:.4f} age-only {au.auc_ref_age:.4f} diff {dd:+.4f}")
        shv = np.mean([x["imp"]["quantum"]["shap"] for x in F], 0); top3 = np.sort(shv)[::-1][:3].sum() / shv.sum()
        add("R4", e, q, n, top3 >= 0.5, f"top-3 SHAP share {top3:.3f} (uniform {3/q:.3f})")
        gp = lambda a_, b_: G[(G.enc == e) & (G.q == q) & (G.N == n) & (G.a == a_) & (G.b == b_)]
        x = gp("lr_all", "lr_single")
        if len(x): x = x.iloc[0]; add("R7", e, q, n, x.gap > 0.005 and x.lo90 > 0, f"LR_ALL minus LR_SINGLE {x.gap:+.4f} [{x.lo90:+.4f}, {x.hi90:+.4f}]")
        x = gp("quantum", "nocx")
        if len(x): x = x.iloc[0]; add("R8", e, q, n, x.gap > 0.005 and x.lo90 > 0, f"entangled minus noCX {x.gap:+.4f} [{x.lo90:+.4f}, {x.hi90:+.4f}]")
        x = D[(D.enc == e) & (D.q == q) & (D.N == n)]
        if len(x):
            x = x.iloc[0]; fl = [f for f in ("sex_f", "white", "black", "hispanic", "asian", "other", "ap", "portable") if abs(x["d_" + f]) >= 0.05 and (x["d_" + f + "_lo90"] > 0 or x["d_" + f + "_hi90"] < 0)]
            add("R5", e, q, n, abs(x.smd_age) >= 0.2 or len(fl) > 0, f"age SMD {x.smd_age:+.3f} [{x.smd_age_lo90:+.3f}, {x.smd_age_hi90:+.3f}]; share gaps >= 5 points: {','.join(fl) or 'none'}; set size {x['size']:.3f}")
        x = [r for r in ents if (r["enc"], r["q"], r["N"]) == (e, q, n)]
        if x: x = x[0]; add("R6", e, q, n, abs(x["rho_margin"]) >= 0.1 and (x["rho_lo90"] > 0 or x["rho_hi90"] < 0), f"Spearman(entropy, |decision|) {x['rho_margin']:+.3f} [{x['rho_lo90']:+.3f}, {x['rho_hi90']:+.3f}]")
    for e in ENCS:
        T = load_part("T", e, 8, 2000, 0)
        if T:
            mx = max(v["max"] for k, v in T["res"].items() if k.startswith("entangled")); add("R2", e, 8, 2000, mx <= 1e-6, f"max relative violation entangled {mx:.3e}; noCX " + f"{max(v['max'] for k, v in T['res'].items() if k.startswith('nocx')):.3e}")
    RD = pd.DataFrame(R); RD.to_csv(f"{OUT}/readings_cells.csv", index=False)
    lines = ["# S8 readings (fixed in RUNBOOK_S8.md)", "", "Per reading and encoder: supported = holds in all 6 (q, N) cells, mixed = some, not supported = none.", ""]
    for rid in ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"):
        s = RD[RD.reading == rid]
        if not len(s): continue
        lines.append(f"## {rid}")
        for e in ENCS:
            se = s[s.enc == e]; lines.append(f"* {e}: {cellrule(list(se.holds)) if rid != 'R2' else ('holds' if se.holds.all() else 'does not hold')} ({int(se.holds.sum())} of {len(se)} cells)")
        for _, r in s.iterrows(): lines.append(f"  - {r.enc} q={r.q} N={r.N}: {'YES' if r.holds else 'no'}; {r.detail}")
        lines.append("")
    open(f"{OUT}/readings.md", "w").write("\n".join(lines))
    print("aggregation done", len(RD), "reading rows", flush=True)


if __name__ == "__main__":
    main()
