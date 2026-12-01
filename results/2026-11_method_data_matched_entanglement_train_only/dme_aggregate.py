#!/usr/bin/env python
"""
dme_aggregate.py -- Aggregate GAP-10a (results/2026-11_method_data_matched_entanglement_train_only).
Produces all_results.csv, comparison.csv, summary.md, variant_comparison.csv, and decision.json.
"""
import argparse
import glob
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
STORED_DIR = os.path.join(REPO, "results", "2026-11_method_data_matched_entanglement")

MODEL_LIST = ["medsiglip-448-v2", "rad-dino"]
Q_LIST = [6, 8, 11]
SEEDS = list(range(10))
BETAS = [1.0, 0.5]
FAMILIES = ["G0", "G1", "G2", "G3", "G4", "G5"]
REFS = ["G0", "G3", "rbf_bal", "lin_bal"]
NAMES = {
    "G0": "chain",
    "G1": "data-matched tree",
    "G2": "label-matched",
    "G3": "random tree",
    "G4": "all-to-all CX",
    "G5": "no entanglement",
}


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run_max = 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, (m - rank) * ps[i])
        adj[i] = min(1.0, run_max)
    return adj


def signflip_p(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    obs = d.mean()
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    null = (signs * d[None, :]).mean(axis=1)
    p1 = float(np.mean(null >= obs - 1e-12))
    p2 = float(np.mean(np.abs(null) >= abs(obs) - 1e-12))
    return p1, p2


def paired_wins(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return int((a > b).sum()), int((a == b).sum()), int((a < b).sum())


def classify_verdict(delta, p_holm):
    if p_holm < 0.05:
        return "ahead" if delta > 0 else "behind"
    return "not separated"


def load_parts(parts_dir):
    files = sorted(glob.glob(os.path.join(parts_dir, "*.csv")))
    if len(files) != 60:
        raise RuntimeError(f"Expected 60 part CSVs in {parts_dir}, found {len(files)}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df, files


def per_seed_f1(df):
    out = {}
    for model in MODEL_LIST:
        for q in Q_LIST:
            for beta in BETAS:
                d = df[(df.model == model) & (df.q == q)]
                t = {}
                for fam in FAMILIES:
                    t[fam] = d[(d.graph == fam) & (d.beta == beta)].groupby("seed").f1.mean()
                for c in ["lin_bal", "rbf_bal"]:
                    t[c] = d[d.graph == c].groupby("seed").f1.mean()
                out[(model, q, beta)] = pd.DataFrame(t).sort_index()
    return out


def build_comparison(tabs):
    comp = []
    for (model, q, beta), T in tabs.items():
        T = T.dropna()
        for ref in REFS:
            if ref == "G3":
                fams = [f for f in FAMILIES if f not in ("G0", ref)]
            else:
                fams = [f for f in FAMILIES if f != "G0"]
            res = []
            for f in fams:
                p1, p2 = signflip_p(T[f], T[ref])
                w, t_, l = paired_wins(T[f], T[ref])
                res.append({
                    "model": model,
                    "q": q,
                    "beta": beta,
                    "family": f,
                    "reference": ref,
                    "n_seeds": len(T),
                    "mean_f1_family": float(T[f].mean()),
                    "mean_f1_ref": float(T[ref].mean()),
                    "delta": float(T[f].mean() - T[ref].mean()),
                    "wins": w,
                    "ties": t_,
                    "losses": l,
                    "p_one_sided": p1,
                    "p_two_sided": p2,
                })
            for r, a in zip(res, holm([r["p_two_sided"] for r in res])):
                r["p_holm_two_sided"] = float(a)
            comp += res
    return pd.DataFrame(comp)


def evaluate_criterion(comp):
    cells = []
    for q in Q_LIST:
        for beta in BETAS:
            for fam in ["G1", "G2"]:
                ok = True
                enc_ok = {}
                for m in MODEL_LIST:
                    c = comp[
                        (comp.model == m)
                        & (comp.q == q)
                        & (comp.beta == beta)
                        & (comp.family == fam)
                        & (comp.reference.isin(REFS))
                    ]
                    m_ok = len(c) == 4 and bool(((c.delta > 0) & (c.p_holm_two_sided < 0.05)).all())
                    enc_ok[m] = m_ok
                    ok &= m_ok
                cells.append({
                    "q": int(q),
                    "beta": float(beta),
                    "family": fam,
                    "medsiglip_ok": enc_ok["medsiglip-448-v2"],
                    "rad_dino_ok": enc_ok["rad-dino"],
                    "met": bool(ok),
                })
    return cells


def build_variant_comparison(comp_to, tabs_to, comp_t, tabs_t):
    key = ["model", "q", "beta", "family", "reference"]
    t_idx = comp_t.set_index(key)
    rows = []
    for r in comp_to.itertuples(index=False):
        k = (r.model, r.q, r.beta, r.family, r.reference)
        rt = t_idx.loc[k]
        T_to = tabs_to[(r.model, r.q, r.beta)]
        T_t = tabs_t[(r.model, r.q, r.beta)]
        seeds = sorted(set(T_to.index) & set(T_t.index))
        d_to_s = (T_to.loc[seeds, r.family] - T_to.loc[seeds, r.reference]).to_numpy(dtype=float)
        d_t_s = (T_t.loc[seeds, r.family] - T_t.loc[seeds, r.reference]).to_numpy(dtype=float)
        diff_d_s = d_to_s - d_t_s
        f_to_s = T_to.loc[seeds, r.family].to_numpy(dtype=float)
        f_t_s = T_t.loc[seeds, r.family].to_numpy(dtype=float)
        diff_f_s = f_to_s - f_t_s
        v_to = classify_verdict(r.delta, r.p_holm_two_sided)
        v_t = classify_verdict(float(rt["delta"]), float(rt["p_holm_two_sided"]))
        rows.append({
            "model": r.model,
            "q": int(r.q),
            "beta": float(r.beta),
            "family": r.family,
            "reference": r.reference,
            "n_seeds": int(r.n_seeds),
            "to_mean_f1_family": float(r.mean_f1_family),
            "t_mean_f1_family": float(rt["mean_f1_family"]),
            "diff_mean_f1_family": float(r.mean_f1_family - float(rt["mean_f1_family"])),
            "seed_diff_f1_min": float(diff_f_s.min()),
            "seed_diff_f1_max": float(diff_f_s.max()),
            "to_mean_f1_ref": float(r.mean_f1_ref),
            "t_mean_f1_ref": float(rt["mean_f1_ref"]),
            "to_delta": float(r.delta),
            "t_delta": float(rt["delta"]),
            "diff_delta_to_minus_t": float(r.delta - float(rt["delta"])),
            "to_seed_delta_min": float(d_to_s.min()),
            "to_seed_delta_max": float(d_to_s.max()),
            "seed_diff_delta_min": float(diff_d_s.min()),
            "seed_diff_delta_max": float(diff_d_s.max()),
            "to_p_one_sided": float(r.p_one_sided),
            "t_p_one_sided": float(rt["p_one_sided"]),
            "to_p_two_sided": float(r.p_two_sided),
            "t_p_two_sided": float(rt["p_two_sided"]),
            "to_p_holm_two_sided": float(r.p_holm_two_sided),
            "t_p_holm_two_sided": float(rt["p_holm_two_sided"]),
            "to_verdict": v_to,
            "t_verdict": v_t,
            "status": "SAME" if v_to == v_t else "CHANGED",
        })
    return pd.DataFrame(rows)


def write_summary_md(out_path, n_parts, df, tabs, comp, crit_cells):
    L = [
        "# N6 summary (post hoc, unclipped train-only MinMax): data-matched entangling graph",
        "",
        f"{n_parts} task files, {len(df)} rows. Mean over data seeds 0-9 (G3: mean over 5 draws per seed). "
        "F1 = minority-class (Private) test F1, balanced SVC C=1 on raw kernels.",
        "",
    ]
    q_ = df[df.graph.isin(FAMILIES)]
    for beta in BETAS:
        L += [
            f"## Mean test F1, beta = {beta}",
            "",
            "| family | " + " | ".join(f"{m} q={q}" for m in MODEL_LIST for q in Q_LIST) + " |",
            "|---|" + "---|" * (len(MODEL_LIST) * len(Q_LIST)),
        ]
        for fam in FAMILIES + ["rbf_bal", "lin_bal"]:
            cells = []
            for m in MODEL_LIST:
                for q in Q_LIST:
                    T = tabs.get((m, q, beta))
                    cells.append(f"{T[fam].mean():.3f}" if T is not None and fam in T and len(T) else "NA")
            L.append(f"| {fam} {NAMES.get(fam, fam)} | " + " | ".join(cells) + " |")
        L.append("")
    for beta in BETAS:
        L += [
            f"## g(RBF -> Q) / s_Q/s_RBF / effective rank / off-diagonal mean / AUC / collapses, beta = {beta}",
            "",
            "| family | encoder | q | g | s_Q/s_RBF | eff rank | offdiag mean | AUC | collapses |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for fam in FAMILIES:
            for m in MODEL_LIST:
                for q in Q_LIST:
                    d = q_[(q_.model == m) & (q_.q == q) & (q_.graph == fam) & (q_.beta == beta)]
                    if len(d):
                        L.append(
                            f"| {fam} | {m} | {q} | {d.g_rbf_to_q.mean():.3f} | {d.s_ratio.mean():.3f} | "
                            f"{d.eff_rank.mean():.1f} | {d.offdiag_mean.mean():.4f} | {d.auc.mean():.3f} | "
                            f"{int(d.collapse.sum())}/{len(d)} |"
                        )
        L.append("")
    L += [
        "## Paired contrasts G1 and G2 (exact sign-flip, two-sided p; Holm over G1..G5 within reference)",
        "",
        "| encoder | q | beta | family | ref | mean F1 fam | mean F1 ref | delta | W/T/L | p one-sided | p two-sided | p Holm |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in comp[comp.family.isin(["G1", "G2"])].iterrows():
        L.append(
            f"| {r.model} | {r.q} | {r.beta} | {r.family} | {r.reference} | {r.mean_f1_family:.4f} | "
            f"{r.mean_f1_ref:.4f} | {r.delta:+.4f} | {r.wins}/{r.ties}/{r.losses} | "
            f"{r.p_one_sided:.4f} | {r.p_two_sided:.4f} | {r.p_holm_two_sided:.4f} |"
        )
    L += [
        "",
        "## Pre-registered criterion (G1 or G2 beats G0, G3, balanced RBF and balanced linear, Holm p < 0.05, both encoders, same q and beta)",
        "",
    ]
    met_any = any(c["met"] for c in crit_cells)
    for c in crit_cells:
        L.append(f"* q={c['q']} beta={c['beta']} {c['family']}: {'MET' if c['met'] else 'not met'}")
    L += ["", f"**Overall: {'MET' if met_any else 'NOT MET'}**", ""]
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--stored", default=STORED_DIR)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()

    df_to, files_to = load_parts(a.parts)
    df_t, _ = load_parts(os.path.join(a.stored, "parts"))
    comp_t_disk = pd.read_csv(os.path.join(a.stored, "comparison.csv"))

    tabs_to = per_seed_f1(df_to)
    tabs_t = per_seed_f1(df_t)
    comp_to = build_comparison(tabs_to)
    comp_t = build_comparison(tabs_t)

    # Verify stored T recomputation matches stored comparison.csv
    key = ["model", "q", "beta", "family", "reference"]
    m_check = comp_t.merge(comp_t_disk, on=key, suffixes=("_re", "_disk"))
    num_cols = ["mean_f1_family", "mean_f1_ref", "delta", "p_one_sided", "p_two_sided", "p_holm_two_sided"]
    stored_max_diff = max(float(np.max(np.abs(m_check[f"{c}_re"] - m_check[f"{c}_disk"]))) for c in num_cols)
    if stored_max_diff > 1e-12:
        raise RuntimeError(f"Stored T recomputation mismatch: {stored_max_diff:.3e}")

    crit_to = evaluate_criterion(comp_to)
    crit_t = evaluate_criterion(comp_t)
    vc = build_variant_comparison(comp_to, tabs_to, comp_t, tabs_t)

    os.makedirs(a.out, exist_ok=True)
    df_to.to_csv(os.path.join(a.out, "all_results.csv"), index=False)
    comp_to.to_csv(os.path.join(a.out, "comparison.csv"), index=False)
    vc.to_csv(os.path.join(a.out, "variant_comparison.csv"), index=False)
    write_summary_md(os.path.join(a.out, "summary.md"), len(files_to), df_to, tabs_to, comp_to, crit_to)

    # Unclipped range audit (one row per unit)
    units = df_to.groupby(["model", "q", "seed"], as_index=False).first()
    unclipped = {
        "n_units": int(len(units)),
        "units_with_test_rows_outside_range": int((units["test_rows_outside_range"] > 0).sum()),
        "total_test_rows_outside_range": int(units["test_rows_outside_range"].sum()),
        "max_abs_test_angle": float(units["max_abs_test_angle"].max()),
        "max_abs_train_angle": float(units["max_abs_train_angle"].max()),
    }

    n_met_to = sum(1 for c in crit_to if c["met"])
    n_met_t = sum(1 for c in crit_t if c["met"])
    exp_verdict = "SAME" if n_met_to == 0 else "CHANGED"
    changed_rows = vc[vc["status"] == "CHANGED"]

    g12_g0_to = comp_to[(comp_to.family.isin(["G1", "G2"])) & (comp_to.reference == "G0")]
    g12_g0_t = comp_t[(comp_t.family.isin(["G1", "G2"])) & (comp_t.reference == "G0")]

    decision = {
        "gap_id": "GAP-10a",
        "experiment": "2026-11_method_data_matched_entanglement_train_only",
        "role": "post_hoc_unclipped_train_only_minmax_refit",
        "experiment_verdict": exp_verdict,
        "n_criterion_cells": 12,
        "n_criterion_met_to": int(n_met_to),
        "n_criterion_met_t": int(n_met_t),
        "criterion_cells_to": crit_to,
        "n_comparison_rows": int(len(vc)),
        "n_cell_verdict_same": int((vc["status"] == "SAME").sum()),
        "n_cell_verdict_changed": int(len(changed_rows)),
        "to_verdict_counts": vc["to_verdict"].value_counts().to_dict(),
        "t_verdict_counts": vc["t_verdict"].value_counts().to_dict(),
        "changed_cells": changed_rows[
            ["model", "q", "beta", "family", "reference", "to_delta", "t_delta",
             "to_p_holm_two_sided", "t_p_holm_two_sided", "to_verdict", "t_verdict"]
        ].to_dict(orient="records"),
        "max_abs_delta_g1_g2_vs_g0_to": float(g12_g0_to["delta"].abs().max()),
        "max_abs_delta_g1_g2_vs_g0_t": float(g12_g0_t["delta"].abs().max()),
        "max_abs_diff_delta_to_minus_t": float(vc["diff_delta_to_minus_t"].abs().max()),
        "stored_t_recompute_max_diff": stored_max_diff,
        "unclipped_audit": unclipped,
    }
    with open(os.path.join(a.out, "decision.json"), "w", encoding="utf-8") as fh:
        json.dump(decision, fh, indent=2)
    print(
        f"GAP-10a aggregate done: experiment_verdict={exp_verdict} met={n_met_to}/12 "
        f"cell_changed={len(changed_rows)}/{len(vc)} max_abs_test={unclipped['max_abs_test_angle']:.6f}"
    )


if __name__ == "__main__":
    main()
