#!/usr/bin/env python
"""
enc_aggregate.py -- results/2026-11_method_encoding_range_train_only: aggregate all 120 parts/ CSVs
into all_results.csv, comparison.csv, concentration.csv, summary.md, variant_comparison.csv, and
decision.json using the exact statistics of results/2026-11_method_encoding_range/run.py.
"""
import argparse
import glob
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
STORED = os.path.join(REPO, "results", "2026-11_method_encoding_range")
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)

_spec = importlib.util.spec_from_file_location("encoding_range_orig_agg", os.path.join(STORED, "run.py"))
orig = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(orig)


def load_parts(parts_dir):
    fs = sorted(glob.glob(os.path.join(parts_dir, "*.csv")))
    if not fs:
        raise SystemExit(f"No part CSVs in {parts_dir}")
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return df.sort_values(["dataset", "model", "q", "seed", "kind", "variant"]).reset_index(drop=True)


def run_stats(df):
    Q = orig.family_table(df)
    num = ["test_f1", "test_auc", "collapse", "n_sv", "lin_own", "rbf_own", "lin_e0", "rbf_e0"] + list(orig.METRICS.values())
    grp = ["dataset", "model", "q", "seed"]
    fam = Q.groupby(grp + ["family"])[num].mean().reset_index()
    pooled = fam.groupby(["dataset", "model", "seed", "family"])[num].mean().reset_index()
    pooled["q"] = "pooled"
    fam["q"] = fam["q"].astype(str)
    fam = pd.concat([fam, pooled], ignore_index=True)

    var = Q[grp + ["variant", "family"] + num].copy()
    pv = var.groupby(["dataset", "model", "seed", "variant", "family"])[num].mean().reset_index()
    pv["q"] = "pooled"
    var["q"] = var["q"].astype(str)
    var = pd.concat([var, pv], ignore_index=True)

    comp, conc = [], []
    for (ds, md, q), g in fam.groupby(["dataset", "model", "q"]):
        piv = lambda col, f: g[g.family == f].sort_values("seed")[col].values
        fams = [f for f in orig.FAMS + ["E0t"] if (g.family == f).any()]
        base = piv("test_f1", "E0")
        rows = {}
        for f in fams:
            a = piv("test_f1", f)
            r = {
                "dataset": ds, "model": md, "q": q, "family": f, "level": "family", "n_seeds": len(a),
                "f1_mean": float(a.mean()), "f1_sd": float(a.std(ddof=1)), "auc_mean": float(piv("test_auc", f).mean()),
                "collapse_frac": float(piv("collapse", f).mean()), "f1_lin_own": float(piv("lin_own", f).mean()),
                "f1_rbf_own": float(piv("rbf_own", f).mean()), "f1_lin_e0": float(piv("lin_e0", f).mean()),
                "f1_rbf_e0": float(piv("rbf_e0", f).mean()),
            }
            d = a - base
            _p1, p2 = orig.signflip(d)
            lo, hi = orig.boot_ci(d)
            r.update({
                "d_vs_E0": float(d.mean()), "ci_vs_E0": f"[{lo:.3f},{hi:.3f}]",
                "W_vs_E0": f"{(d > 0).sum()}/{(d == 0).sum()}/{(d < 0).sum()}",
                "p2_vs_E0": float(p2) if f != "E0" else np.nan,
            })
            tg = {
                "lin_own": piv("lin_own", f), "rbf_own": piv("rbf_own", f),
                "lin_e0": piv("lin_e0", f), "rbf_e0": piv("rbf_e0", f),
            }
            tg["best"] = np.max(np.vstack(list(tg.values())), axis=0)
            for t, b in tg.items():
                dd = a - b
                r[f"d_{t}"], r[f"p1_{t}"] = float(dd.mean()), float(orig.signflip(dd)[0])
                r[f"W_{t}"] = f"{(dd > 0).sum()}/{(dd == 0).sum()}/{(dd < 0).sum()}"
            for mk, col in orig.METRICS.items():
                m = piv(col, f)
                r[f"{mk}_mean"] = float(np.nanmean(m))
                dm = m - piv(col, "E0")
                r[f"{mk}_d_vs_E0"] = float(np.nanmean(dm))
                r[f"{mk}_p2_vs_E0"] = float(orig.signflip(dm)[1]) if f != "E0" else np.nan
            rows[f] = r

        nr = [f for f in orig.FAMS if f != "E0" and f in rows]
        for key, label in [("p2_vs_E0", "holm_vs_E0")] + [(f"{mk}_p2_vs_E0", f"{mk}_holm_vs_E0") for mk in orig.METRICS]:
            for f, h in zip(nr, orig.holm([rows[f][key] for f in nr])):
                rows[f][label] = float(h)
        fm = [f for f in orig.FAMS if f in rows]
        for t in ("lin_own", "rbf_own", "lin_e0", "rbf_e0", "best"):
            for f, h in zip(fm, orig.holm([rows[f][f"p1_{t}"] for f in fm])):
                rows[f][f"holm_{t}"] = float(h)
        for f in fm:
            r = rows[f]
            r["edge_own_both"] = bool(max(r["holm_lin_own"], r["holm_rbf_own"]) < 0.05 and r["d_lin_own"] > 0 and r["d_rbf_own"] > 0)
            r["edge_best"] = bool(r["holm_best"] < 0.05 and r["d_best"] > 0)
        comp.extend(rows.values())
        for f in fams:
            r = rows[f]
            conc.append({
                "dataset": ds, "model": md, "q": q, "family": f, "level": "family",
                **{k: r[k] for k in r if k.split("_")[0] in orig.METRICS and k.endswith(("_mean", "_vs_E0"))},
            })

    for (ds, md, q), g in var.groupby(["dataset", "model", "q"]):
        base = g[g.variant == "E0"].sort_values("seed")
        for v, h in g.groupby("variant"):
            h = h.sort_values("seed")
            d = h.test_f1.values - base.test_f1.values
            r = {
                "dataset": ds, "model": md, "q": q, "family": h.family.iloc[0], "variant": v, "level": "variant",
                "n_seeds": len(h), "f1_mean": float(h.test_f1.mean()), "f1_lin_own": float(h.lin_own.mean()),
                "f1_rbf_own": float(h.rbf_own.mean()), "collapse_frac": float(h.collapse.mean()),
                "d_vs_E0": float(d.mean()), "p2_vs_E0": float(orig.signflip(d)[1]) if v != "E0" else np.nan,
            }
            for t in ("lin_own", "rbf_own"):
                dd = h.test_f1.values - h[t].values
                r[f"d_{t}"], r[f"p1_{t}"] = float(dd.mean()), float(orig.signflip(dd)[0])
            comp.append(r)
            c = {"dataset": ds, "model": md, "q": q, "family": h.family.iloc[0], "variant": v, "level": "variant"}
            for mk, col in orig.METRICS.items():
                c[f"{mk}_mean"] = float(h[col].mean())
                dm = h[col].values - base[col].values
                c[f"{mk}_d_vs_E0"] = float(np.nanmean(dm))
                c[f"{mk}_p2_vs_E0"] = float(orig.signflip(dm)[1]) if v != "E0" else np.nan
            conc.append(c)
    return pd.DataFrame(comp), pd.DataFrame(conc), fam


def vs_e0_verdict(r):
    if r["family"] == "E0" or pd.isna(r.get("holm_vs_E0")):
        return "reference"
    if r["holm_vs_E0"] < 0.05 and r["d_vs_E0"] > 0:
        return "better"
    if r["holm_vs_E0"] < 0.05 and r["d_vs_E0"] < 0:
        return "worse"
    return "no difference"


def one_sided_verdict(d, h):
    if pd.isna(h):
        return "na"
    return "ahead" if (h < 0.05 and d > 0) else "not ahead"


def evaluate(df, out_dir=None):
    C, K, fam_to = run_stats(df)
    C_t = pd.read_csv(os.path.join(STORED, "comparison.csv"))
    df_t = pd.read_csv(os.path.join(STORED, "all_results.csv"))
    Q_t = orig.family_table(df_t)
    num = ["test_f1", "lin_own", "rbf_own"]
    fam_t = Q_t.groupby(["dataset", "model", "q", "seed", "family"])[num].mean().reset_index()
    pt = fam_t.groupby(["dataset", "model", "seed", "family"])[num].mean().reset_index()
    pt["q"] = "pooled"
    fam_t["q"] = fam_t["q"].astype(str)
    fam_t = pd.concat([fam_t, pt], ignore_index=True)

    F_to = C[(C["level"] == "family") & (C["family"].isin(orig.FAMS))].copy()
    F_t = C_t[(C_t["level"] == "family") & (C_t["family"].isin(orig.FAMS))].copy()
    F_to["q"] = F_to["q"].astype(str)
    F_t["q"] = F_t["q"].astype(str)

    m = F_to.merge(F_t, on=["dataset", "model", "q", "family"], suffixes=("_to", "_t"))
    vrows = []
    for _, r in m.iterrows():
        key = (r["dataset"], r["model"], r["q"], r["family"])
        g_to = fam_to[(fam_to["dataset"] == key[0]) & (fam_to["model"] == key[1]) & (fam_to["q"] == key[2]) & (fam_to["family"] == key[3])].sort_values("seed")
        g_t = fam_t[(fam_t["dataset"] == key[0]) & (fam_t["model"] == key[1]) & (fam_t["q"] == key[2]) & (fam_t["family"] == key[3])].sort_values("seed")
        f1_diff_seed = g_to["test_f1"].values - g_t["test_f1"].values
        checks = [
            ("edge_own_both", bool(r["edge_own_both_to"]), bool(r["edge_own_both_t"]), float(r["f1_mean_to"]), float(r["f1_mean_t"])),
            ("edge_best", bool(r["edge_best_to"]), bool(r["edge_best_t"]), float(r["d_best_to"]), float(r["d_best_t"])),
            ("vs_E0", vs_e0_verdict({"family": r["family"], "holm_vs_E0": r["holm_vs_E0_to"], "d_vs_E0": r["d_vs_E0_to"]}),
                      vs_e0_verdict({"family": r["family"], "holm_vs_E0": r["holm_vs_E0_t"], "d_vs_E0": r["d_vs_E0_t"]}),
                      float(r["d_vs_E0_to"]), float(r["d_vs_E0_t"])),
            ("vs_lin_own", one_sided_verdict(r["d_lin_own_to"], r["holm_lin_own_to"]),
                           one_sided_verdict(r["d_lin_own_t"], r["holm_lin_own_t"]),
                           float(r["d_lin_own_to"]), float(r["d_lin_own_t"])),
            ("vs_rbf_own", one_sided_verdict(r["d_rbf_own_to"], r["holm_rbf_own_to"]),
                           one_sided_verdict(r["d_rbf_own_t"], r["holm_rbf_own_t"]),
                           float(r["d_rbf_own_to"]), float(r["d_rbf_own_t"])),
        ]
        for cname, vt_to, vt_t, val_to, val_t in checks:
            vrows.append(dict(
                dataset=key[0], model=key[1], q=key[2], family=key[3], check=cname,
                value_to=val_to, value_t=val_t, diff_to_minus_t=val_to - val_t,
                f1_seed_diff_min=float(f1_diff_seed.min()), f1_seed_diff_max=float(f1_diff_seed.max()),
                verdict_to=str(vt_to), verdict_t=str(vt_t),
                same_or_changed="SAME" if str(vt_to) == str(vt_t) else "CHANGED",
            ))

    VC = pd.DataFrame(vrows)
    n_edge_own_to = int(F_to["edge_own_both"].sum())
    n_edge_own_t = int(F_t["edge_own_both"].sum())
    n_edge_best_to = int(F_to["edge_best"].sum())
    n_edge_best_t = int(F_t["edge_best"].sum())
    n_better_e0_to = int(((F_to["holm_vs_E0"] < 0.05) & (F_to["d_vs_E0"] > 0)).sum())
    n_better_e0_t = int(((F_t["holm_vs_E0"] < 0.05) & (F_t["d_vs_E0"] > 0)).sum())

    changed_df = VC[VC["same_or_changed"] == "CHANGED"]
    e0_e0t = C[(C["level"] == "family") & (C["family"].isin(["E0", "E0t"]))].pivot(index=["dataset", "model", "q"], columns="family", values="f1_mean")
    max_e0_e0t = float((e0_e0t["E0"] - e0_e0t["E0t"]).abs().max())

    decision = dict(
        n_units=int(df.groupby(["dataset", "model", "q", "seed"]).ngroups),
        n_family_cells=int(len(F_to)),
        edge_own_both_to=n_edge_own_to,
        edge_own_both_t=n_edge_own_t,
        edge_best_to=n_edge_best_to,
        edge_best_t=n_edge_best_t,
        better_than_E0_to=n_better_e0_to,
        better_than_E0_t=n_better_e0_t,
        max_abs_diff_E0_vs_E0t_f1=max_e0_e0t,
        total_test_rows_outside_range=int(df[df["kind"] == "qsvm"]["test_rows_outside_range"].sum()),
        max_abs_test_angle_E0=float(df[(df["kind"] == "qsvm") & (df["variant"] == "E0")]["max_abs_test_angle"].max()),
        max_abs_test_angle_E7=float(df[(df["kind"] == "qsvm") & (df["variant"] == "E7")]["max_abs_test_angle"].max()),
        n_checks=int(len(VC)),
        n_changed=int(len(changed_df)),
        n_changed_pooled=int((changed_df["q"] == "pooled").sum()),
        overall_status="SAME" if len(changed_df) == 0 else "CHANGED",
        changed_items=changed_df[["dataset", "model", "q", "family", "check", "verdict_t", "verdict_to", "value_t", "value_to"]].to_dict("records"),
    )

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        df.to_csv(os.path.join(out_dir, "all_results.csv"), index=False)
        C.to_csv(os.path.join(out_dir, "comparison.csv"), index=False)
        K.to_csv(os.path.join(out_dir, "concentration.csv"), index=False)
        VC.to_csv(os.path.join(out_dir, "variant_comparison.csv"), index=False)
        with open(os.path.join(out_dir, "decision.json"), "w", encoding="utf-8") as fh:
            json.dump(decision, fh, indent=2)
        cols = ["family", "f1_mean", "collapse_frac", "f1_lin_own", "f1_rbf_own", "d_vs_E0", "holm_vs_E0",
                "d_lin_own", "holm_lin_own", "d_rbf_own", "holm_rbf_own", "d_best", "holm_best", "edge_own_both", "edge_best"]
        F_all = C[C["level"] == "family"]
        lines = [
            "# Encoding range (unclipped train-only MinMax, post hoc)",
            "",
            f"Edge cells (family level): own-both {n_edge_own_to} / {len(F_to)}, best-of-four {n_edge_best_to} / {len(F_to)}.",
            f"Better than E0 after Holm: {n_better_e0_to} / {int((F_to['family'] != 'E0').sum())}.",
            "",
        ]
        for (ds, md, q), g in F_all.groupby(["dataset", "model", "q"], sort=False):
            lines.append(f"## {ds} / {md} / q={q}")
            lines.append("")
            lines.append(g[cols].round(4).to_markdown(index=False))
            lines.append("")
        txt = "\n".join(lines) + "\n"
        assert "\u2014" not in txt and "\u2013" not in txt
        with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as fh:
            fh.write(txt)

    return C, K, VC, decision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=os.path.join(HERE, "parts"))
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    df = load_parts(a.parts)
    n_u = int(df.groupby(["dataset", "model", "q", "seed"]).ngroups)
    if n_u != 120:
        raise SystemExit(f"Expected 120 units, got {n_u}")
    _C, _K, _VC, dec = evaluate(df, a.out)
    print(f"aggregated n_units={dec['n_units']} edge_own_both={dec['edge_own_both_to']}/128 n_changed={dec['n_changed']} status={dec['overall_status']}", flush=True)
    if dec["changed_items"]:
        print("CHANGED ITEMS:", json.dumps(dec["changed_items"], indent=2), flush=True)


if __name__ == "__main__":
    main()
