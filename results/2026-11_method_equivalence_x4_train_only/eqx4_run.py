#!/usr/bin/env python
"""
eqx4_run.py -- results/2026-11_method_equivalence_x4_train_only: pure re-aggregation (0 CPU-h
of model fitting) of the 11-row equivalence summary (tab_equivalence_x4.tex) and all 6 sets
(step4, r1, r2, r3, r4, r5) strictly from verified unclipped train-only (TO) per-seed CSVs.
Imports statistical routines of results/2026-11_method_equivalence/{run.py, x4_extend.py}
unchanged. Design and rule: RUNBOOK.md.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import socket
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
STORED_EQ = os.path.join(REPO, "results", "2026-11_method_equivalence")
G18_EQ = os.path.join(REPO, "results", "2026-11_bands_disjoint_pool_extra", "equivalence_paper11.csv")
if REPO not in sys.path or sys.path[0] != REPO:
    sys.path.insert(0, REPO)


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


eq_run = load_mod("method_equiv_orig", os.path.join(STORED_EQ, "run.py"))
eq_x4 = load_mod("method_equiv_x4_orig", os.path.join(STORED_EQ, "x4_extend.py"))

MARGINS = list(eq_x4.MARGINS)
ALPHA = float(eq_x4.ALPHA)
PAPER = list(eq_x4.PAPER)


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_last_commit(repo_root, rel_path):
    try:
        return subprocess.check_output(
            ["git", "-C", repo_root, "log", "-1", "--format=%h", "--", rel_path],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "export"


def assert_clean_export_imports(export_root):
    root = os.path.realpath(export_root)
    prefix = root + os.sep
    checked = {
        "eqx4_run.py": os.path.realpath(__file__),
        "method_equiv_orig": os.path.realpath(eq_run.__file__),
        "method_equiv_x4_orig": os.path.realpath(eq_x4.__file__),
    }
    for label, path in checked.items():
        if not path.startswith(prefix):
            raise RuntimeError(f"Clean-export import check failed for {label}: {path} not under {root}")
    clone_marker = "QML-MedImage-draft"
    for name, mod in list(sys.modules.items()):
        mfile = getattr(mod, "__file__", None)
        if not mfile:
            continue
        rpath = os.path.realpath(mfile)
        if clone_marker in rpath and not rpath.startswith(prefix):
            raise RuntimeError(f"Clean-export leak in sys.modules[{name}]: {rpath} outside {root}")
    print(f"clean_export_import_check=PASS export_root={root}", flush=True)


def upstream_paths(data_root):
    return {
        "step4": os.path.join(data_root, "results", "2026-11_bands_tuned_quantum_widegrid", "all_results.csv"),
        "r1": os.path.join(data_root, "results", "2026-11_bands_tuned_quantum", "all_results.csv"),
        "r2": os.path.join(data_root, "results", "2026-11_method_uci_datasets", "all_results.csv"),
        "r3": os.path.join(data_root, "results", "2026-11_method_encoding_range_train_only", "all_results.csv"),
        "r4": os.path.join(data_root, "results", "2026-11_method_chexpert_insurance_train_only", "all_results.csv"),
        "r5": os.path.join(data_root, "results", "2026-11_method_mnist_fmnist", "all_results.csv"),
    }


def load_set_step4(path, prep="train_only"):
    d = pd.read_csv(path)
    d = d[(d["prep"] == prep) & (d["seed"].isin(range(10)))].copy()
    d["classifier"] = d["classifier"].replace({"rbf_rep": "svm_rbf_cv"})
    keep = ["qsvm_bal", "qsvm_bal_b0.25", "qsvm_unbal", "svm_linear_bal", "svm_linear_unbal", "svm_rbf_bal", "svm_rbf_unbal", "svm_rbf_cv"]
    d = d[d["classifier"].isin(keep)].rename(columns={"model": "encoder"})
    w = eq_run.wide_of(d, ["encoder", "q"], "classifier", "test_f1")
    pairs = []
    for qc in ["qsvm_bal", "qsvm_bal_b0.25"]:
        for cc in ["svm_linear_bal", "svm_rbf_bal", "svm_rbf_cv"]:
            pairs.append((f"{qc} vs {cc}", qc, cc))
    pairs += [
        ("qsvm_unbal vs svm_linear_unbal (Band A)", "qsvm_unbal", "svm_linear_unbal"),
        ("qsvm_unbal vs svm_rbf_unbal (Band A)", "qsvm_unbal", "svm_rbf_unbal"),
    ]
    return dict(w=w, cells=["encoder", "q"], pairs=pairs, metric="test_f1",
                subsets=lambda c: ["all", c["encoder"]], family=lambda c: "all")


def load_set_r1(path, prep="train_only"):
    d = pd.read_csv(path)
    d = d[(d["prep"] == prep) & (d["seed"].isin(range(10))) & (d["model"].isin(["medsiglip-v2", "rad-dino"]))].copy()
    d["q"] = d["q"].astype(str)
    d = d[d["q"].isin(["4", "8", "16"])].copy()
    d["encoder"] = d["model"].replace({"medsiglip-v2": "medsiglip-448-v2"})
    cmap = {
        "q_C1_b1": "qsvm_bal",
        "q_C1_b0.25": "qsvm_bal_b0.25",
        "pca:logreg": "logreg",
        "pca:svm_rbf": "svm_rbf",
        "pca:mlp": "mlp",
        "pca:rf": "rf",
        "pca:hgb": "hgb",
    }
    d = d[d["classifier"].isin(cmap)].copy()
    d["classifier"] = d["classifier"].map(cmap)
    w = eq_run.wide_of(d, ["encoder", "q"], "classifier", "test_f1")
    clf = ["logreg", "svm_rbf", "mlp", "rf", "hgb"]
    cl = d[d["classifier"].isin(clf)]
    cvm = cl.groupby(["encoder", "q", "classifier"]).agg(cv=("cv_f1", "mean"), te=("test_f1", "mean")).reset_index()
    pick_cv = cvm.loc[cvm.groupby(["encoder", "q"]).cv.idxmax()].set_index(["encoder", "q"]).classifier
    pick_te = cvm.loc[cvm.groupby(["encoder", "q"]).te.idxmax()].set_index(["encoder", "q"]).classifier
    w["best_cv"] = [w.loc[i, pick_cv[(w.loc[i, "encoder"], w.loc[i, "q"])]] for i in w.index]
    w["best_test"] = [w.loc[i, pick_te[(w.loc[i, "encoder"], w.loc[i, "q"])]] for i in w.index]
    pairs = [(f"{qc} vs {cc}", qc, cc) for qc in ["qsvm_bal", "qsvm_bal_b0.25"] for cc in clf + ["best_cv", "best_test"]]
    return dict(w=w, cells=["encoder", "q"], pairs=pairs, metric="test_f1",
                subsets=lambda c: ["all", c["encoder"]], family=lambda c: "all")


def load_set_r2(path):
    d = pd.read_csv(path)
    d = d[d["q"] > 0].copy()
    w = eq_run.wide_of(d, ["dataset", "q"], "classifier", "bal_acc")
    pairs = [(f"{qc} vs {cc}", qc, cc) for qc in ["qsvm_b1", "qsvm_b0.25"] for cc in ["rbf_bal", "linear_bal", "rbf_cv"]]
    return dict(w=w, cells=["dataset", "q"], pairs=pairs, metric="bal_acc",
                subsets=lambda c: ["all", c["dataset"]], family=lambda c: "all")


def load_set_r3(path):
    d = pd.read_csv(path)
    qs = d[d["kind"] == "qsvm"][["dataset", "model", "q", "seed", "n_train", "n_test", "variant", "cl_key", "test_f1"]]
    cl = d[d["kind"] != "qsvm"]
    cw = cl.pivot(index=["dataset", "model", "q", "seed", "variant"], columns="kind", values="test_f1").reset_index()
    cw = cw.rename(columns={"variant": "cl_key"})
    w = qs.merge(cw, on=["dataset", "model", "q", "seed", "cl_key"], how="left", validate="m:1").rename(columns={"test_f1": "qsvm"})
    w = w.dropna(subset=["svm_rbf_bal", "svm_linear_bal"])
    pairs = [("qsvm vs svm_rbf_bal", "qsvm", "svm_rbf_bal"), ("qsvm vs svm_linear_bal", "qsvm", "svm_linear_bal")]
    return dict(w=w, cells=["dataset", "model", "q", "variant"], pairs=pairs, metric="test_f1",
                subsets=lambda c: [c["variant"], f"{c['variant']}|{c['dataset']}", "ALL"], family=lambda c: c["variant"])


def load_set_r4(path):
    d = pd.read_csv(path)
    if "model" in d.columns and "encoder" not in d.columns:
        d = d.rename(columns={"model": "encoder"})
    w = eq_run.wide_of(d, ["encoder", "q"], "classifier", "test_f1")
    pairs = [(f"{qc} vs {cc}", qc, cc) for qc in ["qsvm_bal", "qsvm_bal_b0.25"]
             for cc in ["svm_linear_bal", "svm_rbf_bal", "svm_rbf_cv"]]
    pairs += [
        ("qsvm_unbal vs svm_linear_unbal (Band A)", "qsvm_unbal", "svm_linear_unbal"),
        ("qsvm_unbal vs svm_rbf_unbal (Band A)", "qsvm_unbal", "svm_rbf_unbal"),
    ]
    return dict(w=w, cells=["encoder", "q"], pairs=pairs, metric="test_f1",
                subsets=lambda c: ["all", c["encoder"]], family=lambda c: "all")


def load_set_r5(path):
    d = pd.read_csv(path)
    d = d.copy()
    d["n_train"] = d["N"]
    w = eq_run.wide_of(d, ["task", "protocol", "N", "q", "band"], "classifier", "acc")
    pairs = [
        ("qsvm_b1 vs rbf (untuned)", "qsvm_b1", "rbf"),
        ("qsvm_b1_cvC vs rbf_cv (tuned)", "qsvm_b1_cvC", "rbf_cv"),
        ("qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF)", "qsvm_b1", "rbf_cv"),
        ("qsvm_b1 vs linear", "qsvm_b1", "linear"),
    ]
    fam = lambda c: f"{c['protocol']}|band{c['band']}|N{c['N']}"
    return dict(w=w, cells=["task", "protocol", "N", "q", "band"], pairs=pairs, metric="acc",
                subsets=lambda c: [fam(c), f"{c['protocol']}|band{c['band']}|allN"], family=fam)


def run_equivalence(data_root, out_dir):
    paths = upstream_paths(data_root)
    for k, p in paths.items():
        if not os.path.exists(p):
            raise SystemExit(f"Missing required upstream TO file for {k}: {p}")

    # Deterministic RNG identical to method_equivalence/run.py
    eq_run.rng = np.random.default_rng(20261101)

    loaders = {
        "step4": lambda: load_set_step4(paths["step4"], "train_only"),
        "r1": lambda: load_set_r1(paths["r1"], "train_only"),
        "r2": lambda: load_set_r2(paths["r2"]),
        "r3": lambda: load_set_r3(paths["r3"]),
        "r4": lambda: load_set_r4(paths["r4"]),
        "r5": lambda: load_set_r5(paths["r5"]),
    }

    parts_dir = os.path.join(out_dir, "parts")
    os.makedirs(parts_dir, exist_ok=True)
    host = socket.gethostname()

    rows, seedmat = [], {}
    for sname, fn in loaders.items():
        S = fn()
        w = S["w"]
        part_rows = []
        for cellkey, g in w.groupby(S["cells"], sort=True):
            cellkey = cellkey if isinstance(cellkey, tuple) else (cellkey,)
            cd = dict(zip(S["cells"], cellkey))
            cid = "|".join(str(x) for x in cellkey)
            g = g.sort_values("seed")
            ratio = float((g["n_test"] / g["n_train"]).iloc[0])
            for lab, qc, cc in S["pairs"]:
                if qc not in g or cc not in g:
                    continue
                s = (g[qc] - g[cc]).dropna()
                if len(s) < 5:
                    continue
                vals = s.values.astype(float)
                seeds_arr = g.loc[s.index, "seed"].values
                st = eq_run.cell_stats(vals, ratio)
                # Add post hoc 0.05 margin
                st["p_tost_t_0.05"] = float(eq_x4.tost_t(vals, 0.05))
                st["equiv_ci_0.05"] = bool(st["ci90_lo"] > -0.05 and st["ci90_hi"] < 0.05)
                st.update(
                    set=sname, comparison=lab, cell=cid, family=S["family"](cd),
                    subsets=";".join(S["subsets"](cd)), metric=S["metric"],
                    mean_q=float(g[qc].mean()), mean_c=float(g[cc].mean()),
                    n_test=float(g["n_test"].iloc[0]), n_train=float(g["n_train"].iloc[0]),
                )
                rows.append(st)
                seedmat[(sname, lab, cid)] = pd.Series(vals, index=seeds_arr)
                for sd_val, d_val in zip(seeds_arr, vals):
                    part_rows.append(dict(
                        set=sname, comparison=lab, family=S["family"](cd), cell=cid,
                        subsets=";".join(S["subsets"](cd)), metric=S["metric"],
                        seed=int(sd_val), diff=float(d_val),
                        n_train=float(g["n_train"].iloc[0]), n_test=float(g["n_test"].iloc[0]),
                        slurm_node=host,
                    ))
        pd.DataFrame(part_rows).to_csv(os.path.join(parts_dir, f"{sname}_contrasts.csv"), index=False)

    C = pd.DataFrame(rows)
    for dl in MARGINS:
        C[f"p_holm_{dl}"] = np.nan
        for _, ix in C.groupby(["set", "comparison", "family"]).groups.items():
            C.loc[ix, f"p_holm_{dl}"] = eq_run.holm(C.loc[ix, f"p_tost_t_{dl}"].values)
        C[f"equiv_holm_{dl}"] = C[f"p_holm_{dl}"] < ALPHA

    # Set-level aggregation (matching x4_extend.py + run.py::group_stats)
    C["_subs"] = C["subsets"].str.split(";")
    ex = C.explode("_subs")
    srows = []
    for (sname, lab, sub), g in ex.groupby(["set", "comparison", "_subs"], sort=True):
        mats = [seedmat[(sname, lab, c)] for c in g["cell"]]
        seeds = sorted(set.intersection(*[set(s.index) for s in mats]))
        Dm = np.vstack([s.loc[seeds].values for s in mats])
        gs = eq_run.group_stats(Dm)
        ds = Dm.mean(0)
        r = dict(
            set=sname, comparison=lab, subset=sub, n_cells=len(g), n_seeds=len(seeds),
            metric=g["metric"].iloc[0], mean_diff=float(ds.mean()), sd_seed=float(ds.std(ddof=1)),
            seed_min=float(ds.min()), seed_max=float(ds.max()),
            ci90_lo=float(gs["ci90_lo"]), ci90_hi=float(gs["ci90_hi"]), bound=float(gs["bound"]),
            ci_seed_lo=float(gs["ci_seed_lo"]), ci_seed_hi=float(gs["ci_seed_hi"]),
            ci_cell_lo=float(gs["ci_cell_lo"]), ci_cell_hi=float(gs["ci_cell_hi"]),
        )
        for dl in MARGINS:
            r[f"n_ci_{dl}"] = int(g[f"equiv_ci_{dl}"].sum())
            r[f"n_holm_{dl}"] = int(g[f"equiv_holm_{dl}"].sum())
            r[f"set_equiv_ci_{dl}"] = bool(gs["ci90_lo"] > -dl and gs["ci90_hi"] < dl)
            r[f"p_set_tost_{dl}"] = float(eq_x4.tost_t(ds, dl))
        srows.append(r)
    S_df = pd.DataFrame(srows)

    # 11 paper rows + Holm across 11 rows + Rule 4
    prow = []
    for label, st, comp, sub in PAPER:
        r = S_df[(S_df["set"] == st) & (S_df["comparison"] == comp) & (S_df["subset"] == sub)]
        assert len(r) == 1, f"Missing paper row {(st, comp, sub)}"
        d = r.iloc[0].to_dict()
        d["label"] = label
        prow.append(d)
    P = pd.DataFrame(prow)
    for dl in MARGINS:
        P[f"p_set_holm_{dl}"] = eq_run.holm(P[f"p_set_tost_{dl}"].values)
        P[f"tie_rule4_{dl}"] = P[f"set_equiv_ci_{dl}"] & (P[f"p_set_holm_{dl}"] < ALPHA)
    P = P[["label"] + [c for c in P.columns if c != "label"]]

    # Counts by set
    tot = []
    for sname, g in C.groupby("set", sort=False):
        r = dict(set=sname, n_cell_rows=len(g))
        for dl in MARGINS:
            r[f"ci_{dl}"] = int(g[f"equiv_ci_{dl}"].sum())
            r[f"holm_{dl}"] = int(g[f"equiv_holm_{dl}"].sum())
        tot.append(r)
    TOT = pd.DataFrame(tot)

    # Compare all 44 (row, margin) verdicts against stored x4/paper_rows_x4.csv
    P_t = pd.read_csv(os.path.join(STORED_EQ, "x4", "paper_rows_x4.csv"))
    vrows = []
    for i, r_to in P.iterrows():
        r_t = P_t[P_t["label"] == r_to["label"]].iloc[0]
        for dl in MARGINS:
            v_to = "tie" if bool(r_to[f"tie_rule4_{dl}"]) else "not shown"
            v_t = "tie" if bool(r_t[f"tie_rule4_{dl}"]) else "not shown"
            vrows.append(dict(
                row_idx=i + 1, label=r_to["label"], set=r_to["set"], margin=dl,
                mean_diff_to=float(r_to["mean_diff"]), mean_diff_t=float(r_t["mean_diff"]),
                diff_to_minus_t=float(r_to["mean_diff"] - r_t["mean_diff"]),
                bound_to=float(r_to["bound"]), bound_t=float(r_t["bound_tracked"]),
                p_holm_to=float(r_to[f"p_set_holm_{dl}"]), p_holm_t=float(r_t[f"p_set_holm_{dl}"]),
                seed_min_to=float(r_to["seed_min"]), seed_max_to=float(r_to["seed_max"]),
                verdict_to=v_to, verdict_t=v_t,
                same_or_changed="SAME" if v_to == v_t else "CHANGED",
            ))
    VC = pd.DataFrame(vrows)
    changed_df = VC[VC["same_or_changed"] == "CHANGED"]

    tie_counts_to = {str(dl): int(P[f"tie_rule4_{dl}"].sum()) for dl in MARGINS}
    tie_counts_t = {str(dl): int(P_t[f"tie_rule4_{dl}"].sum()) for dl in MARGINS}

    g18_ties = None
    if os.path.exists(G18_EQ):
        g18 = pd.read_csv(G18_EQ)
        g18_to = g18[(g18["prep"] == "train_only") & (g18["encoder_set"] == "3enc")]
        if len(g18_to) == 11:
            g18_ties = {str(dl): int(g18_to[f"tie11_t_union_{dl}"].sum()) for dl in MARGINS}

    upstream_meta = {}
    for k, p in paths.items():
        rel = os.path.relpath(p, data_root)
        upstream_meta[k] = dict(path=rel, md5=md5_of(p), git_commit=git_last_commit(data_root, rel))

    decision = dict(
        prod_host=host,
        n_paper_rows=int(len(P)),
        n_summary_rows=int(len(S_df)),
        n_cell_rows=int(len(C)),
        tie_counts_s20_to=tie_counts_to,
        tie_counts_s20_t=tie_counts_t,
        tie_counts_g18_to=g18_ties,
        n_verdicts_checked=int(len(VC)),
        n_changed=int(len(changed_df)),
        overall_status="SAME" if len(changed_df) == 0 else "CHANGED",
        changed_items=changed_df[["row_idx", "label", "margin", "verdict_t", "verdict_to", "mean_diff_t", "mean_diff_to", "bound_t", "bound_to", "p_holm_t", "p_holm_to"]].to_dict("records"),
    )

    os.makedirs(out_dir, exist_ok=True)
    C.drop(columns=["_subs"]).to_csv(os.path.join(out_dir, "equivalence_by_cell_x4.csv"), index=False)
    S_df.to_csv(os.path.join(out_dir, "equivalence_summary_x4.csv"), index=False)
    P.to_csv(os.path.join(out_dir, "paper_rows_x4.csv"), index=False)
    TOT.to_csv(os.path.join(out_dir, "counts_by_set_x4.csv"), index=False)
    VC.to_csv(os.path.join(out_dir, "variant_comparison.csv"), index=False)
    with open(os.path.join(out_dir, "upstream_inputs.json"), "w", encoding="utf-8") as fh:
        json.dump(upstream_meta, fh, indent=2)
    with open(os.path.join(out_dir, "decision.json"), "w", encoding="utf-8") as fh:
        json.dump(decision, fh, indent=2)

    yn = lambda b: "yes" if b else "no"
    L = [
        "# X4 equivalence summary (train-only per-seed inputs, post hoc)",
        "",
        f"Tie counts (s20 TO): 0.01={tie_counts_to['0.01']}/11, 0.02={tie_counts_to['0.02']}/11, 0.03={tie_counts_to['0.03']}/11, 0.05 (post hoc)={tie_counts_to['0.05']}/11.",
        f"Tie counts (s20 stored T): 0.01={tie_counts_t['0.01']}/11, 0.02={tie_counts_t['0.02']}/11, 0.03={tie_counts_t['0.03']}/11, 0.05={tie_counts_t['0.05']}/11.",
        "",
        "| row | cells | mean diff | 90% interval | bound | tie 0.01/0.02/0.03/0.05 | Holm TOST p (0.01/0.02/0.03/0.05) | cells Holm 0.02 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in P.iterrows():
        L.append(
            f"| {r['label']} | {int(r['n_cells'])} | {r['mean_diff']:+.4f} | [{r['ci90_lo']:+.4f}, {r['ci90_hi']:+.4f}] | "
            f"{r['bound']:.4f} | " + "/".join(yn(r[f"tie_rule4_{d}"]) for d in MARGINS) + " | "
            + "/".join(f"{r[f'p_set_holm_{d}']:.3g}" for d in MARGINS) + f" | {int(r['n_holm_0.02'])}/{int(r['n_cells'])} |"
        )
    txt = "\n".join(L) + "\n"
    assert "\u2014" not in txt and "\u2013" not in txt
    with open(os.path.join(out_dir, "summary_x4.md"), "w", encoding="utf-8") as fh:
        fh.write(txt)
    print(f"eqx4 done host={host} ties_to={tie_counts_to} ties_t={tie_counts_t} n_changed={decision['n_changed']} status={decision['overall_status']}", flush=True)
    if decision["changed_items"]:
        print("CHANGED ITEMS:", json.dumps(decision["changed_items"], indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=REPO)
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--assert-export-root", default=None)
    a = ap.parse_args()
    if a.assert_export_root:
        assert_clean_export_imports(a.assert_export_root)
    run_equivalence(a.data_root, a.out)


if __name__ == "__main__":
    main()
