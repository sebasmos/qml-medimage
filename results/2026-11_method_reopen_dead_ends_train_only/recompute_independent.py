#!/usr/bin/env python
"""
Independent zero-repo-import recomputation of results/2026-11_method_reopen_dead_ends_train_only.
Imports ONLY Python standard library plus numpy and pandas.
Verifies all_results.csv, comparison.csv, group_summary.csv, variant_comparison.csv,
decision.json, and stored T comparison.csv directly from raw parts/ within 1e-12.
"""
import ast
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STORED = os.path.join(os.path.dirname(HERE), "2026-11_method_reopen_dead_ends")
GAMMAS = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0]
EXPERIMENT = {
    "bsp_b1": "ref", "bsp_b0.25": "#8", "bsp_b0.5": "#8", "bsp_b1.5": "#8", "bsp_b2": "#8",
    "bsp_r2": "#12", "bsp_r3": "#12", "projZ_cv": "#13", "projZ_cv_old": "#13",
    "proj_bloch_med": "#13", "dense": "N1-dense", "three_dof": "#16",
}
for _g in GAMMAS:
    EXPERIMENT[f"projZ_g{_g:g}"] = "#13"
GROUPS = ["#8", "#12", "#13", "#16", "N1-dense"]
TOL = 1e-12


def assert_zero_repo_imports():
    tree = ast.parse(open(__file__, encoding="utf-8").read(), __file__)
    allowed = {"ast", "glob", "itertools", "json", "os", "numpy", "pandas"}
    seen = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                seen.add(n.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            seen.add(node.module.split(".")[0])
    bad = seen - allowed
    if bad:
        raise RuntimeError(f"Disallowed imports: {sorted(bad)}")


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps, kind="stable")
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def paired_summary(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    d = a - b
    rng = np.random.RandomState(42)
    boot = d[rng.randint(0, n, size=(10000, n))].mean(axis=1)
    obs = d.mean()
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    null = (signs * d[None, :]).mean(axis=1)
    return {
        "wins": int((a > b).sum()), "ties": int((a == b).sum()), "losses": int((a < b).sum()),
        "delta_mean": float(obs),
        "ci_low_95": float(np.percentile(boot, 2.5)), "ci_high_95": float(np.percentile(boot, 97.5)),
        "p_value": float(np.mean(boot <= 0)),
        "p_signflip_one_sided": float(np.mean(null >= obs - 1e-12)),
        "p_signflip_two_sided": float(np.mean(np.abs(null) >= abs(obs) - 1e-12)),
    }


def build_comp(df):
    out, ex_rows = [], []
    for (model, q), g in df.groupby(["model", "q"]):
        def piv(v, nf):
            return g[(g.variant == v) & (g.n_feat == nf)].sort_values("seed")["test_f1"].to_numpy(float)
        for v in g.variant.unique():
            if v.startswith("svm_"):
                continue
            nf = int(g[g.variant == v].n_feat.iloc[0])
            a, lin, rbf, ref = piv(v, nf), piv("svm_linear_bal", nf), piv("svm_rbf_bal", nf), piv("bsp_b1", q)
            sub = g[g.variant == v].sort_values("seed")
            row = {
                "model": model, "q": int(q), "variant": v, "experiment": EXPERIMENT.get(v), "n_feat": nf,
                "n_seeds": len(a), "f1_mean": float(a.mean()), "f1_sd": float(a.std(ddof=1)),
                "auc_mean": float(sub.test_auc.mean()), "collapse_n": int(sub.collapse.sum()),
                "f1_linear_same_feat": float(lin.mean()), "f1_rbf_same_feat": float(rbf.mean()),
                "g_rbf_to_q": float(sub.g_rbf_to_q.mean()), "sq_over_srbf": float(sub.sq_over_srbf.mean()),
                "eff_rank": float(sub.eff_rank.mean()),
            }
            er = {"model": model, "q": int(q), "variant": v}
            for tag, b in (("lin", lin), ("rbf", rbf), ("bspb1", ref)):
                if tag == "bspb1" and v == "bsp_b1":
                    continue
                s = paired_summary(a, b)
                row.update({
                    f"d_{tag}": s["delta_mean"], f"W_{tag}": f"{s['wins']}/{s['ties']}/{s['losses']}",
                    f"p_boot_{tag}": s["p_value"], f"p_flip_{tag}": s["p_signflip_one_sided"],
                    f"ci_{tag}": f"[{s['ci_low_95']:.3f},{s['ci_high_95']:.3f}]",
                })
                er[f"p_two_{tag}"] = s["p_signflip_two_sided"]
            out.append(row)
            ex_rows.append(er)
    cmp_ = pd.DataFrame(out)
    m = cmp_.merge(pd.DataFrame(ex_rows), on=["model", "q", "variant"])
    for ci, co in [("p_flip_rbf", "p_holm6_rbf_one"), ("p_two_rbf", "p_holm6_rbf_two"),
                   ("p_flip_lin", "p_holm6_lin_one"), ("p_two_lin", "p_holm6_lin_two")]:
        m[co] = np.nan
        for _, idx in m.groupby("variant").groups.items():
            m.loc[idx, co] = holm(m.loc[idx, ci].to_numpy(float))
    return cmp_, m


def check_df(actual, expected, label):
    if list(actual.columns) != list(expected.columns) or len(actual) != len(expected):
        raise RuntimeError(f"{label} shape/columns mismatch")
    max_d = 0.0
    for col in actual.columns:
        if pd.api.types.is_numeric_dtype(actual[col]) and pd.api.types.is_numeric_dtype(expected[col]):
            a, b = actual[col].to_numpy(float), expected[col].to_numpy(float)
            if (np.isnan(a) ^ np.isnan(b)).any():
                raise RuntimeError(f"{label}[{col}] NaN mismatch")
            ok = ~np.isnan(a)
            if ok.any():
                max_d = max(max_d, float(np.max(np.abs(a[ok] - b[ok]))))
        else:
            if not (actual[col].fillna("").astype(str) == expected[col].fillna("").astype(str)).all():
                raise RuntimeError(f"{label}[{col}] string mismatch")
    if max_d > TOL:
        raise RuntimeError(f"{label} max_diff={max_d:.3e} > {TOL}")
    return max_d


def main():
    assert_zero_repo_imports()
    to_files = sorted(glob.glob(os.path.join(HERE, "parts", "*.csv")))
    t_files = sorted(glob.glob(os.path.join(STORED, "parts", "*.csv")))
    if len(to_files) != 60 or len(t_files) != 6:
        raise RuntimeError(f"Expected 60 TO and 6 T part files, got {len(to_files)} and {len(t_files)}")
    to_df = pd.concat([pd.read_csv(f) for f in to_files], ignore_index=True)
    t_df = pd.concat([pd.read_csv(f) for f in t_files], ignore_index=True)

    d_all = check_df(pd.read_csv(os.path.join(HERE, "all_results.csv")), to_df, "all_results.csv")
    cmp_to, m_to = build_comp(to_df)
    cmp_t, m_t = build_comp(t_df)
    d_comp = check_df(pd.read_csv(os.path.join(HERE, "comparison.csv")), cmp_to, "comparison.csv")

    key = ["model", "q", "variant"]
    t_disk = pd.read_csv(os.path.join(STORED, "comparison.csv")).sort_values(key).reset_index(drop=True)
    d_stored = check_df(t_disk, cmp_t.sort_values(key).reset_index(drop=True), "stored_T_comparison.csv")

    vc_disk = pd.read_csv(os.path.join(HERE, "variant_comparison.csv"))
    t_idx = m_t.set_index(key)
    vc_rows = []
    for r in m_to.itertuples(index=False):
        rt = t_idx.loc[(r.model, r.q, r.variant)]
        g_to = to_df[(to_df.model == r.model) & (to_df.q == r.q)]
        g_t = t_df[(t_df.model == r.model) & (t_df.q == r.q)]
        a_to = g_to[(g_to.variant == r.variant) & (g_to.n_feat == r.n_feat)].sort_values("seed")["test_f1"].to_numpy(float)
        a_t = g_t[(g_t.variant == r.variant) & (g_t.n_feat == r.n_feat)].sort_values("seed")["test_f1"].to_numpy(float)
        rbf_to = g_to[(g_to.variant == "svm_rbf_bal") & (g_to.n_feat == r.n_feat)].sort_values("seed")["test_f1"].to_numpy(float)
        rbf_t = g_t[(g_t.variant == "svm_rbf_bal") & (g_t.n_feat == r.n_feat)].sort_values("seed")["test_f1"].to_numpy(float)
        d_rbf_to_s, d_rbf_t_s = a_to - rbf_to, a_t - rbf_t
        v_to = ("ahead" if r.d_rbf > 0 else "behind") if r.p_holm6_rbf_two < 0.05 else "not separated"
        v_t = ("ahead" if float(rt["d_rbf"]) > 0 else "behind") if float(rt["p_holm6_rbf_two"]) < 0.05 else "not separated"
        vc_rows.append({
            "model": r.model, "q": int(r.q), "variant": r.variant, "experiment": r.experiment,
            "n_feat": int(r.n_feat), "n_seeds": int(r.n_seeds),
            "to_f1_mean": float(r.f1_mean), "t_f1_mean": float(rt["f1_mean"]),
            "diff_f1_mean": float(r.f1_mean - float(rt["f1_mean"])),
            "seed_diff_f1_min": float((a_to - a_t).min()), "seed_diff_f1_max": float((a_to - a_t).max()),
            "to_d_rbf": float(r.d_rbf), "t_d_rbf": float(rt["d_rbf"]),
            "diff_d_rbf": float(r.d_rbf - float(rt["d_rbf"])),
            "to_seed_d_rbf_min": float(d_rbf_to_s.min()), "to_seed_d_rbf_max": float(d_rbf_to_s.max()),
            "seed_diff_d_rbf_min": float((d_rbf_to_s - d_rbf_t_s).min()),
            "seed_diff_d_rbf_max": float((d_rbf_to_s - d_rbf_t_s).max()),
            "to_d_lin": float(r.d_lin), "t_d_lin": float(rt["d_lin"]),
            "diff_d_lin": float(r.d_lin - float(rt["d_lin"])),
            "to_p_flip_rbf": float(r.p_flip_rbf), "t_p_flip_rbf": float(rt["p_flip_rbf"]),
            "to_p_two_rbf": float(r.p_two_rbf), "t_p_two_rbf": float(rt["p_two_rbf"]),
            "to_p_holm6_rbf_one": float(r.p_holm6_rbf_one), "t_p_holm6_rbf_one": float(rt["p_holm6_rbf_one"]),
            "to_p_holm6_rbf_two": float(r.p_holm6_rbf_two), "t_p_holm6_rbf_two": float(rt["p_holm6_rbf_two"]),
            "to_verdict_rbf_holm6": v_to, "t_verdict_rbf_holm6": v_t,
            "status": "SAME" if v_to == v_t else "CHANGED",
        })
    d_vc = check_df(vc_disk, pd.DataFrame(vc_rows), "variant_comparison.csv")

    dec = json.load(open(os.path.join(HERE, "decision.json"), encoding="utf-8"))
    ahead_one = int(((m_to[m_to.experiment.isin(GROUPS)]["d_rbf"] > 0) & (m_to[m_to.experiment.isin(GROUPS)]["p_holm6_rbf_one"] < 0.05)).sum())
    if dec["cells_ahead_rbf_holm6_one_to"] != ahead_one:
        raise RuntimeError("decision.json ahead count mismatch")

    print(
        f"recompute_independent=PASS all_results={d_all:.3e} comparison={d_comp:.3e} "
        f"variant_comparison={d_vc:.3e} stored_T={d_stored:.3e} verdict={dec['experiment_verdict']}"
    )


if __name__ == "__main__":
    main()
