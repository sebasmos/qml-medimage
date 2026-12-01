#!/usr/bin/env python
"""
Independent zero-repo-import recomputation of results/2026-11_method_stacking_diversity_train_only.
Imports ONLY Python standard library plus numpy and pandas.
Verifies all_results.csv, diversity.csv, comparison.csv, variant_comparison.csv,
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
STORED = os.path.join(os.path.dirname(HERE), "2026-11_method_stacking_diversity")
CONTRASTS = [("stack_q1", "stack_cl"), ("stack_q025", "stack_cl"), ("stack_rbf4", "stack_cl")]
DIV_PAIRS = [
    ("qsvm_b1", "svm_rbf"), ("qsvm_b1", "svm_linear"),
    ("qsvm_b025", "svm_rbf"), ("qsvm_b025", "svm_linear"),
    ("svm_rbf4", "svm_rbf"), ("svm_rbf4", "svm_linear"),
]
DIV_METRICS = ["pearson_scores", "pearson_errors", "kappa", "disagreement", "double_fault"]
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
        "delta_mean": float(obs), "delta_std": float(np.std(d, ddof=1)) if n > 1 else float("nan"),
        "ci_low_95": float(np.percentile(boot, 2.5)), "ci_high_95": float(np.percentile(boot, 97.5)),
        "p_value": float(np.mean(boot <= 0)),
        "p_signflip_one_sided": float(np.mean(null >= obs - 1e-12)),
        "p_signflip_two_sided": float(np.mean(np.abs(null) >= abs(obs) - 1e-12)),
    }


def dpair(g, x, y):
    return g[((g.a == x) & (g.b == y)) | ((g.a == y) & (g.b == x))].set_index("seed")


def build_comp(res, div):
    comp = []
    for (m, q), g in res.groupby(["model", "q"]):
        for metric in ["test_f1", "test_auc"]:
            piv = g.pivot(index="seed", columns="method", values=metric).sort_index()
            for a, b in CONTRASTS:
                s = paired_summary(piv[a].to_numpy(), piv[b].to_numpy())
                comp.append({
                    "model": m, "q": int(q), "kind": "stack", "metric": metric, "a": a, "b": b,
                    "n_seeds": len(piv), "a_mean": float(piv[a].mean()), "b_mean": float(piv[b].mean()), **s,
                })
    for (m, q), g in div.groupby(["model", "q"]):
        ref = dpair(g, "svm_rbf", "svm_linear").sort_index()
        for x, y in DIV_PAIRS:
            cur = dpair(g, x, y)
            for metric in DIV_METRICS:
                a_v, b_v = cur[metric].reindex(ref.index).to_numpy(), ref[metric].to_numpy()
                ok = ~(np.isnan(a_v) | np.isnan(b_v))
                if ok.sum() < 3:
                    continue
                s = paired_summary(a_v[ok], b_v[ok])
                comp.append({
                    "model": m, "q": int(q), "kind": "diversity", "metric": metric,
                    "a": f"{x}|{y}", "b": "svm_rbf|svm_linear",
                    "n_seeds": int(ok.sum()), "a_mean": float(a_v[ok].mean()), "b_mean": float(b_v[ok].mean()), **s,
                })
    return pd.DataFrame(comp)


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
    res_to = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, "parts", "res_*.csv")))], ignore_index=True)
    div_to = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, "parts", "div_*.csv")))], ignore_index=True)
    div_to["pair"] = div_to.a + "|" + div_to.b
    res_t = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(STORED, "parts", "res_*.csv")))], ignore_index=True)
    div_t = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(STORED, "parts", "div_*.csv")))], ignore_index=True)
    div_t["pair"] = div_t.a + "|" + div_t.b

    d_res = check_df(pd.read_csv(os.path.join(HERE, "all_results.csv")), res_to, "all_results.csv")
    d_div = check_df(pd.read_csv(os.path.join(HERE, "diversity.csv")), div_to, "diversity.csv")

    comp_to = build_comp(res_to, div_to)
    comp_t = build_comp(res_t, div_t)
    d_comp = check_df(pd.read_csv(os.path.join(HERE, "comparison.csv")), comp_to, "comparison.csv")

    key = ["model", "q", "kind", "metric", "a", "b"]
    t_disk = pd.read_csv(os.path.join(STORED, "comparison.csv")).sort_values(key).reset_index(drop=True)
    d_stored = check_df(t_disk, comp_t.sort_values(key).reset_index(drop=True), "stored_T_comparison.csv")

    t_idx = comp_t.set_index(key)
    vc_rows = []
    for r in comp_to.itertuples(index=False):
        rt = t_idx.loc[(r.model, r.q, r.kind, r.metric, r.a, r.b)]
        if r.kind == "stack":
            g_to = res_to[(res_to.model == r.model) & (res_to.q == r.q)].pivot(index="seed", columns="method", values=r.metric).sort_index()
            g_t = res_t[(res_t.model == r.model) & (res_t.q == r.q)].pivot(index="seed", columns="method", values=r.metric).sort_index()
            d_to_s, d_t_s = (g_to[r.a] - g_to[r.b]).to_numpy(float), (g_t[r.a] - g_t[r.b]).to_numpy(float)
        else:
            x, y = r.a.split("|")
            g_to = div_to[(div_to.model == r.model) & (div_to.q == r.q)]
            g_t = div_t[(div_t.model == r.model) & (div_t.q == r.q)]
            ref_to = dpair(g_to, "svm_rbf", "svm_linear").sort_index()
            ref_t = dpair(g_t, "svm_rbf", "svm_linear").sort_index()
            d_to_s = (dpair(g_to, x, y).reindex(ref_to.index)[r.metric] - ref_to[r.metric]).to_numpy(float)
            d_t_s = (dpair(g_t, x, y).reindex(ref_t.index)[r.metric] - ref_t[r.metric]).to_numpy(float)
        ok = ~(np.isnan(d_to_s) | np.isnan(d_t_s))
        diff_s = d_to_s[ok] - d_t_s[ok]
        v_to = ("ahead" if r.delta_mean > 0 else "behind") if r.p_signflip_two_sided < 0.05 else "not separated"
        v_t = ("ahead" if float(rt["delta_mean"]) > 0 else "behind") if float(rt["p_signflip_two_sided"]) < 0.05 else "not separated"
        vc_rows.append({
            "model": r.model, "q": int(r.q), "kind": r.kind, "metric": r.metric, "a": r.a, "b": r.b,
            "n_seeds": int(r.n_seeds), "to_a_mean": float(r.a_mean), "t_a_mean": float(rt["a_mean"]),
            "to_b_mean": float(r.b_mean), "t_b_mean": float(rt["b_mean"]),
            "to_delta": float(r.delta_mean), "t_delta": float(rt["delta_mean"]),
            "diff_delta_to_minus_t": float(r.delta_mean - float(rt["delta_mean"])),
            "to_seed_delta_min": float(np.nanmin(d_to_s)), "to_seed_delta_max": float(np.nanmax(d_to_s)),
            "seed_diff_delta_min": float(diff_s.min()) if len(diff_s) else float("nan"),
            "seed_diff_delta_max": float(diff_s.max()) if len(diff_s) else float("nan"),
            "to_p_signflip_two_sided": float(r.p_signflip_two_sided),
            "t_p_signflip_two_sided": float(rt["p_signflip_two_sided"]),
            "to_verdict": v_to, "t_verdict": v_t, "status": "SAME" if v_to == v_t else "CHANGED",
        })
    d_vc = check_df(pd.read_csv(os.path.join(HERE, "variant_comparison.csv")), pd.DataFrame(vc_rows), "variant_comparison.csv")

    dec = json.load(open(os.path.join(HERE, "decision.json"), encoding="utf-8"))
    st_to = comp_to[comp_to.kind == "stack"]
    q_gains = int(((st_to["a"].isin(["stack_q1", "stack_q025"])) & (st_to["delta_mean"] > 0) & (st_to["p_signflip_two_sided"] < 0.05)).sum())
    exp_v = "SAME" if q_gains == 0 else "CHANGED"
    if dec["q_stack_significant_gains_to"] != q_gains or dec["experiment_verdict"] != exp_v:
        raise RuntimeError("decision.json verdict mismatch")

    print(
        f"recompute_independent=PASS all_results={d_res:.3e} diversity={d_div:.3e} "
        f"comparison={d_comp:.3e} variant_comparison={d_vc:.3e} stored_T={d_stored:.3e} verdict={exp_v}"
    )


if __name__ == "__main__":
    main()
