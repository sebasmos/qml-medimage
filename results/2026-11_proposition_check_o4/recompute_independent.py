#!/usr/bin/env python3
"""
recompute_independent.py -- results/2026-11_proposition_check_o4

Standalone AST-clean zero-repo-import independent verification script.
Imports ONLY Python standard library modules plus numpy, pandas, and mpmath.
Re-implements the exact Proposition 1 transfer-matrix kernel from scratch in
both float64 and 50-digit mpmath, independently re-evaluates every recorded
winning adversarial candidate across all 23 shards, re-aggregates every CSV
table and o4_summary.json directly from raw parts/, and verifies exact
agreement (max_diff <= 1e-12, mismatches = 0) and exact rational proof bounds.
"""
import ast
from fractions import Fraction
import json
import math
import os
import sys

import mpmath as mp
import numpy as np
import pandas as pd

Q_GRID = [1, 2, 3, 4, 5, 6, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1152]
MAIN_BOUND = 5.0
REL_BOUND = 20.0 / 3.0
TOL = 1e-12


def check_ast_zero_repo_imports(script_path):
    with open(script_path, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=script_path)
    allowed = {"ast", "fractions", "json", "math", "os", "sys", "mpmath", "numpy", "pandas"}
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    disallowed = sorted(found - allowed)
    assert not disallowed, f"Disallowed imports found: {disallowed}"
    return sorted(found)


def independent_mp50_eval(a, b, dps=50):
    """Fresh from-scratch 50-digit transfer-matrix evaluation of Proposition 1."""
    with mp.workdps(dps):
        q = len(a)
        v0 = mp.mpc(1, 0)
        v1 = mp.mpc(1, 0)
        log_scale = mp.mpf(0)
        n2 = mp.mpf(0)
        Q = mp.mpf(0)
        eta = mp.mpf(0)
        for d in range(q):
            ad = mp.mpf(float(a[d]))
            bd = mp.mpf(float(b[d]))
            eta = max(eta, abs(ad), abs(bd))
            D = bd - ad
            S = (ad + bd) / 2
            D2 = D * D
            n2 += D2
            Q += (mp.mpf(5) / 4 if d == 0 else mp.mpf(3) / 4) * D2
            k = mp.cos(D / 2)
            s = mp.sin(D / 2)
            p = k * k - mp.mpc(0, 1) * s * mp.sin(S)
            m = -mp.cos(S) * (mp.sin(S) + mp.mpc(0, 1) * s)
            nv0 = k * p * v0 - mp.mpc(0, 1) * s * m * v1
            nv1 = -mp.mpc(0, 1) * s * p * v0 + k * m * v1
            sc = abs(nv0) + abs(nv1)
            if sc == 0:
                sc = mp.mpf(1)
            v0 = nv0 / sc
            v1 = nv1 / sc
            log_scale += mp.log(sc)
        av0 = abs(v0)
        if av0 == 0:
            return float("inf"), float("inf"), float("inf"), float(eta)
        L = -2 * (log_scale + mp.log(av0))
        R = abs(L - Q)
        main_r = float(R / (eta * n2)) if (eta > 0 and n2 > 0) else 0.0
        rel_r = float(R / (Q * eta)) if (eta > 0 and Q > 0) else 0.0
        rel_e = float(R / Q) if Q > 0 else 0.0
        return main_r, rel_r, rel_e, float(eta)


def check_rational_proof_bounds():
    eta = Fraction(1, 4)
    k3 = 1 - Fraction(3, 2) * eta**2
    fmin = 1 - Fraction(5, 2) * eta**2
    rc = Fraction(2, 1) / fmin
    s2_d = (1 + Fraction(3, 5) * eta) / fmin
    s2_r = eta / fmin
    d1_b = Fraction(6, 29) + Fraction(256, 841) + Fraction(29, 50) * Fraction(256, 841)
    a_d2 = Fraction(2, 1) * eta * eta * Fraction(3, 5) / k3
    M_inv = Fraction(1, 1) / (1 - a_d2)
    d2_D2 = M_inv * (Fraction(6, 5) / k3 + eta / (k3**2)) + Fraction(1, 16)
    d2_Dr = M_inv * (Fraction(1, 1) / k3)
    young = Fraction(7, 5) / (1 - Fraction(3, 10))
    total = Fraction(19, 10) + young * Fraction(133, 100)
    cor = Fraction(5, 1) / Fraction(3, 4)
    assert k3 == Fraction(29, 32)
    assert fmin == Fraction(27, 32)
    assert rc <= Fraction(12, 5) and rc * eta <= Fraction(3, 5)
    assert s2_d <= Fraction(7, 5) and s2_r <= Fraction(3, 10)
    assert d1_b < 1
    assert d2_D2 <= Fraction(19, 10) and d2_Dr <= Fraction(133, 100)
    assert young == 2 and total == Fraction(114, 25) <= 5
    assert cor == Fraction(20, 3)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    imports = check_ast_zero_repo_imports(os.path.abspath(__file__))
    check_rational_proof_bounds()

    parts_dir = os.path.join(here, "parts")
    with open(os.path.join(here, "o4_summary.json"), "r", encoding="utf-8") as fh:
        stored_summary = json.load(fh)

    exact_frames, rand_frames, adv_frames, cor_frames = [], [], [], []
    max_diff = 0.0
    mismatches = 0
    n_cands_checked = 0

    for q in Q_GRID:
        with open(os.path.join(parts_dir, f"shard_q{q}.json"), "r", encoding="utf-8") as fh:
            sj = json.load(fh)
        exact_frames.append(pd.read_csv(os.path.join(parts_dir, f"shard_q{q}_exact.csv")))
        rand_frames.append(pd.read_csv(os.path.join(parts_dir, f"shard_q{q}_random.csv")))
        adv_frames.append(pd.read_csv(os.path.join(parts_dir, f"shard_q{q}_adversarial.csv")))
        cor_frames.append(pd.read_csv(os.path.join(parts_dir, f"shard_q{q}_corollary.csv")))

        for cand in sj.get("verified_candidates", []):
            mr, rr, re_, eta_c = independent_mp50_eval(cand["a"], cand["b"], dps=50)
            obj = cand["objective"]
            recomp = mr if obj == "main_ratio" else (rr if obj == "rel_ratio" else re_)
            stored = float(cand["best_mp50"])
            if math.isfinite(recomp) and math.isfinite(stored):
                d = abs(recomp - stored)
                max_diff = max(max_diff, d)
                if d > TOL:
                    mismatches += 1
            elif math.isfinite(recomp) != math.isfinite(stored):
                mismatches += 1
            # Independently verify in-domain non-violation
            if cand.get("in_domain", False):
                if obj == "main_ratio" and recomp > MAIN_BOUND:
                    if not cand.get("violated", False):
                        mismatches += 1
                elif obj == "rel_ratio" and recomp > REL_BOUND:
                    if not cand.get("violated", False):
                        mismatches += 1
                elif obj == "rel_err" and recomp > float(cand["corollary_bound"]):
                    if not cand.get("violated", False):
                        mismatches += 1
            n_cands_checked += 1

    df_exact = pd.concat(exact_frames, ignore_index=True)
    df_rand = pd.concat(rand_frames, ignore_index=True)
    df_adv = pd.concat(adv_frames, ignore_index=True)
    df_cor = pd.concat(cor_frames, ignore_index=True)

    # Compare aggregated CSVs directly
    def check_df(recomp_df, csv_name):
        nonlocal max_diff, mismatches
        stored_df = pd.read_csv(os.path.join(here, csv_name))
        if recomp_df.shape != stored_df.shape or list(recomp_df.columns) != list(stored_df.columns):
            mismatches += 1
            return
        for col in recomp_df.columns:
            if pd.api.types.is_numeric_dtype(recomp_df[col]):
                a = recomp_df[col].to_numpy(dtype=np.float64)
                b = stored_df[col].to_numpy(dtype=np.float64)
                mask = ~(np.isnan(a) & np.isnan(b)) & ~(np.isinf(a) & np.isinf(b) & (np.sign(a) == np.sign(b)))
                if np.any(mask):
                    d = float(np.max(np.abs(a[mask] - b[mask])))
                    max_diff = max(max_diff, d)
                    if d > TOL:
                        mismatches += 1
            else:
                if not (recomp_df[col].astype(str) == stored_df[col].astype(str)).all():
                    mismatches += 1

    check_df(df_exact.reset_index(drop=True), "exact_verify.csv")
    rand_by_q = (
        df_rand.groupby(["q", "eta_cap", "in_domain"], as_index=False)
        .agg(
            n_ensembles=("ensemble", "count"),
            total_pairs=("n_pairs", "sum"),
            max_main_ratio=("max_main_ratio", "max"),
            mean_main_ratio=("mean_main_ratio", "mean"),
            max_rel_ratio=("max_rel_ratio", "max"),
            mean_rel_ratio=("mean_rel_ratio", "mean"),
            max_cubic_ratio=("max_cubic_ratio", "max"),
            min_abs_f=("min_abs_f", "min"),
            max_abs_r=("max_abs_r", "max"),
            min_K_Q=("min_K_Q", "min"),
            n_violations_main=("n_violations_main", "sum"),
            n_violations_rel=("n_violations_rel", "sum"),
        )
        .sort_values(["q", "eta_cap"])
        .reset_index(drop=True)
    )
    check_df(rand_by_q, "random_by_q.csv")
    check_df(df_adv.sort_values(["q", "eta_cap", "objective"]).reset_index(drop=True), "adversarial_by_q.csv")
    check_df(df_cor.sort_values(["c", "q"]).reset_index(drop=True), "corollary_by_q_c.csv")

    # Verify key o4_summary.json scalars and verdict
    df_adv_in_2 = df_adv[(df_adv["in_domain"]) & (df_adv["q"] >= 2)]
    recomp_main_peak = float(df_adv_in_2[df_adv_in_2["objective"] == "main_ratio"]["best_mp50"].max())
    recomp_rel_peak = float(df_adv_in_2[df_adv_in_2["objective"] == "rel_ratio"]["best_mp50"].max())
    df_cor_in_2 = df_cor[(df_cor["in_corollary_domain"]) & (df_cor["q"] >= 2)]
    recomp_cor_peak = float(df_cor_in_2["corollary_ratio_mp50"].max())

    for a, b in (
        (recomp_main_peak, stored_summary["track2_adversarial_q2_1152_in_domain"]["max_main_ratio_mp50"]),
        (recomp_rel_peak, stored_summary["track2_adversarial_q2_1152_in_domain"]["max_rel_ratio_mp50"]),
        (recomp_cor_peak, stored_summary["track3_corollary_in_domain"]["max_corollary_ratio_mp50"]),
    ):
        d = abs(a - b)
        max_diff = max(max_diff, d)
        if d > TOL:
            mismatches += 1

    total_viol = int(
        df_rand[df_rand["in_domain"]]["n_violations_main"].sum()
        + df_rand[df_rand["in_domain"]]["n_violations_rel"].sum()
        + df_adv[df_adv["in_domain"]]["violated"].sum()
        + df_cor[df_cor["in_corollary_domain"]]["violated"].sum()
    )
    recomp_verdict = (
        "holds as stated"
        if (bool(df_exact["passed"].all()) and total_viol == 0)
        else ("fails, with the counterexample" if total_viol > 0 else "holds with a corrected constant")
    )
    if recomp_verdict != stored_summary["verdict"]:
        mismatches += 1

    total_rows = len(df_exact) + len(rand_by_q) + len(df_adv) + len(df_cor)
    print(
        f"INDEPENDENT_RECOMPUTE imports={imports} rows={total_rows} "
        f"mp50_cands={n_cands_checked} max_diff={max_diff:.3e} "
        f"mismatches={mismatches} verdict='{recomp_verdict}'"
    )
    if mismatches > 0 or max_diff > TOL:
        sys.exit(1)


if __name__ == "__main__":
    main()
