#!/usr/bin/env python
"""K step 5: aggregate the per-set screen CSVs into one comparison table.

Per set and q: mean +- sd over seeds of g(RBF -> Q), g(linear -> Q), s_Q, s_RBF, s_lin, concentration (off-diagonal mean,
effective rank), F1 of balanced QSVM / linear / RBF, and the paired statistics of QSVM F1 minus linear F1 and minus RBF F1
over the seeds (qml_exact.stats.paired_summary: wins/ties/losses, bootstrap CI, sign-flip p).  Writes summary.csv (all q)
and prints a markdown table for q = 8 (and the per-q compact table) to paste into README.md.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.expanduser("~/orcd/pool/code/QML-MedImage-draft")
sys.path.insert(0, REPO)
from qml_exact import stats as qst  # noqa: E402

ORDER = ["medsiglip-v2", "rad-dino", "vit32-timm-cls", "vit32-in21k-cls", "vit32-in21k-mean", "dinov2-base-cls", "dinov2-base-mean",
         "biomedclip", "xraysiglip"]


def ms(x, d=3):
    return f"{np.mean(x):.{d}f} +- {np.std(x, ddof=1):.{d}f}" if len(x) > 1 else f"{np.mean(x):.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="results/2026-11_extract folder holding <set>/screen.csv")
    a = ap.parse_args()
    frames = []
    for fn in sorted(glob.glob(f"{a.results}/*/screen.csv")):
        frames.append(pd.read_csv(fn))
    D = pd.concat(frames, ignore_index=True)
    sets = [s for s in ORDER if s in set(D["set"])] + sorted(set(D["set"]) - set(ORDER))
    rows = []
    for s in sets:
        for q, g in D[D["set"] == s].groupby("q"):
            g = g.sort_values("seed")
            r = dict(set=s, model=g["model"].iloc[0], q=q, n_seeds=len(g), seeds=",".join(map(str, g["seed"])), dim=int(g["dim"].iloc[0]),
                     n_train=int(g["n_train"].iloc[0]), n_test=int(g["n_test"].iloc[0]))
            for c in ["g_rbf_to_q", "g_lin_to_q", "g_q_to_rbf", "g_q_to_lin", "s_q", "s_rbf", "s_lin", "ratio_rbf", "ratio_lin",
                      "g_rbf_to_q_lam1e-3", "g_lin_to_q_lam1e-3", "s_q_lam1e-3", "s_rbf_lam1e-3",
                      "conc_offdiag_mean", "conc_offdiag_sd", "conc_offdiag_frac_lt_1e-3", "conc_eff_rank", "conc_rbf_offdiag_mean",
                      "f1_qsvm", "f1_lin", "f1_rbf", "acc_qsvm", "acc_lin", "acc_rbf", "auc_qsvm", "auc_lin", "auc_rbf"]:
                r[f"{c}_mean"] = g[c].mean()
                r[f"{c}_sd"] = g[c].std(ddof=1)
            r["sqrt_N"] = float(np.sqrt(g["n_train"].iloc[0]))
            for base in ["lin", "rbf"]:
                ps = qst.paired_summary(g["f1_qsvm"].values, g[f"f1_{base}"].values)
                for k, v in ps.items():
                    r[f"qsvm_vs_{base}_{k}"] = v
            rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(f"{a.results}/summary.csv", index=False)
    print("wrote", f"{a.results}/summary.csv", len(S), "rows\n")

    # markdown, q = 8
    md = ["| set | model | dim | g(RBF->Q) | g(lin->Q) | s_Q | s_RBF | s_lin | eff. rank K_Q | off-diag mean K_Q | F1 QSVM | F1 linear | F1 RBF | QSVM - lin: mean [95 % CI], W/T/L, p | QSVM - RBF: mean [95 % CI], W/T/L, p |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in sets:
        g = D[(D["set"] == s) & (D["q"] == 8)].sort_values("seed")
        if not len(g):
            continue
        r = S[(S["set"] == s) & (S["q"] == 8)].iloc[0]
        cell = []
        for base in ["lin", "rbf"]:
            cell.append(f"{r[f'qsvm_vs_{base}_delta_mean']:+.3f} [{r[f'qsvm_vs_{base}_ci_low_95']:+.3f}, {r[f'qsvm_vs_{base}_ci_high_95']:+.3f}], "
                        f"{int(r[f'qsvm_vs_{base}_wins'])}/{int(r[f'qsvm_vs_{base}_ties'])}/{int(r[f'qsvm_vs_{base}_losses'])}, p = {r[f'qsvm_vs_{base}_p_signflip_two_sided']:.3f}")
        md.append(f"| {s} | {r['model']} | {int(r['dim'])} | {ms(g['g_rbf_to_q'], 2)} | {ms(g['g_lin_to_q'], 2)} | {ms(g['s_q'], 1)} | {ms(g['s_rbf'], 1)} | "
                  f"{ms(g['s_lin'], 1)} | {ms(g['conc_eff_rank'], 1)} | {ms(g['conc_offdiag_mean'], 3)} | {ms(g['f1_qsvm'])} | {ms(g['f1_lin'])} | {ms(g['f1_rbf'])} | {cell[0]} | {cell[1]} |")
    print("## q = 8, seeds 0-9 (mean +- sd over seeds; lambda = 1e-2 N; sqrt(N) = %.1f)\n" % S["sqrt_N"].iloc[0])
    print("\n".join(md))
    print("\n## all q (mean over seeds)\n")
    md2 = ["| set | q | g(RBF->Q) | g(lin->Q) | s_Q | s_RBF | eff. rank | F1 QSVM | F1 lin | F1 RBF | d(QSVM-lin) | d(QSVM-RBF) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in S.iterrows():
        md2.append(f"| {r['set']} | {int(r['q'])} | {r['g_rbf_to_q_mean']:.2f} | {r['g_lin_to_q_mean']:.2f} | {r['s_q_mean']:.1f} | {r['s_rbf_mean']:.1f} | "
                   f"{r['conc_eff_rank_mean']:.1f} | {r['f1_qsvm_mean']:.3f} | {r['f1_lin_mean']:.3f} | {r['f1_rbf_mean']:.3f} | "
                   f"{r['qsvm_vs_lin_delta_mean']:+.3f} (p={r['qsvm_vs_lin_p_signflip_two_sided']:.2f}) | {r['qsvm_vs_rbf_delta_mean']:+.3f} (p={r['qsvm_vs_rbf_p_signflip_two_sided']:.2f}) |")
    print("\n".join(md2))


if __name__ == "__main__":
    main()
