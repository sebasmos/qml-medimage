#!/usr/bin/env python
"""S8 figures from the aggregate CSVs (no per-row data)."""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
ENCS = ["rad-dino", "medsiglip"]; QS = [8, 12, 16]; OKABE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})
rd = lambda f: pd.read_csv(f"{HERE}/{f}")
I, C, PT, PQ, AG, EN = rd("importance_qubit.csv"), rd("components_meta.csv"), rd("pauli_type_importance.csv"), rd("pauli_qubit_importance.csv"), rd("agreement.csv"), rd("entropy_deciles.csv")
N = 8000
# 1 importance bars per qubit (quantum Shapley share) and per observable type (coefficient share of the explicit map)
fig, ax = plt.subplots(2, 6, figsize=(18, 6), gridspec_kw=dict(width_ratios=[8, 12, 16, 12, 12, 12]))
for r, e in enumerate(ENCS):
    for c, q in enumerate(QS):
        s = I[(I.enc == e) & (I.q == q) & (I.N == N) & (I.model == "quantum")].sort_values("qubit"); a = ax[r, c]
        a.bar(s.qubit, s.shap_share, yerr=s.shap_sd / max(s.shap.sum(), 1e-9), color=OKABE[0], capsize=2); a.set_title(f"{e} q={q}: quantum Shapley share", fontsize=8); a.set_xlabel("qubit (PCA component)")
        if c == 0: a.set_ylabel("share of AUC - 0.5")
    for c, q in enumerate(QS):
        s = PT[(PT.enc == e) & (PT.q == q) & (PT.N == N)]; a = ax[r, 3 + c]; a.bar(range(12), s.coef_share, color=[OKABE[1]] * 3 + [OKABE[2]] * 9); a.set_xticks(range(12)); a.set_xticklabels(s["type"], rotation=90, fontsize=6)
        a.set_title(f"{e} q={q}: |coef| share by observable", fontsize=8)
fig.tight_layout(); fig.savefig(f"{HERE}/fig1_importance_qubit_observable.png"); plt.close(fig)
# 2 component-age correlation against importance
fig, ax = plt.subplots(2, 3, figsize=(12, 6.4))
for r, e in enumerate(ENCS):
    for c, q in enumerate(QS):
        s = I[(I.enc == e) & (I.q == q) & (I.N == N) & (I.model == "quantum")].sort_values("qubit"); cc = C[(C.enc == e) & (C.q == q) & (C.N == N)].sort_values("qubit"); a = ax[r, c]
        a.scatter(cc.abs_rho_age, s.shap_share, color=OKABE[0])
        for k, (x, y) in enumerate(zip(cc.abs_rho_age, s.shap_share)): a.annotate(str(k), (x, y), fontsize=6, xytext=(2, 2), textcoords="offset points")
        a.axvline(0.3, color="grey", ls="--", lw=0.8); a.set_xlabel("|Spearman| of component with age"); a.set_ylabel("quantum Shapley share"); a.set_title(f"{e} q={q}, N={N}", fontsize=8)
fig.tight_layout(); fig.savefig(f"{HERE}/fig2_component_age_vs_importance.png"); plt.close(fig)
# 3 quantum versus classical importance
fig, ax = plt.subplots(2, 3, figsize=(12, 6.4))
for r, e in enumerate(ENCS):
    for c, q in enumerate(QS):
        a = ax[r, c]; s = I[(I.enc == e) & (I.q == q) & (I.N == N)]
        x = s[s.model == "quantum"].sort_values("qubit"); y = s[s.model == "rbf"].sort_values("qubit"); z = s[s.model == "lr"].sort_values("qubit")
        a.scatter(x.pi, y.pi, color=OKABE[0], label="tuned RBF"); a.scatter(x.pi, z.pi, color=OKABE[1], marker="s", label="logistic regression")
        m = float(max(x.pi.max(), y.pi.max(), z.pi.max())); a.plot([0, m], [0, m], color="grey", lw=0.8)
        g = AG[(AG.enc == e) & (AG.q == q) & (AG.N == N)].iloc[0]; a.set_title(f"{e} q={q}: Spearman vs RBF {g.sp_pi_q_rbf:.2f}, vs LR {g.sp_pi_q_lr:.2f}", fontsize=8)
        a.set_xlabel("quantum permutation importance (AUC drop)"); a.set_ylabel("classical"); 
        if r == 0 and c == 0: a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{HERE}/fig3_quantum_vs_classical_importance.png"); plt.close(fig)
# 4 entanglement against margin and error
fig, ax = plt.subplots(2, 2, figsize=(10, 6.4))
for r, e in enumerate(ENCS):
    for qi, q in enumerate(QS):
        s = EN[(EN.enc == e) & (EN.q == q) & (EN.N == N)]
        if not len(s): continue
        s = s.iloc[0]; ax[0, r].plot(range(10), [s[f"margin_dec{i}"] for i in range(10)], color=OKABE[qi], marker="o", label=f"q={q}"); ax[1, r].plot(range(10), [s[f"error_dec{i}"] for i in range(10)], color=OKABE[qi], marker="o", label=f"q={q}")
    ax[0, r].set_title(f"{e}, N={N}"); ax[0, r].set_ylabel("mean |decision| (margin)"); ax[1, r].set_ylabel("error rate"); ax[1, r].set_xlabel("middle-cut entanglement entropy decile (0 = lowest)"); ax[0, r].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{HERE}/fig4_entanglement_vs_margin.png"); plt.close(fig)
print("figures written")
