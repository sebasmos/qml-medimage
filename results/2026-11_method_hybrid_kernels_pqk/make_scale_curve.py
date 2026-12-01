#!/usr/bin/env python
"""make_scale_curve.py -- the PQK scale curve asked for in the issue: mean test AUC (20 seeds) against the number of qubits, 4 to 256, per encoder, for the tuned RBF, the tuned fidelity and
projected kernels, and the untuned fidelity kernel (original scale) and fixed-gamma projected kernel that concentrate. Reads b_means.csv (aggregates only); writes scale_curve.png."""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
b = pd.read_csv(os.path.join(HERE, 'b_means.csv'))
QS = [4, 8, 12, 64, 128, 256]
X = list(range(len(QS)))
LINES = [('rbf_cv', 'tuned RBF', '#222222', '-', 'o'), ('fid_cv', 'tuned fidelity kernel', '#1b7837', '-', 's'), ('pqk_cv', 'tuned projected kernel', '#6a3d9a', '-', '^'),
         ('fid_b1', 'fidelity kernel, original scale', '#1b7837', ':', 's'), ('pqk_g1', 'projected kernel, fixed gamma', '#6a3d9a', ':', '^')]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
for ax, (mdl, title) in zip(axes, [('medsiglip-448-v2', 'MedSigLIP'), ('rad-dino', 'RAD-DINO')]):
    for m, lab, col, ls, mk in LINES:
        g = b[(b.model == mdl) & (b.method == m)].set_index('q').auc
        ax.plot(X, [g[q] for q in QS], color=col, linestyle=ls, marker=mk, markersize=5, linewidth=1.8, label=lab)
    lr = b[(b.model == mdl) & (b.method == 'lr_full')].auc.mean()
    ax.axhline(lr, color='#b15928', linestyle='--', linewidth=1.2, label='logistic regression, whole embedding')
    ax.set_xticks(X)
    ax.set_xticklabels([str(q) for q in QS])
    ax.axvline(2.5, color='#999999', linewidth=0.8)
    ax.set_xlabel('qubits (exact statevector up to 12, matrix-product state from 64)')
    ax.set_title(title)
    ax.grid(alpha=0.25)
axes[0].set_ylabel('mean test AUC (20 seeds)')
axes[0].set_ylim(0.48, 0.80)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.17, 1, 1))
fig.savefig(os.path.join(HERE, 'scale_curve.png'), dpi=150)
print('wrote scale_curve.png')
