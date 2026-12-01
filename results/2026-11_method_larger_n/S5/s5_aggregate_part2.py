#!/usr/bin/env python
"""(part 1 header) S5 aggregation (RUNBOOK_S5.md): parts/*.json -> all_results.csv, gaps_*.csv, wallclock.csv, trend.csv, primary.csv, reading.csv, curves png.
The test-row bootstrap reads per-row scores from ~/orcd/pool/s5_scale/scores (stay on ORCD); only aggregates are written."""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats as sps
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s5_lib as L
SC = os.path.join(L.WORK, "scores"); MARGIN = 0.005; B = 1000
rows = [r for f in sorted(glob.glob(f"{HERE}/parts/*.json")) for r in json.load(open(f))]
df = pd.read_csv(f"{HERE}/all_results.csv"); df["N"] = df["N"].astype(str)
YTE = {}
def yte(enc, lab):
    if (enc, lab) not in YTE:
        _, y, _, te = L.load_pub(lab) if enc == "pub" else L.load(enc, lab); YTE[(enc, lab)] = (y[te], te)
    return YTE[(enc, lab)][0]
def scores(arm, lab, enc, q, N, draws, m):
    nm = "full" if N == "full" else ("seed" if arm == "coreset9" else int(N))
    return np.stack([np.load(f"{SC}/{arm}_{lab}_{enc}_{q}_{nm}_{d}.npz")[m] for d in draws])
def gap(arm, lab, enc, q, N, other="rbf_tuned", b=B, seed=0):
    g = df[(df.arm == arm) & (df.label == lab) & (df.encoder == enc) & (df.q == q) & (df.N == str(N))]
    draws = sorted(g.draw.unique())
    pt, lo, hi, reps = L.boot_gap(yte(enc, lab), scores(arm, lab, enc, q, N, draws, "quantum_tuned"), scores(arm, lab, enc, q, N, draws, other), B=b, seed=seed)
    return pt, lo, hi, reps, g, draws
lg = df[df.arm.isin(["large", "pub"])].copy(); lg["arm"] = np.where(lg.arm == "pub", "pub", "large")
# ---------------- sampling arms (insurance): gap by arm at matching N
A = []
for arm, Ns in (("large", [2000, 8000, 16000]), ("gradmatch_rep", [2000, 8000, 16000]), ("uncert_rep", [2000, 8000, 16000]), ("coreset9", ["seed"])):
    for enc in L.ENC_DIR:
        for q in (8, 12, 16):
            for N in Ns:
                try:
                    pt, lo, hi, _, g, draws = gap(arm, "ins", enc, q, N, b=300, seed=q)
                except Exception:
                    continue
                A.append(dict(arm=arm, encoder=enc, q=q, N=N, n_draws=len(draws), N_train=int(g.N_train.mean()), gap_auc=pt, ci90_low=lo, ci90_high=hi))
pd.DataFrame(A).to_csv(f"{HERE}/gaps_arms.csv", index=False)
# ---------------- low-N arm
lo_ = df[df.arm == "low"]; LN = []; rs = np.random.RandomState(0)
for (enc, q, N), g in lo_.groupby(["encoder", "q", "N_train"]):
    a = g[g.method == "quantum_tuned"].set_index("draw").auc; b = g[g.method == "rbf_tuned"].set_index("draw").auc; c = g[g.method == "logreg_q_tuned"].set_index("draw").auc
    dlt = (a - b).dropna().values; dl2 = (a - c).dropna().values
    bs = [rs.choice(dlt, len(dlt)).mean() for _ in range(2000)]
    sf = np.mean([abs((dlt * rs.choice([-1, 1], len(dlt))).mean()) >= abs(dlt.mean()) for _ in range(5000)])
    LN.append(dict(encoder=enc, q=q, N_train=N, n_draws=len(dlt), auc_quantum=a.mean(), auc_rbf=b.mean(), gap_vs_rbf=dlt.mean(), ci90_low=np.percentile(bs, 5), ci90_high=np.percentile(bs, 95),
                   p_signflip=sf, wins=int((dlt > 0).sum()), gap_vs_logreg_q=dl2.mean()))
pd.DataFrame(LN).to_csv(f"{HERE}/gaps_low.csv", index=False)
# ---------------- learning curves and compute curves
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
for lab in ("ins", "pe", "sd"):
    fig, ax = plt.subplots(2, 3, figsize=(15, 8), sharey="row")
    for i, enc in enumerate(L.ENC_DIR):
        for j, q in enumerate((8, 12, 16)):
            g = lg[(lg.label == lab) & (lg.encoder == enc) & (lg.q == q)]
            for m, col in (("quantum_tuned", "C3"), ("rbf_tuned", "C0"), ("logreg_q_tuned", "C2"), ("logreg_full_tuned", "k")):
                if m == "logreg_full_tuned": g2 = lg[(lg.label == lab) & (lg.encoder == enc) & (lg.q == 8) & (lg.method == m)]
                else: g2 = g[g.method == m]
                s = g2.groupby("N_train").auc.agg(["mean", "std"]).reset_index()
                ax[i, j].errorbar(s.N_train, s["mean"], yerr=s["std"].fillna(0), label=m, color=col, marker="o", ms=3)
            ax[i, j].set_xscale("log"); ax[i, j].set_title(f"{lab} {enc} q={q}"); ax[i, j].set_xlabel("training rows N"); ax[i, j].set_ylabel("test AUC")
    ax[0, 0].legend(); fig.tight_layout(); fig.savefig(f"{HERE}/learning_curves_{lab}.png", dpi=110); plt.close(fig)
for nm in L.PUB:
    g0 = lg[(lg.label == nm) & (lg.encoder == "pub")]
    if g0.empty: continue
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for j, q in enumerate((8, 12, 16)):
        for m, col in (("quantum_tuned", "C3"), ("rbf_tuned", "C0"), ("logreg_q_tuned", "C2"), ("logreg_full_tuned", "k")):
            g2 = g0[(g0.method == m) & ((g0.q == 8) if m == "logreg_full_tuned" else (g0.q == q))]
            s = g2.groupby("N_train").auc.agg(["mean", "std"]).reset_index()
            ax[j].errorbar(s.N_train, s["mean"], yerr=s["std"].fillna(0), label=m, color=col, marker="o", ms=3)
        ax[j].set_xscale("log"); ax[j].set_title(f"{nm} q={q}"); ax[j].set_xlabel("training rows N"); ax[j].set_ylabel("test AUC")
    ax[0].legend(); fig.tight_layout(); fig.savefig(f"{HERE}/learning_curves_pub_{nm}.png", dpi=110); plt.close(fig)
W = pd.read_csv(f"{HERE}/wallclock.csv")
if len(W):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for q, col in ((8, "C0"), (12, "C1"), (16, "C3")):
        w = W[(W.label == "ins") & (W.q == q)].groupby("N_train").mean(numeric_only=True).reset_index()
        ax[0].plot(w.N_train, w.quantum_gram_gpu_sec, color=col, marker="o", label=f"quantum q={q}"); ax[0].plot(w.N_train, w.rbf_gram_gpu_sec, color=col, ls="--", label=f"RBF GPU q={q}")
        ax[1].plot(w.N_train, w.rbf_gram_cpu_sec, color=col, marker="o", label=f"RBF CPU q={q}")
        ax[2].plot(w.N_train, w.quantum_fit_sec, color=col, marker="o", label=f"libsvm quantum q={q}"); ax[2].plot(w.N_train, w.rbf_fit_sec, color=col, ls="--", label=f"libsvm RBF q={q}")
    for a_, t in zip(ax, ("Gram on GPU (s)", "RBF Gram on CPU (s)", "libsvm fit (s)")):
        a_.set_xscale("log"); a_.set_yscale("log"); a_.set_xlabel("training rows N"); a_.set_ylabel(t); a_.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{HERE}/compute_curves.png", dpi=110); plt.close(fig)
