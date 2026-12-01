#!/usr/bin/env python
"""S5 aggregation (RUNBOOK_S5.md): parts/*.json -> all_results.csv, gaps_*.csv, wallclock.csv, trend.csv, primary.csv, reading.csv, curves png.
The test-row bootstrap reads per-row scores from ~/orcd/pool/s5_scale/scores (stay on ORCD); only aggregates are written."""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats as sps
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s5_lib as L
SC = os.path.join(L.WORK, "scores"); MARGIN = 0.005; B = 1000
rows = [r for f in sorted(glob.glob(f"{HERE}/parts/*.json")) for r in json.load(open(f))]
df = pd.DataFrame(rows); df["N"] = df["N"].astype(str); df.to_csv(f"{HERE}/all_results.csv", index=False)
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
# ---------------- large arm (random sampling): gaps, wall-clock, trend
lg = df[df.arm.isin(["large", "pub"])].copy(); lg["arm"] = np.where(lg.arm == "pub", "pub", "large"); out, wall = [], []
for (lab, enc, q, N), g in lg.groupby(["label", "encoder", "q", "N"]):
    arm_ = "pub" if enc == "pub" else "large"
    pt, lo, hi, _, gg, draws = gap(arm_, lab, enc, q, N, seed=q)
    pl, llo, lhi, _, _, _ = gap(arm_, lab, enc, q, N, other="logreg_q_tuned", seed=q + 1)
    a = gg[gg.method == "quantum_tuned"].set_index("draw"); b = gg[gg.method == "rbf_tuned"].set_index("draw")
    out.append(dict(label=lab, encoder=enc, q=q, N=N, N_train=int(a.N_train.iloc[0]), n_draws=len(draws), auc_quantum=a.auc.mean(), auc_rbf=b.auc.mean(), gap_auc=pt, ci90_low=lo, ci90_high=hi,
                    gap_draw_sd=(a.auc - b.auc).std(ddof=1) if len(draws) > 1 else np.nan, gap_vs_logreg_q=pl, vs_lr_ci90_low=llo, vs_lr_ci90_high=lhi, gap_f1=(a.f1 - b.f1).mean(),
                    equivalent=bool(lo > -MARGIN and hi < MARGIN)))
    wall.append(dict(label=lab, encoder=enc, q=q, N=N, N_train=int(a.N_train.iloc[0]), quantum_gram_gpu_sec=a.gram_sec.mean(), rbf_gram_gpu_sec=b.gram_sec.mean(), rbf_gram_cpu_sec=b.gram_cpu_sec.mean(),
                     quantum_fit_sec=a.fit_sec.mean(), rbf_fit_sec=b.fit_sec.mean(), tune_sec=a.tune_sec.mean()))
G = pd.DataFrame(out).sort_values(["label", "encoder", "q", "N_train"]); G.to_csv(f"{HERE}/gaps_large.csv", index=False)
pd.DataFrame(wall).sort_values(["label", "encoder", "q", "N_train"]).to_csv(f"{HERE}/wallclock.csv", index=False)
T = []
for (lab, enc, q), g in G.groupby(["label", "encoder", "q"]):
    if len(g) < 3: continue
    lr = sps.linregress(np.log(g.N_train.values.astype(float)), g.gap_auc.values)
    T.append(dict(label=lab, encoder=enc, q=q, slope_per_doubling=lr.slope * np.log(2), slope_p=lr.pvalue, gap_smallest=g.gap_auc.iloc[0], gap_largest=g.gap_auc.iloc[-1],
                  ci90_low_largest=g.ci90_low.iloc[-1], ci90_high_largest=g.ci90_high.iloc[-1]))
T = pd.DataFrame(T); T.to_csv(f"{HERE}/trend.csv", index=False)
R = []
for (lab, q), g in T.groupby(["label", "q"]):
    ok = len(g) == (1 if lab in L.PUB else 2) and bool(((g.slope_per_doubling > 0) & (g.gap_largest > g.gap_smallest) & (g.ci90_low_largest > MARGIN)).all())
    R.append(dict(label=lab, q=q, advantage_supported_at_scale=ok, equivalent_both_encoders=bool(((g.ci90_low_largest > -MARGIN) & (g.ci90_high_largest < MARGIN)).all())))
pd.DataFrame(R).to_csv(f"{HERE}/reading.csv", index=False)
# ---------------- primary contrasts: full pool, per encoder and label, q chosen by quantum inner-CV AUC; Holm over the six
P = []
for lab, enc in [(l, e) for l in ("ins", "pe", "sd") for e in L.ENC_DIR] + [(n, "pub") for n in L.PUB]:
    if True:
        g = lg[(lg.label == lab) & (lg.encoder == enc) & (lg.N == "full") & (lg.method == "quantum_tuned")]
        if g.empty: continue
        qb = int(g.loc[g.cv_auc.idxmax(), "q"])
        pt, lo, hi, reps, _, _ = gap("pub" if enc == "pub" else "large", lab, enc, qb, "full", b=2000, seed=11)
        reps = reps[~np.isnan(reps)]
        p_adv = (np.sum(reps <= MARGIN) + 1) / (len(reps) + 1)                         # one-sided, H0: gap <= +0.005
        p_eq = max((np.sum(reps <= -MARGIN) + 1) / (len(reps) + 1), (np.sum(reps >= MARGIN) + 1) / (len(reps) + 1))   # TOST
        P.append(dict(label=lab, encoder=enc, q_chosen=qb, gap_auc=pt, ci90_low=lo, ci90_high=hi, p_advantage=p_adv, p_equivalence=p_eq))
P = pd.DataFrame(P)
P["family"] = np.where(P.encoder == "pub", "public (5)", "medical (6)")
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, ix in enumerate(o):
        run = max(run, (m - i) * p[ix]); adj[ix] = min(1, run)
    return adj
if len(P):
    for fam, ix in P.groupby("family").groups.items():       # Holm within each pre-declared family of primary contrasts
        P.loc[ix, "p_advantage_holm"] = holm(P.loc[ix, "p_advantage"]); P.loc[ix, "p_equivalence_holm"] = holm(P.loc[ix, "p_equivalence"])
    P["advantage"] = P.p_advantage_holm < 0.05; P["equivalent"] = P.p_equivalence_holm < 0.05
P.to_csv(f"{HERE}/primary.csv", index=False)
# ---------------- best classical (tuned full-embedding logreg) vs best quantum (q by inner-CV AUC), per label, encoder, N, draw
best = []
for (lab, enc, N), g in lg.groupby(["label", "encoder", "N"]):
    for d in sorted(g.draw.unique()):
        gq = g[(g.method == "quantum_tuned") & (g.draw == d)]; lr = g[(g.method == "logreg_full_tuned") & (g.draw == d)]
        if gq.empty or lr.empty: continue
        r = gq.loc[gq.cv_auc.idxmax()]
        best.append(dict(label=lab, encoder=enc, N=N, N_train=int(r.N_train), draw=d, q_best=int(r.q), auc_best_quantum=r.auc, auc_logreg_full=float(lr.auc.iloc[0])))
pd.DataFrame(best).to_csv(f"{HERE}/best_vs_best.csv", index=False)
# ---------------- sampling arms (insurance): gap by arm at matching N
A = []
for arm, Ns in (("large", [2000, 8000, 16000]), ("gradmatch_rep", [2000, 8000, 16000]), ("uncert_rep", [2000, 8000, 16000]), ("coreset9", ["seed"])):
    for enc in L.ENC_DIR:
        for q in (8, 12, 16):
            for N in Ns:
                try:
                    pt, lo, hi, _, g, draws = gap(arm, "ins", enc, q, N, seed=q)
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
print(P.round(4).to_string()); print(pd.DataFrame(R)); print(T.round(4).to_string())
