"""N5 summary: pooled over (encoder, q) cells; paired by (encoder,q,N,draw). Aggregates only."""
import numpy as np, pandas as pd
from scipy import stats
HERE = __import__("os").path.dirname(__import__("os").path.abspath(__file__))
df = pd.read_csv(f"{HERE}/all_results.csv")
LAB = {"pe": "Band A: Pleural Effusion", "sd": "Band B: Support Devices"}
CL = ["linear", "logreg", "rbf", "rbf_cv", "qsvm_b1", "qsvm_b0.25"]
rng = np.random.RandomState(0)
def ci90(x, B=10000):
    m = rng.randint(0, len(x), (B, len(x))); b = x[m].mean(1); return np.percentile(b, [5, 95])
def signflip(x, B=20000):
    s = rng.choice([-1, 1], (B, len(x))); t = np.abs((s * x).mean(1)); return (np.sum(t >= abs(x.mean()) - 1e-12) + 1) / (B + 1)
out = ["# N5 summary (Table 14): quantum-vs-classical gap at N = 2,000 ... 20,000", "",
 "Cohort 20,000 CheXpert-labelled MIMIC-CXR studies (labels: Pleural Effusion = Band A, Support Devices = Band B; NOT insurance). 10 draws per N, encoders rad-dino and medsiglip, q in {8,16}, exact MPS kernel.",
 "F1 of the positive class on the 10 % test part. Pooled over the 4 (encoder, q) cells (40 paired values per N; cells share draws, so CI/p are optimistic). CI = 90 % bootstrap of the mean paired difference; p = two-sided sign-flip. rbf_cv only for N <= 10,000.", ""]
rows = []
for lab, name in LAB.items():
    d = df[df.label == lab]
    out += [f"## {name}", "", "### Mean F1 (pooled over encoder x q)", "", "| N | " + " | ".join(CL) + " |", "|---|" + "---|" * len(CL)]
    for N, g in d.groupby("N"):
        out.append(f"| {N} | " + " | ".join(f"{g[g.model==m].f1.mean():.3f}" if (g.model==m).any() else "-" for m in CL) + " |")
    for a in ["qsvm_b1", "qsvm_b0.25"]:
        out += ["", f"### {a} minus classical (F1, mean [90% CI], p)", "", "| N | " + " | ".join(c for c in CL if not c.startswith("qsvm")) + " |", "|---|" + "---|" * 4]
        for N, g in d.groupby("N"):
            cells = []
            for b in ["linear", "logreg", "rbf", "rbf_cv"]:
                A = g[g.model == a].set_index(["encoder", "q", "draw"]).f1; B = g[g.model == b].set_index(["encoder", "q", "draw"]).f1
                if len(B) == 0: cells.append("-"); continue
                x = (A - B).dropna().values; lo, hi = ci90(x); p = signflip(x)
                cells.append(f"{x.mean():+.3f} [{lo:+.3f},{hi:+.3f}] p={p:.4f}")
                rows.append(dict(label=lab, qsvm=a, classical=b, N=N, n_pairs=len(x), gap=x.mean(), ci90_low=lo, ci90_high=hi, p_signflip=p))
            out.append(f"| {N} | " + " | ".join(cells) + " |")
    out += [""]
pool = pd.DataFrame(rows); pool.to_csv(f"{HERE}/comparison_pooled.csv", index=False)
out += ["## Does the gap change with N? (OLS of per-pair gap on ln N, all N, pooled pairs)", "", "| label | qsvm | vs | gap@2000 | gap@20000 | slope per doubling | slope p |", "|---|---|---|---|---|---|---|"]
for lab in LAB:
    for a in ["qsvm_b1", "qsvm_b0.25"]:
        for b in ["linear", "logreg", "rbf"]:
            d = df[df.label == lab]
            A = d[d.model == a].set_index(["encoder", "q", "N", "draw"]).f1; B = d[d.model == b].set_index(["encoder", "q", "N", "draw"]).f1
            gp = (A - B).dropna(); ln = np.log(gp.index.get_level_values("N").values.astype(float)); lr = stats.linregress(ln, gp.values)
            m = gp.groupby(level="N").mean()
            out.append(f"| {lab} | {a} | {b} | {m.iloc[0]:+.3f} | {m.iloc[-1]:+.3f} | {lr.slope*np.log(2):+.4f} | {lr.pvalue:.3g} |")
open(f"{HERE}/summary.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
