"""Shared helpers of the third-review aggregators (B27 to B33). Aggregates only (no per-patient values; PhysioNet DUA)."""
import glob
import os

import numpy as np
import pandas as pd

HEADLINE = [("HB_cv_select", "bar_cvsel"), ("HB_cv_select", "C7t_cv_select"), ("HB_alignf", "C7t_alignf"), ("HB_cka_select", "C7t_cka_select"), ("pqk_cv", "rbf_cv"), ("fid_cv", "rbf_cv")]
ENC = ["medsiglip-448-v2", "rad-dino"]
USE = ("model", "q", "seed", "label", "planted", "flip", "ntrain", "method", "auc", "auc_Ccv", "C_chosen")


def load_res(d, prefix="res_", full_only=True):
    fs = sorted(glob.glob(os.path.join(d, prefix + "*.csv")))
    if not fs:
        return pd.DataFrame()
    r = pd.concat([pd.read_csv(f, usecols=lambda c: c in USE) for f in fs], ignore_index=True)
    r["planted"] = r.planted.astype(str)
    if full_only:
        r = r[(r.planted == "none") & (r.ntrain > 1000)]
    return r


def per_seed(df, qs, pairs):
    """{(model, label): DataFrame seed x pair} of the per-seed mean over the q of the regime (a seed counts only if every q is present)."""
    out = {}
    for (m, lab), g in df[df.q.isin(qs)].groupby(["model", "label"]):
        P = g.pivot_table(index=["seed", "q"], columns="method", values="auc")
        ok = P.groupby(level="seed").size() == len(qs)
        P = P[P.index.get_level_values("seed").isin(ok[ok].index)].groupby(level="seed").mean()
        D = pd.DataFrame({f"{a}-{b}": P[a] - P[b] for a, b in pairs if a in P and b in P})
        out[(m, lab)] = D
    return out


def boot(d, seed=0):
    d = np.asarray(d, float)
    m = np.random.default_rng(seed).choice(d, size=(10000, len(d)), replace=True).mean(axis=1)
    return float(np.percentile(m, 5)), float(np.percentile(m, 95))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj, run = np.empty(m), 0.0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


def write(out, name, lines):
    t = "\n".join(lines) + "\n"
    assert chr(0x2014) not in t
    open(os.path.join(out, name), "w", encoding="utf-8").write(t)
    return t
