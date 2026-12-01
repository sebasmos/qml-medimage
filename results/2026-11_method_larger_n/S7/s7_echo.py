"""S7 task C: second imaging cohort = MIMIC-IV-Echo study embeddings (built by s7_echo_cohort.py), insurance and gender labels.
Split: 20 percent of PATIENTS (stratified by the label of their first study, RandomState(2026)) form the fixed test set; training rows are the
studies of the other patients (patient-disjoint).  Per-row test scores stay on the cluster; the aggregator bootstraps test PATIENTS."""
import os
import numpy as np
import s7_lib as L
MODELS = ["vjepa2-vitl", "vjepa2.1-vitl-mimic-pt-100"]; LABELS = ["ins", "gender"]; DS = [128, "full"]; NS = [1000, 2000, 4000, "full"]; DRAWS = 3


def tasks():
    out = []
    for N in reversed(NS):
        for lab in LABELS:
            for m in MODELS:
                for d in reversed(DS):
                    for dr in range(1 if N == "full" else DRAWS):
                        out.append(("echo", lab, m, d, N, dr))
    return out


def split(subject, y):
    pats, first = np.unique(subject, return_index=True)
    py = y[first]; rs = np.random.RandomState(2026); te_p = []
    for c in (0, 1):
        pc = pats[py == c]; te_p += list(rs.choice(pc, int(round(0.2 * len(pc))), replace=False))
    te = np.where(np.isin(subject, te_p))[0]
    return np.setdiff1d(np.arange(len(y)), te), te


def load(t):
    arm, lab, m, d, N, dr = t
    p = np.load(f"{L.WORK7}/echo_{m}.npz")
    y = p[lab]; ysplit = p["ins"] if lab == "ins" else p["gender"]
    trp, te = split(p["subject"], ysplit)
    tr = trp if N == "full" else np.random.RandomState(1000 + dr).permutation(trp)[:N]
    return p["X"].astype(np.float64), y, tr, te
