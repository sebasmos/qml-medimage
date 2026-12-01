#!/usr/bin/env python
"""B31a aggregator (RUNBOOK row B31a, reading applied mechanically): Holm recomputed on AUC rows only and on the pre-declared hybrid-against-C7t family, from the stored raw p of the contrast tables."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agg_common import holm, write  # noqa: E402

TABLES = {"b_contrasts.csv": ("p_holm", ["regime", "model"]), "c1_contrasts.csv": ("p_holm", ["planted", "flip", "model"]), "c2_contrasts.csv": ("p_holm_all", ["ntrain", "model"]), "c3_contrasts.csv": ("p_holm_all", ["label", "model"])}
HB = ["HB_avg", "HB_cka_select", "HB_cv_select", "HB_alignf"]
rows, L = [], ["# B31a summary: Holm families of the contrast tables (reading of RUNBOOK row B31a applied mechanically)", ""]
allsame = True
for f, (col, keys) in TABLES.items():
    T = pd.read_csv(f)
    T["stored"] = T[col]
    A = T[T.metric == "auc"].copy()
    A["holm_auc"] = holm(A.p.values)
    A["is_family"] = A.a.isin(HB) & (A.b == A.a.str.replace("HB_", "C7t_", regex=False))
    A["holm_family"] = np.nan
    if A.is_family.any():
        A.loc[A.is_family, "holm_family"] = holm(A.loc[A.is_family, "p"].values)
    A["s_stored"] = A.stored < 0.05
    A["s_auc"] = A.holm_auc < 0.05
    A["s_fam"] = np.where(A.is_family, A.holm_family < 0.05, A.s_stored)
    chg = A[(A.s_stored != A.s_auc) | (A.s_stored != A.s_fam)]
    allsame &= chg.empty
    A.insert(0, "table", f)
    rows.append(A)
    L += [f"**{f}** (stored adjustment `{col}`): AUC rows {len(A)}, family rows {int(A.is_family.sum())}; below 0.05: stored {int(A.s_stored.sum())}, AUC-only {int(A.s_auc.sum())}, family {int(A.s_fam.sum())}; status changes {len(chg)}."]
    for x in chg.itertuples():
        L.append(f"- {', '.join(str(getattr(x, k)) for k in keys)} {x.a} minus {x.b}: stored {x.stored:.4f} ({'<' if x.s_stored else '>='} 0.05), AUC-only {x.holm_auc:.4f}, family {x.holm_family if x.is_family else float('nan'):.4f}")
    L += [""]
L.insert(2, f"**Reading: the correction choice is {'immaterial' if allsame else 'NOT immaterial'}** (the set of contrasts with adjusted p below 0.05 is {'the same' if allsame else 'not the same'} under the stored adjustment, AUC-only and the family).")
pd.concat(rows).to_csv("b31_holm.csv", index=False)
print(write(".", "b31_summary.md", L))
