"""Check D analysis: per run, the matrix scales seen by SVC.fit / SVC.predict for the final model
(svc_full), test F1 from the script's own metrics_summary.csv, and the stored master_long.csv row.
Usage: python -I analyse_D.py <exp_dir> <master_long.csv>"""
import glob
import json
import os
import sys

import pandas as pd

exp, ml = sys.argv[1], pd.read_csv(sys.argv[2])
rows = []
for log in sorted(glob.glob(os.path.join(exp, "instr", "*.jsonl"))):
    norm, qs, ss = os.path.basename(log)[:-6].split("_")
    q, seed = int(qs[1:]), int(ss[4:])
    recs = [json.loads(l) for l in open(log)]
    fits = [r for r in recs if r["op"] == "fit" and r.get("probability")]
    preds = [r for r in recs if r["op"] == "predict"]
    # call order in run_qsvm_splits: fit(svc), predict(train), predict(val), fit(svc_full), predict(test)
    f_full, p_test = fits[-1], preds[-1]
    p_train = [p for p in preds if p["call"] < fits[-1]["call"] and p["K_shape"][0] == p["K_shape"][1]][-1]
    ms = glob.glob(os.path.join(exp, "out", norm, f"q{q}", f"seed_{seed}", "**", "metrics_summary.csv"), recursive=True)
    m = pd.read_csv(ms[0]).iloc[0] if ms else {}
    st = ml[(ml.method == "qsvm") & (ml.model == "medsiglip-448") & (ml.n_params == q) & (ml.seed == seed)]
    rows.append({
        "norm": norm, "q": q, "seed": seed,
        "fit_K_shape": "x".join(map(str, f_full["K_shape"])), "fit_mean_diag": f_full["K_mean_diag"],
        "fit_mean_offdiag": f_full["K_mean_offdiag"], "fit_C": f_full["C"], "fit_class_weight": f_full["class_weight"],
        "fit_frac_sv_at_bound": f_full["frac_sv_at_bound"], "fit_intercept": f_full["intercept"],
        "predict_test_K_shape": "x".join(map(str, p_test["K_shape"])), "predict_test_K_mean": p_test["K_mean"],
        "test_over_train_offdiag_scale": p_test["K_mean"] / f_full["K_mean_offdiag"],
        "test_kernel_part_mean": p_test["kernel_part_mean"], "test_pred_pos_rate": p_test["pred_pos_rate"],
        "test_pred_pos_rate_if_scaled_like_train": p_test.get("pred_pos_rate_if_test_scaled_by_train_trace"),
        "train_pred_pos_rate_svc": p_train["pred_pos_rate"],
        "test_f1": m.get("test_f1"), "test_auc": m.get("test_auc"), "train_f1": m.get("train_f1"),
        "stored_test_f1": st.test_f1.iloc[0] if len(st) else None,
        "stored_test_auc": st.test_auc.iloc[0] if len(st) else None,
    })
r = pd.DataFrame(rows).sort_values(["q", "seed", "norm"])
r.to_csv(os.path.join(exp, "D_results.csv"), index=False)
pd.set_option("display.width", 300)
print(r.round(6).T.to_string())
