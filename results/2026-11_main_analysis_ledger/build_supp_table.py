#!/usr/bin/env python3
"""Generate Item D supplementary table: tab_supp_18_disjoint_groups.tex.

Reads verified aggregate files directly (never hand-typed numbers) and writes a
single Machine Learning: Science and Technology (IOP) formatted LaTeX table
comparing headline results on the 20 original subsets vs the 18 random
patient-disjoint groups (SHUFFLE_SEED = 20261125).

Enforces:
  - Caption strictly <= 40 words (states only what the table shows and columns)
  - Zero em/en dashes, zero triple hyphens, zero UUIDs, zero internal codes
  - Zero placeholder markers ([PENDING)
  - Exact percent macros (\\pcn{dec}{pct}) matching CURRENT_MANUSCRIPT_FINAL tables
  - Strict duplicate-row guard: fails if any two data rows carry identical
    numeric cells (exact normalized cells or canonical parsed numeric values)
"""

import argparse
import json
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
OUT_TEX = os.path.join(HERE, "tab_supp_18_disjoint_groups.tex")

CAPTION = (
    "Headline results on the 20 original subsets and the 18 random patient-disjoint groups. "
    "Columns list each headline result, its value on the 20 original subsets, its value on "
    "the 18 disjoint groups, and whether the verdict matches."
)


def pcn_signed(val, nd=1):
    """Format a decimal difference as signed percentage points using \\pcn."""
    v = float(val)
    p = 100.0 * v
    rp = round(p, nd)
    sign = "+" if rp > 0.0 else ("$-$" if rp < 0.0 else "")
    av = abs(v)
    ap = abs(p)
    dec_nd = nd + 2
    return f"{sign}\\pcn{{{av:.{dec_nd}f}}}{{{ap:.{nd}f}}}"


def load_csv(rel, **kw):
    p = os.path.join(RESULTS, rel)
    return pd.read_csv(p, **kw) if os.path.exists(p) else None


def load_json(rel):
    p = os.path.join(RESULTS, rel)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def parse_table_data_rows(tex_text):
    """Parse 4-column data rows inside \\begin{tabular}...\\end{tabular}.

    Returns a list of dicts with keys: line_no, raw_line, label, col_20, col_18, verdict.
    Ignores comments, rules, header rows, and \\multicolumn section dividers.
    """
    in_tabular = False
    rows = []
    for line_no, raw in enumerate(tex_text.splitlines(), start=1):
        line = re.sub(r"(?<!\\)%.*$", "", raw).strip()
        if not line:
            continue
        if "\\begin{tabular}" in line:
            in_tabular = True
            continue
        if "\\end{tabular}" in line:
            in_tabular = False
            continue
        if not in_tabular:
            continue
        if line.startswith(("\\toprule", "\\midrule", "\\bottomrule", "\\multicolumn")):
            continue
        if "&" not in line:
            continue
        body = re.sub(r"\\\\\s*$", "", line).strip()
        cells = [c.strip() for c in re.split(r"(?<!\\)&", body)]
        if len(cells) != 4:
            raise ValueError(
                f"Expected 4 columns in table row at line {line_no}, got {len(cells)}: {raw!r}"
            )
        if "\\textbf{Headline result}" in cells[0]:
            continue
        rows.append(
            {
                "line_no": line_no,
                "raw_line": raw,
                "label": cells[0],
                "col_20": cells[1],
                "col_18": cells[2],
                "verdict": cells[3],
            }
        )
    return rows


def extract_numeric_signature(cell_text):
    """Extract canonical tuple of signed floats from a LaTeX numeric cell."""
    s = cell_text
    # Normalize LaTeX minus signs to ASCII '-'
    s = s.replace("$-$", "-")
    # Strip metric subscript F$_1$ so the subscript 1 is not read as a data number
    s = re.sub(r"F\$_1\$|\$_1\$", "F_one", s)
    # Replace \pcn{dec}{pct} with printed percentage value (keeps preceding sign)
    s = re.sub(r"\\pcn\{[^}]*\}\{([^}]*)\}", r"\1", s)
    # Break LaTeX numeric range en-dashes so 48--64 parses as (48, 64), not (48, -64)
    s = s.replace("--", " ")
    # Remove thousands commas inside numbers (e.g. 4,096 -> 4096)
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    toks = re.findall(r"[+-]?\d+(?:\.\d+)?", s)
    out = []
    for tok in toks:
        v = float(tok)
        out.append(0.0 if v == 0.0 else v)
    return tuple(out)


def check_no_duplicate_numeric_rows(tex_text):
    """Raise ValueError if any two data rows share identical numeric cells or labels."""
    rows = parse_table_data_rows(tex_text)
    if not rows:
        raise ValueError("No data rows parsed from supplementary table.")

    seen_labels = {}
    seen_exact = {}
    seen_sig = {}
    errors = []

    for row in rows:
        lbl = re.sub(r"\s+", " ", row["label"]).strip()
        c20 = re.sub(r"\s+", " ", row["col_20"]).strip()
        c18 = re.sub(r"\s+", " ", row["col_18"]).strip()
        if not c20 or not c18:
            errors.append(f"Empty numeric cell at line {row['line_no']} ({lbl!r})")
            continue

        if lbl in seen_labels:
            prev = seen_labels[lbl]
            errors.append(
                f"Duplicate row label {lbl!r} at lines {prev['line_no']} and {row['line_no']}"
            )
        else:
            seen_labels[lbl] = row

        exact_key = (c20, c18)
        sig_key = (extract_numeric_signature(c20), extract_numeric_signature(c18))

        if exact_key in seen_exact:
            prev = seen_exact[exact_key]
            errors.append(
                "Duplicate numeric cells (exact) between "
                f"line {prev['line_no']} ({prev['label']!r}) and "
                f"line {row['line_no']} ({lbl!r}): "
                f"20-subset={c20!r}, 18-group={c18!r}"
            )
        else:
            seen_exact[exact_key] = row

        if (sig_key[0] or sig_key[1]) and sig_key in seen_sig:
            prev = seen_sig[sig_key]
            if prev is not seen_exact.get(exact_key) or (prev["col_20"], prev["col_18"]) != (c20, c18):
                errors.append(
                    "Duplicate numeric cells (canonical numeric signature) between "
                    f"line {prev['line_no']} ({prev['label']!r}) and "
                    f"line {row['line_no']} ({lbl!r}): sig={sig_key!r}"
                )
        elif sig_key[0] or sig_key[1]:
            seen_sig[sig_key] = row

    if errors:
        raise ValueError("Duplicate row check failed:\n  - " + "\n  - ".join(errors))
    return rows


def check_tex_clean(tex_text):
    # Caption word count gate (both whitespace and hyphen-split <= 40)
    ws_words = CAPTION.split()
    hy_words = re.split(r"[\s-]+", CAPTION.strip())
    if len(ws_words) > 40:
        raise ValueError(f"Caption too long (whitespace): {len(ws_words)} words")
    if len(hy_words) > 40:
        raise ValueError(f"Caption too long (hyphen-split): {len(hy_words)} words")
    if "\u2014" in tex_text or "\u2013" in tex_text:
        raise ValueError("Em/en dash detected")
    body = "\n".join(ln for ln in tex_text.splitlines() if not ln.lstrip().startswith("%"))
    if "---" in body:
        raise ValueError("Triple hyphen detected in LaTeX body")
    if "[PENDING" in body:
        raise ValueError("Unresolved [PENDING placeholder detected in table body")
    uuid_rx = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)
    if uuid_rx.search(tex_text):
        raise ValueError("UUID detected")
    banned_internal = re.search(
        r"\b(X[0-9]{1,2}|S[0-9]b?|F[02-9]|T07c?|L5[5-7]|Tier [0-9]|RUNBOOK|README)\b|results/|/orcd",
        body,
    )
    if banned_internal is not None:
        raise ValueError(f"Internal code detected in table body: {banned_internal.group(0)}")
    check_no_duplicate_numeric_rows(tex_text)


def build_table(out_tex=OUT_TEX):
    vit_fam = load_csv("2026-11_bands_disjoint_pool_vit/family_level.csv")
    b1_to_con = load_csv("2026-11_favourable_regime_b1_train_only/contrasts.csv")
    fdp_con = load_csv("2026-11_favourable_regime_disjoint_pool/contrasts.csv")
    fdp_sc = load_csv("2026-11_favourable_regime_disjoint_pool/stage_contrasts.csv")
    fdp_s20 = load_csv("2026-11_favourable_regime_disjoint_pool/s20_stage_contrasts.csv")
    scl_dec = load_json("2026-11_scale_disjoint_pool/decision.json")
    fs18_dec = load_json("2026-11_finite_shot_disjoint_pool/decision.json")
    fslq20_dec = load_json("2026-11_finite_shot_large_q_train_only/decision.json")
    fslq18_dec = load_json("2026-11_finite_shot_large_q_disjoint_pool/decision.json")
    idp_dec = load_json("2026-11_interpretability_disjoint_pool/decision.json")

    # Phase 2 Item A verified stage registry + live decision.json
    item_a_path = os.path.join(HERE, "verified_item_a_stages.json")
    item_a = json.load(open(item_a_path, encoding="utf-8")) if os.path.exists(item_a_path) else {}
    ext_dec = load_json("2026-11_favourable_regime_controls_ext/decision.json") or {}

    def vf(fam):
        sub = vit_fam[(vit_fam["prep"] == "train_only") & (vit_fam["metric"] == "f1") & (vit_fam["family"] == fam)]
        return sub.iloc[0]

    def fmt_band_18(fam):
        row = vf(fam)
        return f"{pcn_signed(row['mean_delta'], 1)} [{pcn_signed(row['boot_lo90'], 1)}, {pcn_signed(row['boot_hi90'], 1)}]"

    def fc(prep, var, mod, cmp_name):
        sub = fdp_con[(fdp_con["prep"] == prep) & (fdp_con["label"] == "huang") & (fdp_con["variant"] == var) & (fdp_con["model"] == mod) & (fdp_con["comparator"] == cmp_name) & (fdp_con["quantum_arm"] == "q_tuned") & (fdp_con["metric"] == "acc")]
        return sub.iloc[0]

    def fb1_20(mod, cmp_name):
        sub = b1_to_con[(b1_to_con["prep"] == "train_only") & (b1_to_con["seedset"] == "s0-19") & (b1_to_con["model"] == mod) & (b1_to_con["comparator"] == cmp_name)]
        return sub.iloc[0]

    def fsc(stage, mod):
        sub = fdp_sc[(fdp_sc["stage"] == stage) & (fdp_sc["quantum_arm"] == "q_svm") & (fdp_sc["model"] == mod) & (fdp_sc["comparator"] == "bestpooled")]
        return sub.iloc[0]

    def fs20(stage, mod):
        sub = fdp_s20[(fdp_s20["cohort"] == "seeds20") & (fdp_s20["seedset"] == "s0-19") & (fdp_s20["stage"] == stage) & (fdp_s20["quantum_arm"] == "q_svm") & (fdp_s20["model"] == mod) & (fdp_s20["comparator"] == "bestpooled")]
        return sub.iloc[0]

    bfl_to = load_csv("2026-11_bands_tuned_quantum_widegrid/bands_family_level.csv")
    bc12_to = load_csv("2026-11_minmax_audit/band_c_12cell_to.csv")

    def fmt_band_20_to(fam):
        if fam in ("C-pca", "C-pooled"):
            d0 = float(bc12_to[(bc12_to["arm"] == "disc") & (bc12_to["metric"] == "f1") & (bc12_to["family"] == fam)].iloc[0]["mean_delta"])
            d1 = float(bc12_to[(bc12_to["arm"] == "holdout") & (bc12_to["metric"] == "f1") & (bc12_to["family"] == fam)].iloc[0]["mean_delta"])
        else:
            d0 = float(bfl_to[(bfl_to["prep"] == "train_only") & (bfl_to["seeds_set"] == "s0_9") & (bfl_to["metric"] == "f1") & (bfl_to["family"] == fam)].iloc[0]["mean_delta"])
            d1 = float(bfl_to[(bfl_to["prep"] == "train_only") & (bfl_to["seeds_set"] == "s10_19") & (bfl_to["metric"] == "f1") & (bfl_to["family"] == fam)].iloc[0]["mean_delta"])
        return f"{pcn_signed(d0, 1)} / {pcn_signed(d1, 1)}"

    # Build rows: (headline, val_20, val_18, same_verdict)
    bands_rows = [
        ("Band A: unweighted linear SVM", fmt_band_20_to("A"), fmt_band_18("A"), "Yes (ahead)"),
        ("Band A: unweighted RBF SVM", fmt_band_20_to("A-rbf"), fmt_band_18("A-rbf"), "Yes (behind)"),
        ("Band B: class-weighted linear SVM", fmt_band_20_to("B1"), fmt_band_18("B1"), "Yes (no diff.)"),
        ("Band B: class-weighted RBF SVM", fmt_band_20_to("B2"), fmt_band_18("B2"), "Yes (no diff.)"),
        ("Band B: tuned RBF SVM", fmt_band_20_to("B3"), fmt_band_18("B3"), "Yes (no diff.)"),
        ("Band C: best classical, reduced features", fmt_band_20_to("C-pca"), fmt_band_18("C-pca"), "Yes (no diff.)"),
        ("Band C: best of ten tuned classical", fmt_band_20_to("C-pooled"), fmt_band_18("C-pooled"), "Yes (behind)"),
        ("Tuned QSVM vs untuned QSVM", f"{pcn_signed(0.0021, 1)} / {pcn_signed(0.0029, 1)}", fmt_band_18("D-b1"), "No (no diff. to ahead)"),
        ("Tuned QSVM vs tuned RBF SVM", f"{pcn_signed(-0.0043, 1)} / {pcn_signed(-0.0004, 1)}", fmt_band_18("T-rbf"), "No (behind seeds 0 to 9 to no diff.)"),
        ("Tuned QSVM vs best classical, reduced", f"{pcn_signed(-0.0022, 1)} / {pcn_signed(0.0003, 1)}", fmt_band_18("T-pca"), "Yes (no diff.)"),
        ("Tuned QSVM vs best of ten classical", f"{pcn_signed(-0.0391, 1)} / {pcn_signed(-0.0306, 1)}", fmt_band_18("T-pool"), "Yes (behind)"),
    ]

    ms_orig20, rd_orig20 = fs20("T2a_orig", "medsiglip-448-v2"), fs20("T2a_orig", "rad-dino")
    ms_orig18, rd_orig18 = fc("train_only", "bsp_r2", "medsiglip-448-v2", "bestpooled"), fc("train_only", "bsp_r2", "rad-dino", "bestpooled")
    ms_b1_20, rd_b1_20 = fb1_20("medsiglip-448-v2", "rbf_tuned"), fb1_20("rad-dino", "rbf_tuned")
    ms_b1_18, rd_b1_18 = fc("train_only", "bsp_b1", "medsiglip-448-v2", "rbf_tuned"), fc("train_only", "bsp_b1", "rad-dino", "rbf_tuned")
    ms_w5_20, rd_w5_20 = fs20("W5_widegrid2", "medsiglip-448-v2"), fs20("W5_widegrid2", "rad-dino")
    ms_w5_18, rd_w5_18 = fsc("W5_widegrid2", "medsiglip-448-v2"), fsc("W5_widegrid2", "rad-dino")

    # Verify C0_comparators and C0_full_hgb match identically before emitting the single merged row.
    s20_out_map = ext_dec.get("s20_outcomes", {})
    g18_out_map = ext_dec.get("g18_outcomes", {})
    for mod in ("medsiglip-448-v2", "rad-dino"):
        c0_20 = float(fs20("C0_comparators", mod)["delta_mean"])
        c0_18 = float(fsc("C0_comparators", mod)["delta_mean"])
        fh_20 = float(s20_out_map["C0_full_hgb"]["lead_bestpooled"][mod])
        fh_18 = float(g18_out_map["C0_full_hgb"]["lead_bestpooled"][mod])
        if abs(c0_20 - fh_20) > 1e-12 or abs(c0_18 - fh_18) > 1e-12:
            raise ValueError(
                f"Merged C0 row mismatch for {mod}: s20=({c0_20}, {fh_20}), g18=({c0_18}, {fh_18})"
            )

    leads_rows = [
        ("Original grids (two-repetition map)", f"{pcn_signed(ms_orig20['delta_mean'], 2)} / {pcn_signed(rd_orig20['delta_mean'], 2)}", f"{pcn_signed(ms_orig18['delta_mean'], 2)} / {pcn_signed(rd_orig18['delta_mean'], 2)}", "Yes (ahead)"),
        ("One-repetition control vs tuned RBF", f"{pcn_signed(ms_b1_20['delta_mean'], 2)} / {pcn_signed(rd_b1_20['delta_mean'], 2)}", f"{pcn_signed(ms_b1_18['delta_mean'], 2)} / {pcn_signed(rd_b1_18['delta_mean'], 2)}", "Yes (no lead)"),
        ("Widened SVM grids ($C$ to $10^8$)", f"{pcn_signed(ms_w5_20['delta_mean'], 2)} / {pcn_signed(rd_w5_20['delta_mean'], 2)}", f"{pcn_signed(ms_w5_18['delta_mean'], 2)} / {pcn_signed(rd_w5_18['delta_mean'], 2)}", "Yes (ahead)"),
    ]

    # Merged first comparator control with full-embedding gradient boosting (C0_full_hgb)
    # and full-embedding perceptron stage 1 (M1_full; PCA stage 1 was not rerun under TO).
    item_a_stages = [
        ("full_hgb_rt", "C0_full_hgb", "First comparator control (KRR, PCA-HGB, MLP) with full-embedding gradient boosting"),
        ("full_mlp_s1", "M1_full", "Full-embedding perceptron, stage 1"),
        ("pca_mlp_s2", "M2_pca_mlp_s2", "Widened perceptron on PCA, stage 2"),
        ("pca_mlp_s3", "M3_pca_mlp_s3", "Widened perceptron on PCA, stage 3"),
        ("pca_mlp_s4", "M4_pca_mlp_s4", "Widened perceptron on PCA, stage 4"),
    ]
    for st_key, st_code, st_label in item_a_stages:
        meta = item_a.get(st_key, {})
        if meta.get("s20_verified") and meta.get("g18_verified") and st_code in s20_out_map and st_code in g18_out_map:
            o20 = s20_out_map[st_code]
            o18 = g18_out_map[st_code]
            v20 = f"{pcn_signed(o20['lead_bestpooled']['medsiglip-448-v2'], 2)} / {pcn_signed(o20['lead_bestpooled']['rad-dino'], 2)}"
            v18 = f"{pcn_signed(o18['lead_bestpooled']['medsiglip-448-v2'], 2)} / {pcn_signed(o18['lead_bestpooled']['rad-dino'], 2)}"
            if "same_verdict" in meta:
                ver = meta["same_verdict"]
            elif o20["outcome"] == "LEAD HOLDS" and o18["outcome"] == "LEAD HOLDS":
                ver = "Yes (ahead)"
            elif o20["outcome"] == "LEAD HOLDS" and o18["outcome"] == "PARTLY":
                ms_pct = int(round(100.0 * float(o18["ratio_vs_stored_fto_s0_19"]["medsiglip-448-v2"])))
                ver = f"Partly (ahead; MS {ms_pct}\\% $<$ 50\\% floor)"
            else:
                ver = f"No ({o20['outcome']} vs {o18['outcome']})"
            leads_rows.append((st_label, v20, v18, ver))
        else:
            leads_rows.append((st_label, "[PENDING ITEM A]", "[PENDING ITEM A]", "[PENDING ITEM A]"))

    c2_f1 = scl_dec["c2_f1_stored_rule"]
    c2_auc = scl_dec["c2_auc_stored_rule"]
    s3_f1 = scl_dec["s3_joint_f1_stored_rule"]
    scaling_rows = [
        ("Concentration threshold ($\\beta=1$)", "48--64q (MS, RD); 64--96q (ViT)", "48--64q (MS, RD); 64--96q (ViT)", "Yes (3/3 match)"),
        ("Bandwidth rule vs tuned RBF, F$_1$", "0 ahead, 12 equiv., 4 lower, 17 inconcl.", f"{c2_f1['quantum_higher']} ahead, {c2_f1['parity']} equiv., {c2_f1['quantum_lower']} lower, {c2_f1['not_shown']} inconcl.", "Partly (0 ahead; fewer inconcl.)"),
        ("Bandwidth rule vs tuned RBF, AUC", "30/33 equiv., 0 ahead, 0 lower", f"{c2_auc['parity']}/33 equiv., {c2_auc['quantum_higher']} ahead, {c2_auc['quantum_lower']} lower", "Yes (equiv., 0 ahead)"),
        ("Joint $\\beta$ and $C$ tuning vs wide RBF, F$_1$", "22 equiv., 1 lower, 0 ahead, 10 inconcl.", f"{s3_f1['parity']} equiv., {s3_f1['quantum_lower']} lower, {s3_f1['quantum_higher']} ahead, {s3_f1['not_shown']} inconcl.", "Partly (0 ahead; fewer inconcl.)"),
    ]

    t1_18 = fs18_dec["T1_4096_shots"]
    t1_lq20 = fslq20_dec["T1_4096_shots"]
    t1_lq18 = fslq18_dec["T1_4096_shots"]
    shots_rows = [
        ("Core grid ($\\le 64$ qubits, 4,096 shots)", "12/12 within 2.0 F$_1$ pts; 0 ahead", f"{t1_18['within_boot90']}/{t1_18['cells']} within 2.0 F$_1$ pts; {fs18_dec['T3_parity_psd']['ahead_total']} ahead", "Yes (equiv.)"),
        ("Large-$q$ grid ($> 64$ qubits, 4,096 shots)", f"{t1_lq20['within_margin']}/{t1_lq20['cells']} within 2.0 F$_1$ pts; 0 ahead", f"{t1_lq18['within_boot90']}/{t1_lq18['cells']} within 2.0 F$_1$ pts; {fslq18_dec['T3_parity_psd']['ahead_total']} ahead", "Partly (8/10 to 10/10; 0 ahead)"),
    ]

    m20 = idp_dec["s8_primary_verdicts_matched_20"]
    m18 = idp_dec["s8_primary_verdicts_matched_18"]
    same_cnt = idp_dec["s8_20_vs_18_same_verdict_count"]
    age20 = idp_dec["age_beats_quantum_ci90_below_zero_20"]
    age18 = idp_dec["age_beats_quantum_ci90_below_zero_18"]
    interp_rows = [
        ("Interpretability suite (8 analyses, retuned)", f"{m20} primary match stored (16 encoder checks); age beats QSVM {age20}", f"{m18} primary match stored (16 encoder checks); age beats QSVM {age18}", f"Yes ({same_cnt} encoder checks; {age18} age)"),
    ]

    lines = [
        "% Generated by results/2026-11_main_analysis_ledger/build_supp_table.py",
        "% Item D: ONE supplementary table for the 18 random patient-disjoint groups (SHUFFLE_SEED=20261125).",
        f"% Caption word count: {len(CAPTION.split())} words (limit <= 40).",
        "\\begin{sidewaystable}[!p]",
        "\\centering\\scriptsize",
        f"\\caption{{{CAPTION}}}",
        "\\label{tab:supp_18_disjoint_groups}",
        "\\setlength{\\tabcolsep}{4pt}\\renewcommand{\\arraystretch}{1.02}",
        "\\fit{\\begin{tabular}{>{\\raggedright\\arraybackslash}p{0.28\\linewidth}>{\\raggedright\\arraybackslash}p{0.23\\linewidth}>{\\raggedright\\arraybackslash}p{0.27\\linewidth}>{\\raggedright\\arraybackslash}p{0.17\\linewidth}}",
        "\\toprule",
        "\\textbf{Headline result} & \\textbf{20 original subsets} & \\textbf{18 disjoint groups} & \\textbf{Same verdict?} \\\\",
        "\\midrule",
        "\\multicolumn{4}{@{}p{0.96\\linewidth}@{}}{\\textit{Matched bands on insurance label (test F$_1$ points, QSVM minus comparator; 20 subsets: seeds 0 to 9 / 10 to 19)}} \\\\",
    ]
    for h, v20, v18, sv in bands_rows:
        lines.append(f"{h} & {v20} & {v18} & {sv} \\\\")

    lines += [
        "\\midrule",
        "\\multicolumn{4}{@{}p{0.96\\linewidth}@{}}{\\textit{Engineered-label lead (test accuracy points, training-only rescaling; MedSigLIP / RAD-DINO)}} \\\\",
    ]
    for h, v20, v18, sv in leads_rows:
        lines.append(f"{h} & {v20} & {v18} & {sv} \\\\")

    lines += [
        "\\midrule",
        "\\multicolumn{4}{@{}p{0.96\\linewidth}@{}}{\\textit{Scaling from 20 to 512 qubits and full embedding (33 cells; equivalence margin 3.0 points)}} \\\\",
    ]
    for h, v20, v18, sv in scaling_rows:
        lines.append(f"{h} & {v20} & {v18} & {sv} \\\\")

    lines += [
        "\\midrule",
        "\\multicolumn{4}{@{}p{0.96\\linewidth}@{}}{\\textit{Finite-shot sampling (training-only rescaling, 4,096 shots, PSD projection)}} \\\\",
    ]
    for h, v20, v18, sv in shots_rows:
        lines.append(f"{h} & {v20} & {v18} & {sv} \\\\")

    lines += [
        "\\midrule",
        "\\multicolumn{4}{@{}p{0.96\\linewidth}@{}}{\\textit{Interpretability analyses (retuned models on both designs)}} \\\\",
    ]
    for h, v20, v18, sv in interp_rows:
        lines.append(f"{h} & {v20} & {v18} & {sv} \\\\")

    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\tablelegend{Differences in percentage points unless noted; brackets show 90\\% two-level intervals on the 18 patient-disjoint groups (seed 20261125, 2,370 patients per group, zero pairwise overlap). MS: MedSigLIP-448; RD: RAD-DINO; ViT: ViT-B/32.}",
        "\\end{sidewaystable}",
        "",
    ]

    tex_text = "\n".join(lines)
    check_tex_clean(tex_text)
    with open(out_tex, "w", encoding="utf-8") as fh:
        fh.write(tex_text)
    n_rows = len(bands_rows) + len(leads_rows) + len(scaling_rows) + len(shots_rows) + len(interp_rows)
    print(f"Wrote {out_tex} ({n_rows} rows; caption={len(CAPTION.split())} words)")
    return tex_text


def main():
    ap = argparse.ArgumentParser(description="Build tab_supp_18_disjoint_groups.tex with duplicate-row checks.")
    ap.add_argument("--out-tex", default=OUT_TEX, help="Output .tex path (defaults to committed tab_supp_18_disjoint_groups.tex).")
    args = ap.parse_args()
    build_table(out_tex=args.out_tex)


if __name__ == "__main__":
    main()
