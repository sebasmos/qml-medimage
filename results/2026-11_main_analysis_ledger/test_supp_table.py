#!/usr/bin/env python3
"""Automated unit tests for build_supp_table.py and tab_supp_18_disjoint_groups.tex.

Verifies:
  1. Positive: clean regeneration via build_supp_table.py matches committed
     tab_supp_18_disjoint_groups.tex byte-for-byte with zero SyntaxWarnings.
  2. Positive: committed table passes check_tex_clean and
     check_no_duplicate_numeric_rows, contains 26 unique rows, merges the first
     comparator control with full-embedding gradient boosting, omits the
     removed PCA stage-1 perceptron duplicate, drops "(20 subsets: transductive)",
     and matches verified s20 TO bsp_b1 values from
     results/2026-11_favourable_regime_b1_train_only/contrasts.csv.
  3. Positive: committed table matches Table S6 (tab:supp_18_disjoint_groups)
     in read-only work/qml-echos-overleaf-owner/CURRENT_MANUSCRIPT_FINAL/
     sections/app_methods.tex (4f1f921) verbatim across all wrapper lines and
     the 25 unchanged rows, differing solely on the Part 4(2) TO bsp_b1 row.
  4. Negative: injecting an exact duplicate numeric-cell row fails.
  5. Negative: injecting a reformatted row with identical numeric values fails.
  6. Negative: re-injecting the two pre-repair 67f52a4b duplicate rows fails
     and reports both duplicate pairs.
  7. Negative: injecting a duplicate row label fails.
"""

import argparse
import os
import subprocess
import sys
import tempfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
REPO = os.path.dirname(RESULTS)
DEFAULT_PAPER_TEX = os.path.join(
    REPO,
    "work",
    "qml-echos-overleaf-owner",
    "CURRENT_MANUSCRIPT_FINAL",
    "sections",
    "app_methods.tex",
)
B1_TO_CONTRASTS = os.path.join(
    RESULTS,
    "2026-11_favourable_regime_b1_train_only",
    "contrasts.csv",
)

if HERE not in sys.path:
    sys.path.insert(0, HERE)

import build_supp_table as bst  # noqa: E402


def extract_paper_table_s6(app_methods_tex):
    """Extract the complete table/sidewaystable environment for tab:supp_18_disjoint_groups."""
    marker = "\\label{tab:supp_18_disjoint_groups}"
    idx = app_methods_tex.find(marker)
    if idx < 0:
        raise ValueError(f"Could not find {marker} in manuscript file.")
    start_sw = app_methods_tex.rfind("\\begin{sidewaystable}", 0, idx)
    start_tb = app_methods_tex.rfind("\\begin{table}", 0, idx)
    if start_sw > start_tb:
        start = start_sw
        end_tag = "\\end{sidewaystable}"
    elif start_tb >= 0:
        start = start_tb
        end_tag = "\\end{table}"
    else:
        raise ValueError("Could not locate opening table environment before tab:supp_18_disjoint_groups.")
    end = app_methods_tex.find(end_tag, idx)
    if end < 0:
        raise ValueError(f"Could not locate closing {end_tag}.")
    end += len(end_tag)
    return app_methods_tex[start:end].strip()


def strip_comment_lines(tex_text):
    return "\n".join(
        ln for ln in tex_text.splitlines() if not ln.lstrip().startswith("%")
    ).strip()


def inject_rows_before_bottomrule(tex_text, extra_rows):
    needle = "\\bottomrule"
    if needle not in tex_text:
        raise ValueError("Could not find \\bottomrule in table text.")
    block = "\n".join(extra_rows) + "\n" + needle
    return tex_text.replace(needle, block, 1)


def expect_value_error(fn, label):
    try:
        fn()
    except ValueError as exc:
        return str(exc)
    raise AssertionError(f"Expected ValueError for negative test {label}, but no error was raised.")


def expected_b1_to_col20():
    df = pd.read_csv(B1_TO_CONTRASTS)
    ms = df[
        (df["prep"] == "train_only")
        & (df["seedset"] == "s0-19")
        & (df["model"] == "medsiglip-448-v2")
        & (df["comparator"] == "rbf_tuned")
    ].iloc[0]
    rd = df[
        (df["prep"] == "train_only")
        & (df["seedset"] == "s0-19")
        & (df["model"] == "rad-dino")
        & (df["comparator"] == "rbf_tuned")
    ].iloc[0]
    return f"{bst.pcn_signed(ms['delta_mean'], 2)} / {bst.pcn_signed(rd['delta_mean'], 2)}"


def run_all_tests(paper_tex_path=DEFAULT_PAPER_TEX, require_paper=False):
    committed_path = bst.OUT_TEX
    if not os.path.exists(committed_path):
        raise FileNotFoundError(f"Missing committed table: {committed_path}")
    committed_tex = open(committed_path, encoding="utf-8").read()

    # Positive test 1: clean regeneration matches committed file byte-for-byte
    with tempfile.TemporaryDirectory(prefix="supp_table_test_") as tmpd:
        regen_path = os.path.join(tmpd, "tab_supp_18_disjoint_groups.tex")
        cmd = [
            sys.executable,
            "-B",
            "-W",
            "error::SyntaxWarning",
            os.path.join(HERE, "build_supp_table.py"),
            "--out-tex",
            regen_path,
        ]
        res = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        if res.returncode != 0:
            raise AssertionError(
                f"build_supp_table.py failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        regen_tex = open(regen_path, encoding="utf-8").read()
        if regen_tex != committed_tex:
            raise AssertionError(
                "Regenerated tab_supp_18_disjoint_groups.tex does not match committed file byte-for-byte."
            )
    print("[PASS] Positive 1: build_supp_table.py regenerates committed tab_supp_18_disjoint_groups.tex byte-for-byte (0 SyntaxWarnings)")

    # Positive test 2: clean, duplicate-free, Part 4(1) merges, and Part 4(2) TO bsp_b1 row
    bst.check_tex_clean(committed_tex)
    rows = bst.check_no_duplicate_numeric_rows(committed_tex)
    labels = [r["label"] for r in rows]
    expected_merged = "First comparator control (KRR, PCA-HGB, MLP) with full-embedding gradient boosting"
    if expected_merged not in labels:
        raise AssertionError(f"Missing expected merged row: {expected_merged!r}")
    for forbidden in (
        "First comparator control (KRR, PCA-HGB, MLP)",
        "Full-embedding gradient boosting",
        "Perceptron stage 1 on PCA features",
        "One-repetition control vs tuned RBF (20 subsets: transductive)",
    ):
        if forbidden in labels:
            raise AssertionError(f"Obsolete row still present: {forbidden!r}")
    if "(20 subsets: transductive)" in committed_tex:
        raise AssertionError("Found stale '(20 subsets: transductive)' note in tab_supp_18_disjoint_groups.tex")
    if "Full-embedding perceptron, stage 1" not in labels:
        raise AssertionError("Missing required row: 'Full-embedding perceptron, stage 1'")
    b1_rows = [r for r in rows if r["label"] == "One-repetition control vs tuned RBF"]
    if len(b1_rows) != 1:
        raise AssertionError(f"Expected 1 Part 4(2) bsp_b1 TO row, found {len(b1_rows)}")
    exp_b1_20 = expected_b1_to_col20()
    if b1_rows[0]["col_20"] != exp_b1_20 or b1_rows[0]["verdict"] != "Yes (no lead)":
        raise AssertionError(
            f"Unexpected bsp_b1 TO row content: got col_20={b1_rows[0]['col_20']!r}, verdict={b1_rows[0]['verdict']!r}; "
            f"expected col_20={exp_b1_20!r}, verdict='Yes (no lead)'"
        )
    if len(rows) != 26:
        raise AssertionError(f"Expected 26 data rows in repaired Table S6, found {len(rows)}")
    print(
        f"[PASS] Positive 2: repaired table passes check_tex_clean, duplicate guard, and Part 4(2) TO bsp_b1 check "
        f"({len(rows)} unique rows; bsp_b1 s20 TO={exp_b1_20})"
    )

    # Positive test 3: verbatim match to manuscript Table S6 (either post-apply with optional \rev{}
    # blue markup matching 26/26 rows, or pre-apply 4f1f921 differing solely on the Part 4(2) bsp_b1 row).
    def _strip_rev(s):
        out, i = [], 0
        while True:
            j = s.find("\\rev{", i)
            if j < 0:
                out.append(s[i:])
                return "".join(out)
            out.append(s[i:j])
            k, depth = j + 5, 1
            while k < len(s) and depth > 0:
                if s[k] == "\\" and k + 1 < len(s):
                    k += 2
                    continue
                depth += (s[k] == "{") - (s[k] == "}")
                k += 1
            out.append(_strip_rev(s[j + 5:k - 1]))
            i = k

    if paper_tex_path and os.path.exists(paper_tex_path):
        paper_src = open(paper_tex_path, encoding="utf-8").read()
        paper_tab = extract_paper_table_s6(paper_src)
        paper_tab_unrev = _strip_rev(paper_tab)
        gen_body = strip_comment_lines(committed_tex)
        gen_lines = gen_body.splitlines()
        pap_lines = paper_tab_unrev.splitlines()
        if len(gen_lines) != len(pap_lines):
            raise AssertionError(
                f"Line count mismatch vs manuscript Table S6: generated={len(gen_lines)}, paper={len(pap_lines)}"
            )
        diffs = [
            (idx + 1, pl, gl)
            for idx, (pl, gl) in enumerate(zip(pap_lines, gen_lines))
            if pl != gl
        ]
        paper_rows = bst.parse_table_data_rows(paper_tab_unrev)
        if len(paper_rows) != 26:
            raise AssertionError(f"Expected 26 rows in manuscript Table S6, found {len(paper_rows)}")
        if len(diffs) == 0:
            print(
                "[PASS] Positive 3: 26/26 rows and all wrapper lines match post-apply manuscript Table S6 "
                "verbatim (after stripping \\rev{} blue markup)"
            )
        elif len(diffs) == 1:
            diff_line_no, old_line, new_line = diffs[0]
            if not old_line.startswith("One-repetition control vs tuned RBF (20 subsets: transductive) & "):
                raise AssertionError(f"Unexpected differing paper line {diff_line_no}: {old_line!r}")
            expected_new_line = (
                f"One-repetition control vs tuned RBF & {exp_b1_20} & "
                f"{b1_rows[0]['col_18']} & Yes (no lead) \\\\"
            )
            if new_line != expected_new_line:
                raise AssertionError(
                    f"Part 4(2) bsp_b1 line mismatch at body line {diff_line_no}:\n"
                    f"  got:      {new_line!r}\n  expected: {expected_new_line!r}"
                )
            row_diffs = []
            for gr, pr in zip(rows, paper_rows):
                gt = (gr["label"], gr["col_20"], gr["col_18"], gr["verdict"])
                pt = (pr["label"], pr["col_20"], pr["col_18"], pr["verdict"])
                if gt != pt:
                    row_diffs.append((pt, gt))
            if len(row_diffs) != 1 or row_diffs[0][1][0] != "One-repetition control vs tuned RBF":
                raise AssertionError(f"Expected only the bsp_b1 row to differ vs 4f1f921, got: {row_diffs}")
            if row_diffs[0][0][2] != row_diffs[0][1][2] or row_diffs[0][0][3] != row_diffs[0][1][3]:
                raise AssertionError(f"bsp_b1 18-group column or verdict changed unexpectedly: {row_diffs[0]}")
            print(
                "[PASS] Positive 3: 25/25 unchanged rows and all wrapper lines match read-only 4f1f921 Table S6 verbatim; "
                "sole diff is Part 4(2) bsp_b1 TO row"
            )
        else:
            raise AssertionError(
                f"Expected 0 (post-apply) or 1 (pre-apply 4f1f921) differing lines vs manuscript Table S6, "
                f"found {len(diffs)}: {diffs}"
            )
    elif require_paper:
        raise FileNotFoundError(f"Required read-only manuscript file not found: {paper_tex_path}")
    else:
        print(f"[SKIP] Positive 3: read-only manuscript path absent in standalone clone ({paper_tex_path})")

    # Negative test 1: injected synthetic row with identical numeric cells
    neg1_tex = inject_rows_before_bottomrule(
        committed_tex,
        [
            "Synthetic duplicate control & +\\pcn{0.0235}{2.35} / +\\pcn{0.0144}{1.44} & +\\pcn{0.0213}{2.13} / +\\pcn{0.0159}{1.59} & Yes (ahead) \\\\"
        ],
    )
    err1 = expect_value_error(lambda: bst.check_no_duplicate_numeric_rows(neg1_tex), "exact_duplicate")
    expect_value_error(lambda: bst.check_tex_clean(neg1_tex), "exact_duplicate_via_check_tex_clean")
    if "Synthetic duplicate control" not in err1:
        raise AssertionError(f"Error message did not name duplicate row: {err1}")
    print("[PASS] Negative 1: injected exact duplicate numeric-cell row rejected with ValueError")

    # Negative test 2: injected reformatted duplicate numbers (different LaTeX spacing/macros & verdict)
    neg2_tex = inject_rows_before_bottomrule(
        committed_tex,
        [
            "Reformatted duplicate control & +2.35 / +1.44 & +2.13 / +1.59 & No (synthetic) \\\\"
        ],
    )
    err2 = expect_value_error(lambda: bst.check_no_duplicate_numeric_rows(neg2_tex), "reformatted_duplicate")
    if "canonical numeric signature" not in err2:
        raise AssertionError(f"Expected canonical numeric signature detection, got: {err2}")
    print("[PASS] Negative 2: injected reformatted duplicate numbers rejected via canonical numeric signature")

    # Negative test 3: exact pre-repair 67f52a4b two-pair duplicate regression fixture
    neg3_tex = inject_rows_before_bottomrule(
        committed_tex,
        [
            "Full-embedding gradient boosting & +\\pcn{0.0235}{2.35} / +\\pcn{0.0144}{1.44} & +\\pcn{0.0213}{2.13} / +\\pcn{0.0159}{1.59} & Yes (ahead) \\\\",
            "Perceptron stage 1 on PCA features & +\\pcn{0.0201}{2.01} / +\\pcn{0.0153}{1.53} & +\\pcn{0.0162}{1.62} / +\\pcn{0.0150}{1.50} & Partly (ahead; MS 49\\% $<$ 50\\% floor) \\\\",
        ],
    )
    err3 = expect_value_error(lambda: bst.check_no_duplicate_numeric_rows(neg3_tex), "pre_repair_67f52a4b")
    for name in ("Full-embedding gradient boosting", "Perceptron stage 1 on PCA features"):
        if name not in err3:
            raise AssertionError(f"Pre-repair duplicate {name!r} not reported in error: {err3}")
    print("[PASS] Negative 3: pre-repair 67f52a4b duplicate fixture rejected (both duplicate pairs detected)")

    # Negative test 4: duplicate row label with distinct numbers
    neg4_tex = inject_rows_before_bottomrule(
        committed_tex,
        [
            "Band A: unweighted linear SVM & +\\pcn{0.099}{9.9} / +\\pcn{0.088}{8.8} & +\\pcn{0.077}{7.7} [+\\pcn{0.066}{6.6}, +\\pcn{0.088}{8.8}] & Yes (ahead) \\\\"
        ],
    )
    err4 = expect_value_error(lambda: bst.check_no_duplicate_numeric_rows(neg4_tex), "duplicate_label")
    if "Duplicate row label" not in err4:
        raise AssertionError(f"Expected duplicate label detection, got: {err4}")
    print("[PASS] Negative 4: duplicate row label rejected with ValueError")

    print("ALL SUPP TABLE TESTS PASSED.")


def main():
    ap = argparse.ArgumentParser(description="Run positive and negative tests on Table S6 generator and output.")
    ap.add_argument("--paper-tex", default=DEFAULT_PAPER_TEX, help="Path to read-only app_methods.tex for 4f1f921 verification.")
    ap.add_argument("--require-paper", action="store_true", help="Fail if read-only app_methods.tex is not present.")
    args = ap.parse_args()
    run_all_tests(paper_tex_path=args.paper_tex, require_paper=args.require_paper)


if __name__ == "__main__":
    main()
