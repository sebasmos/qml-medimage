#!/usr/bin/env python3
"""Self-contained deterministic regeneration of manuscript data/, tables/, and figures/.

Runs purely from committed files inside this repository (works on a bare git archive with
zero dependency on work/ or git history). Reproduces CURRENT_MANUSCRIPT_FINAL/{data,tables,figures}
byte-for-byte, including deterministic \\rev{...} highlighting against baseline_4f1f921_tables/
and deterministic matplotlib PDF metadata (SOURCE_DATE_EPOCH=0).
"""
import argparse
import csv
import hashlib
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
GEN_DIR = os.path.join(HERE, "paper_generators")
BASE_TABS = os.path.join(HERE, "baseline_4f1f921_tables")
STAGED_DIR = os.path.join(HERE, "staged_tables_figures")
PAPER_DATA_PREFIX = "results/2026-11_minmax_audit/paper_data_to/"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def regenerate(out_dir, skip_figures=False, apply_rev=True):
    os.makedirs(out_dir, exist_ok=True)
    data_dir = os.path.join(out_dir, "data")
    tab_dir = os.path.join(out_dir, "tables")
    fig_dir = os.path.join(out_dir, "figures")
    tmp_adapted = os.path.join(out_dir, "_paper_data_to")
    mpl_dir = os.path.join(out_dir, "_mpl")
    for d in (data_dir, tab_dir, fig_dir, tmp_adapted, mpl_dir):
        os.makedirs(d, exist_ok=True)

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["SOURCE_DATE_EPOCH"] = "0"
    env["MPLCONFIGDIR"] = mpl_dir
    env["PYTHONHASHSEED"] = "0"

    # 1. Deterministically rebuild schema-adapted TO aggregate CSVs/JSONs from raw results/
    build_data_py = os.path.join(HERE, "build_paper_data_to.py")
    subprocess.run([sys.executable, "-B", build_data_py, "--out", tmp_adapted], env=env, check=True)

    # Verify rebuilt adapted files match committed results/2026-11_minmax_audit/paper_data_to/
    committed_adapted = os.path.join(HERE, "paper_data_to")
    if os.path.isdir(committed_adapted):
        for fn in sorted(os.listdir(tmp_adapted)):
            p_new = os.path.join(tmp_adapted, fn)
            p_com = os.path.join(committed_adapted, fn)
            if not os.path.exists(p_com) or md5_file(p_new) != md5_file(p_com):
                raise RuntimeError(f"Rebuilt adapted file differs from committed paper_data_to/{fn}")

    # 2. Populate <out>/data/ and <out>/data/MANIFEST.csv from committed manifest
    manifest_src = os.path.join(GEN_DIR, "paper_manifest_to.csv")
    if not os.path.isfile(manifest_src):
        raise RuntimeError(f"Missing committed manifest: {manifest_src}")
    with open(manifest_src, newline="") as f:
        rows = list(csv.DictReader(f))
    shutil.copyfile(manifest_src, os.path.join(data_dir, "MANIFEST.csv"))
    for r in rows:
        df = r["data_file"]
        src_rel = r["source"]
        if src_rel.startswith(PAPER_DATA_PREFIX):
            src_abs = os.path.join(tmp_adapted, src_rel[len(PAPER_DATA_PREFIX):])
        else:
            src_abs = os.path.join(REPO, src_rel)
        if not os.path.isfile(src_abs):
            raise RuntimeError(f"Missing source for {df}: {src_abs}")
        dst_abs = os.path.join(data_dir, df)
        shutil.copyfile(src_abs, dst_abs)
        if r.get("md5"):
            got = md5_file(dst_abs)
            if got != r["md5"]:
                raise RuntimeError(f"MD5 mismatch for {df}: expected {r['md5']}, got {got}")

    # 3. Copy synced build_tables.py, make_figures.py, and percent_format.py into <out>/
    for script_name in ("build_tables.py", "make_figures.py", "percent_format.py"):
        src_s = os.path.join(GEN_DIR, script_name)
        if not os.path.isfile(src_s):
            raise RuntimeError(f"Missing committed generator: {src_s}")
        shutil.copyfile(src_s, os.path.join(out_dir, script_name))

    # 4. Run build_tables.py
    subprocess.run([sys.executable, "-B", "build_tables.py"], cwd=out_dir, env=env, check=True)

    # 5. Apply deterministic \rev{...} highlighting against committed 4f1f921 baselines
    if apply_rev:
        rev_py = os.path.join(HERE, "rev_highlight.py")
        subprocess.run(
            [sys.executable, "-B", rev_py, "--baseline", BASE_TABS, "--target", tab_dir],
            env=env,
            check=True,
        )

    # 6. Run make_figures.py (deterministic PDFs via SOURCE_DATE_EPOCH=0 and metadata stripping)
    if not skip_figures:
        subprocess.run([sys.executable, "-B", "make_figures.py"], cwd=out_dir, env=env, check=True)

    # Clean up scratch subdirs inside out_dir
    shutil.rmtree(tmp_adapted, ignore_errors=True)
    shutil.rmtree(mpl_dir, ignore_errors=True)
    return out_dir


def sync_staged(out_dir):
    """Sync regenerated changed tables and figures into results/2026-11_minmax_audit/staged_tables_figures/."""
    st_tabs = os.path.join(STAGED_DIR, "tables")
    st_figs = os.path.join(STAGED_DIR, "figures")
    os.makedirs(st_tabs, exist_ok=True)
    os.makedirs(st_figs, exist_ok=True)

    # Clear old staged tables/figures first to avoid stale leftovers
    for d in (st_tabs, st_figs):
        for fn in os.listdir(d):
            os.remove(os.path.join(d, fn))

    sys.path.insert(0, HERE)
    import rev_highlight as rh

    manifest_rows = []
    gen_tabs = os.path.join(out_dir, "tables")
    for fn in sorted(os.listdir(gen_tabs)):
        if not fn.endswith(".tex"):
            continue
        p_new = os.path.join(gen_tabs, fn)
        p_base = os.path.join(BASE_TABS, fn)
        new_t = open(p_new, encoding="utf-8").read()
        if os.path.isfile(p_base):
            base_t = open(p_base, encoding="utf-8").read()
            # Compare body (ignoring % data: headers)
            def body_only(s):
                ls = s.splitlines()
                i = 0
                while i < len(ls) and ls[i].lstrip().startswith("%"):
                    i += 1
                return "\n".join(ls[i:])
            if body_only(rh.strip_rev(new_t)) != body_only(rh.strip_rev(base_t)):
                shutil.copyfile(p_new, os.path.join(st_tabs, fn))
                manifest_rows.append({"kind": "table", "file": fn, "sha256": sha256_file(p_new), "status": "CHANGED_STAGED"})

    # Also copy tab_supp_18_disjoint_groups.tex from main_analysis_ledger
    supp18 = os.path.join(REPO, "results/2026-11_main_analysis_ledger/tab_supp_18_disjoint_groups.tex")
    if os.path.isfile(supp18):
        shutil.copyfile(supp18, os.path.join(st_tabs, "tab_supp_18_disjoint_groups.tex"))
        manifest_rows.append({"kind": "table", "file": "tab_supp_18_disjoint_groups.tex", "sha256": sha256_file(supp18), "status": "PART4_REPAIRED_STAGED"})

    gen_figs = os.path.join(out_dir, "figures")
    for fn in sorted(os.listdir(gen_figs)):
        if fn.endswith(".pdf"):
            p_fig = os.path.join(gen_figs, fn)
            shutil.copyfile(p_fig, os.path.join(st_figs, fn))
            manifest_rows.append({"kind": "figure", "file": fn, "sha256": sha256_file(p_fig), "status": "REGENERATED_STAGED"})

    with open(os.path.join(STAGED_DIR, "staged_manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["kind", "file", "sha256", "status"], lineterminator="\n")
        w.writeheader()
        w.writerows(manifest_rows)
    print(f"Synced {len(manifest_rows)} staged artifacts into {STAGED_DIR}")


def compare_with(out_dir, target_mc):
    """Compare regenerated data/, tables/*.tex, and figures/*.pdf byte-for-byte against target_mc."""
    mismatches = []
    checked = {"data": 0, "tables": 0, "figures": 0}
    for kind, ext in (("data", None), ("tables", ".tex"), ("figures", ".pdf")):
        src_d = os.path.join(out_dir, kind)
        tgt_d = os.path.join(target_mc, kind)
        for fn in sorted(os.listdir(src_d)):
            if kind == "data" and fn == "MANIFEST.csv":
                pass
            elif ext and not fn.endswith(ext):
                continue
            p_a = os.path.join(src_d, fn)
            p_b = os.path.join(tgt_d, fn)
            if not os.path.isfile(p_a):
                continue
            checked[kind] += 1
            if not os.path.isfile(p_b):
                mismatches.append(f"{kind}/{fn}: missing in target")
                continue
            ha, hb = sha256_file(p_a), sha256_file(p_b)
            if ha != hb:
                mismatches.append(f"{kind}/{fn}: sha256 mismatch (regen={ha[:16]} target={hb[:16]})")
    print(f"Byte-identity comparison vs {target_mc}: checked={checked}, mismatches={len(mismatches)}")
    for m in mismatches[:40]:
        print("  DIFF:", m)
    if mismatches:
        sys.exit(1)
    print("BYTE_IDENTICAL: YES")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output directory for fresh regeneration")
    ap.add_argument("--skip-figures", action="store_true")
    ap.add_argument("--no-rev", action="store_true")
    ap.add_argument("--sync-staged", action="store_true")
    ap.add_argument("--compare", default=None, help="Path to CURRENT_MANUSCRIPT_FINAL to compare byte-for-byte")
    args = ap.parse_args()
    regenerate(args.out, skip_figures=args.skip_figures, apply_rev=not args.no_rev)
    if args.sync_staged:
        sync_staged(args.out)
    if args.compare:
        compare_with(args.out, args.compare)


if __name__ == "__main__":
    main()
