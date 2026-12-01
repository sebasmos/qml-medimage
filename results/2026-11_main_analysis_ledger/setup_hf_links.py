#!/usr/bin/env python3
"""Wire a fresh clone of the QML-MedImage code repository to a local download
of the gated Hugging Face dataset MITCriticalData/qml-mimic-cxr-embeddings.

Creates the standard untracked work/ symlinks inside the code clone so that
rebuild_all.py --verify-only and all experiment runners find their inputs
directly inside --hf-root without editing any script paths.
Zero per-row data or patient IDs are read or printed.
"""
import argparse
import csv
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
WORK = os.path.join(REPO, "work")


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def ensure_symlink(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.islink(dst):
        os.unlink(dst)
    elif os.path.exists(dst):
        return False
    os.symlink(src, dst)
    return True


def setup_links(hf_root):
    hf_root = os.path.abspath(hf_root)
    if not os.path.isdir(hf_root):
        raise FileNotFoundError(f"HF root directory not found: {hf_root}")

    created = []
    # 1. work/s5_scale/* -> pool-42837/*
    s5_dir = os.path.join(WORK, "s5_scale")
    os.makedirs(s5_dir, exist_ok=True)
    pool_dir = os.path.join(hf_root, "pool-42837")
    if os.path.isdir(pool_dir):
        for fn in sorted(os.listdir(pool_dir)):
            src = os.path.join(pool_dir, fn)
            dst = os.path.join(s5_dir, fn)
            if ensure_symlink(src, dst):
                created.append((dst, src))
    # Fallback for orig_meta.csv if at coreset-selection-inputs/
    orig_dst = os.path.join(s5_dir, "orig_meta.csv")
    orig_src = os.path.join(hf_root, "coreset-selection-inputs", "sibjid_gender_insurance_has_pathology.csv")
    if not os.path.exists(orig_dst) and os.path.exists(orig_src):
        if ensure_symlink(orig_src, orig_dst):
            created.append((orig_dst, orig_src))

    # 2. Directory symlinks under work/
    dir_links = [
        (os.path.join(hf_root, "coreset-ids"), os.path.join(WORK, "provenance_inputs", "coreset-ids")),
        (os.path.join(hf_root, "disjoint-groups-18-seed20261125"), os.path.join(WORK, "provenance_inputs", "disjoint_groups_18_seed20261125")),
        (os.path.join(hf_root, "provenance", "notebooks"), os.path.join(WORK, "provenance_inputs", "notebooks")),
        (os.path.join(hf_root, "coreset-selection-inputs", "sibjid_gender_insurance_has_pathology.csv"),
         os.path.join(WORK, "drive_copy_2026-11-25", "Quantum-Echos", "mimic-cxs_data", "coreset_paper", "sibjid_gender_insurance_has_pathology.csv")),
        (os.path.join(hf_root, "n5-larger-n"), os.path.join(WORK, "n5_larger_n")),
        (os.path.join(hf_root, "chexpert", "embeddings"), os.path.join(WORK, "005", "sebasmos", "r4_chexpert", "embeddings")),
        (os.path.join(hf_root, "public-benchmarks", "openml-tabular"), os.path.join(WORK, "r2_datasets")),
        (os.path.join(hf_root, "public-benchmarks", "mnist-fmnist"), os.path.join(WORK, "r5_datasets")),
    ]
    for src, dst in dir_links:
        if os.path.exists(src):
            if ensure_symlink(src, dst):
                created.append((dst, src))

    # 3. work/s7_scale/echo_vjepa2*.npz -> mimic-iv-echo/echo_vjepa2*.npz
    s7_dir = os.path.join(WORK, "s7_scale")
    os.makedirs(s7_dir, exist_ok=True)
    echo_dir = os.path.join(hf_root, "mimic-iv-echo")
    if os.path.isdir(echo_dir):
        for fn in ("echo_vjepa2-vitl.npz", "echo_vjepa2.1-vitl-mimic-pt-100.npz"):
            src = os.path.join(echo_dir, fn)
            dst = os.path.join(s7_dir, fn)
            if os.path.exists(src) and ensure_symlink(src, dst):
                created.append((dst, src))

    # 4. work/elixr_maps/ref_clip_biomed/{coreset-ids, clip-biomed-embeddings}
    ref_cb = os.path.join(WORK, "elixr_maps", "ref_clip_biomed")
    os.makedirs(ref_cb, exist_ok=True)
    for sub in ("coreset-ids", "clip-biomed-embeddings"):
        src = os.path.join(hf_root, sub)
        dst = os.path.join(ref_cb, sub)
        if os.path.exists(src) and ensure_symlink(src, dst):
            created.append((dst, src))

    return created


def verify_manifest(hf_root, check_md5=False):
    m_path = os.path.join(hf_root, "MANIFEST.csv")
    if not os.path.isfile(m_path):
        print(f"ERROR: MANIFEST.csv not found at {m_path}", file=sys.stderr)
        return False
    with open(m_path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    n_ok = 0
    n_miss = 0
    n_sz = 0
    n_md5 = 0
    for r in rows:
        fp = os.path.join(hf_root, r["path"])
        if not os.path.isfile(fp):
            n_miss += 1
            continue
        if os.path.getsize(fp) != int(r["size"]):
            n_sz += 1
            continue
        if check_md5 and md5_file(fp) != r["md5"]:
            n_md5 += 1
            continue
        n_ok += 1
    print(f"MANIFEST.csv check: {n_ok}/{len(rows)} OK (missing={n_miss}, size_mismatch={n_sz}, md5_mismatch={n_md5})")
    return n_ok == len(rows) and len(rows) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-root", default=os.environ.get("QML_HF_ROOT", ""), required=False)
    ap.add_argument("--verify-manifest", action="store_true")
    ap.add_argument("--verify-md5", action="store_true")
    args = ap.parse_args()

    if not args.hf_root:
        ap.error("--hf-root or QML_HF_ROOT environment variable is required")

    links = setup_links(args.hf_root)
    print(f"setup_hf_links: wired {len(links)} symlinks under {WORK} -> {os.path.abspath(args.hf_root)}")
    if args.verify_manifest or args.verify_md5:
        if not verify_manifest(args.hf_root, check_md5=args.verify_md5):
            sys.exit(1)


if __name__ == "__main__":
    main()
