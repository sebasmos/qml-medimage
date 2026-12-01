#!/usr/bin/env python
"""Step 5: upload re-extracted parquet files to the gated HF dataset under reextracted-2026-11/<encoder>/seed_<s>/.
Never overwrites: aborts if any target path already exists in the repo. Token from env HF_TOKEN (never printed).
Usage: python upload_hf.py --readme <path to reextracted README.md> [--dry-run]
"""
import os, sys, glob, argparse
from huggingface_hub import HfApi, CommitOperationAdd

W = os.path.expanduser("~/orcd/pool/code/quantum/experiments/H_reextract_embeddings")
REPO = "MITCriticalData/qml-mimic-cxr-embeddings"
PREFIX = "reextracted-2026-11"
ap = argparse.ArgumentParser(); ap.add_argument("--readme", required=True); ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
tok = os.environ.get("HF_TOKEN")
assert tok, "HF_TOKEN not set"
api = HfApi(token=tok)
existing = set(api.list_repo_files(REPO, repo_type="dataset"))
ops = []
for enc in ["medsiglip", "siglip384", "rad-dino", "vit32", "vit32-timm"]:
    for sd in sorted(glob.glob(f"{W}/embeddings/{enc}/seed_*")):
        seed = os.path.basename(sd)
        for f in sorted(glob.glob(f"{sd}/*.parquet")) + [f"{sd}/provenance.json"]:
            if not os.path.exists(f):
                continue
            dest = f"{PREFIX}/{enc}/{seed}/{os.path.basename(f)}"
            if dest in existing:
                sys.exit(f"ABORT: {dest} already exists in repo; refusing to overwrite")
            ops.append(CommitOperationAdd(path_in_repo=dest, path_or_fileobj=f))
dest = f"{PREFIX}/README.md"
if dest in existing:
    sys.exit(f"ABORT: {dest} already exists")
ops.append(CommitOperationAdd(path_in_repo=dest, path_or_fileobj=a.readme))
print(f"{len(ops)} files to upload under {PREFIX}/")
for o in ops:
    print("  ", o.path_in_repo, f"{os.path.getsize(o.path_or_fileobj)/1e6:.1f} MB")
if a.dry_run:
    sys.exit(0)
info = api.create_commit(REPO, repo_type="dataset", operations=ops,
                        commit_message="Add reextracted-2026-11: MedSigLIP / RAD-DINO / ViT-B/32 embeddings re-extracted on ORCD for seeds 0, 1, 5 (data_type9), with provenance and comparison README",
                        commit_description="Audit H_reextract_embeddings (2026-10-31). Existing files untouched.")
print("commit:", info.oid, info.commit_url)
