#!/usr/bin/env python
"""K step 6: upload one encoder's 20-seed parquets + provenance.json to the gated HF dataset
MITCriticalData/qml-mimic-cxr-embeddings under reextracted-2026-11/<hf_dir>/seed_<s>/ and, with --readme-section, append a
section to reextracted-2026-11/README.md.  Never overwrites: aborts if any target path already exists (the hf_dir names used
here, vit32-in21k / dinov2-base / biomedclip / xraysiglip, are new).  Token from env HF_TOKEN only (never printed).
Adapted from J_reextract_medsiglip_1to19/scripts/upload_hf.py.
Usage: HF_TOKEN=... python upload_hf.py --folder <data folder> --hf-dir <name> [--readme-section file.md] [--dry-run]
"""
import argparse
import glob
import json
import os
import sys
import time

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

ROOT = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"
W = os.path.expanduser("~/orcd/pool/code/quantum/experiments/K_extract_extra_encoders")
REPO = "MITCriticalData/qml-mimic-cxr-embeddings"
PREFIX = "reextracted-2026-11"

ap = argparse.ArgumentParser()
ap.add_argument("--folder", required=True)
ap.add_argument("--hf-dir", required=True)
ap.add_argument("--readme-section", default=None)
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
tok = os.environ.get("HF_TOKEN")
assert tok, "HF_TOKEN not set"
api = HfApi(token=tok)
info = api.repo_info(REPO, repo_type="dataset", files_metadata=True)
existing = {s.rfilename for s in info.siblings}

ops, notes = [], []
for s in range(20):
    sd = f"{ROOT}/{a.folder}/20-seeds/seed_{s}"
    pq_ = sorted(f for f in glob.glob(f"{sd}/data_type9_*.parquet") if not os.path.basename(f).startswith("limit"))
    prov = f"{sd}/provenance.json"
    if not pq_ or not os.path.exists(prov):
        notes.append(f"seed {s}: not ready, skipped"); continue
    dest_dir = f"{PREFIX}/{a.hf_dir}/seed_{s}"
    for f in pq_ + [prov]:
        dest = f"{dest_dir}/{os.path.basename(f)}"
        if dest in existing:
            sys.exit(f"ABORT: {dest} already exists; refusing to overwrite")
        ops.append(CommitOperationAdd(path_in_repo=dest, path_or_fileobj=f))
    notes.append(f"seed {s}: {len(pq_)} parquet(s) + provenance.json -> {dest_dir}/")
local_readme = f"{ROOT}/{a.folder}/README.md"
if os.path.exists(local_readme):
    dest = f"{PREFIX}/{a.hf_dir}/README.md"
    if dest in existing:
        sys.exit(f"ABORT: {dest} already exists")
    ops.append(CommitOperationAdd(path_in_repo=dest, path_or_fileobj=local_readme))

if a.readme_section:
    rd = hf_hub_download(REPO, f"{PREFIX}/README.md", repo_type="dataset", token=tok, cache_dir=f"{W}/tmp/hfcache")
    cur = open(rd).read()
    sec = open(a.readme_section).read()
    if sec.strip()[:60] in cur:
        print("README section already present; not appending")
    else:
        new_readme = f"{W}/tmp/README_reextracted_new_{a.hf_dir}.md"
        open(new_readme, "w").write(cur.rstrip("\n") + "\n\n" + sec.strip() + "\n")
        ops.append(CommitOperationAdd(path_in_repo=f"{PREFIX}/README.md", path_or_fileobj=new_readme))

print("\n".join(notes))
print(f"{len(ops)} operations, {sum(os.path.getsize(o.path_or_fileobj) for o in ops)/1e6:.1f} MB")
if a.dry_run:
    sys.exit(0)
ci = api.create_commit(REPO, repo_type="dataset", operations=ops,
                       commit_message=f"{PREFIX}/{a.hf_dir}: 20-seed data_type9 image embeddings with provenance (K_extract_extra_encoders)",
                       commit_description=f"Experiment K_extract_extra_encoders ({time.strftime('%Y-%m-%d')}). New paths only; nothing existing modified.")
print("commit:", ci.oid, ci.commit_url)
json.dump(dict(commit=ci.oid, url=ci.commit_url, notes=notes, paths=[o.path_in_repo for o in ops]), open(f"{W}/hf_upload_{a.hf_dir}.json", "w"), indent=1)
