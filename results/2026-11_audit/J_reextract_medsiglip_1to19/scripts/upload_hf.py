#!/usr/bin/env python
"""J step 6: upload the re-extracted MedSigLIP parquets (seeds 1-19) + provenance.json to the gated HF dataset
MITCriticalData/qml-mimic-cxr-embeddings under reextracted-2026-11/medsiglip/seed_<s>/, and append a section to
reextracted-2026-11/README.md. Never overwrites: seeds already present (0, 1, 5 from H) keep their files; if a
target path exists and the file differs, ours goes to seed_<s>_v2/. Token from env HF_TOKEN (never printed).
Adapted from H_reextract_embeddings/scripts/upload_hf.py.
Usage: python upload_hf.py --readme-section <md file to append> [--dry-run]
"""
import os, sys, glob, json, hashlib, argparse, shutil
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

W = os.path.expanduser("~/orcd/pool/code/quantum/experiments/J_reextract_medsiglip_1to19")
REPO = "MITCriticalData/qml-mimic-cxr-embeddings"
PREFIX = "reextracted-2026-11"
ap = argparse.ArgumentParser(); ap.add_argument("--readme-section", required=True); ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
tok = os.environ.get("HF_TOKEN"); assert tok, "HF_TOKEN not set"
api = HfApi(token=tok)
info = api.repo_info(REPO, repo_type="dataset", files_metadata=True)
existing = {s.rfilename: s for s in info.siblings}

def sha256(fn):
    h = hashlib.sha256()
    with open(fn, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()

ops, notes = [], []
for s in range(1, 20):
    sd = f"{W}/embeddings/medsiglip/seed_{s}"
    pq_ = [f for f in glob.glob(f"{sd}/data_type9_*.parquet") if not os.path.basename(f).startswith("limit")]
    prov = f"{sd}/provenance.json"
    if not pq_ or not os.path.exists(prov):
        notes.append(f"seed {s}: not ready, skipped"); continue
    files = [pq_[0], prov]
    dest_dir = f"{PREFIX}/medsiglip/seed_{s}"
    clash = [f for f in files if f"{dest_dir}/{os.path.basename(f)}" in existing]
    if clash:
        identical = []
        for f in clash:
            meta = existing[f"{dest_dir}/{os.path.basename(f)}"]
            remote_sha = meta.lfs.sha256 if meta.lfs else None
            identical.append(remote_sha is not None and remote_sha == sha256(f))
        if all(identical) and len(clash) == len(files):
            notes.append(f"seed {s}: all files identical to the existing {dest_dir}/, skipped"); continue
        dest_dir = f"{PREFIX}/medsiglip/seed_{s}_v2"
        notes.append(f"seed {s}: {dest_dir}/ (existing seed_{s}/ holds H's files with other names/content; identical={identical})")
    for f in files:
        dest = f"{dest_dir}/{os.path.basename(f)}"
        if dest in existing:
            sys.exit(f"ABORT: {dest} already exists; refusing to overwrite")
        ops.append(CommitOperationAdd(path_in_repo=dest, path_or_fileobj=f))
    notes.append(f"seed {s}: -> {dest_dir}/")

# README: append a section (download current, append, upload)
rd = hf_hub_download(REPO, f"{PREFIX}/README.md", repo_type="dataset", token=tok, cache_dir=f"{W}/tmp/hfcache")
cur = open(rd).read()
sec = open(a.readme_section).read()
if sec.strip()[:60] in cur:
    print("README section already present; not appending")
else:
    new_readme = f"{W}/tmp/README_reextracted_new.md"
    open(new_readme, "w").write(cur.rstrip("\n") + "\n\n" + sec.strip() + "\n")
    ops.append(CommitOperationAdd(path_in_repo=f"{PREFIX}/README.md", path_or_fileobj=new_readme))

print("\n".join(notes))
print(f"{len(ops)} operations")
for o in ops:
    print("  ", o.path_in_repo, f"{os.path.getsize(o.path_or_fileobj)/1e6:.1f} MB")
if a.dry_run:
    sys.exit(0)
ci = api.create_commit(REPO, repo_type="dataset", operations=ops,
                       commit_message="reextracted-2026-11/medsiglip: real google/medsiglip-448 embeddings for seeds 1-19 (data_type9), with provenance; README section appended",
                       commit_description="Audit J_reextract_medsiglip_1to19 (2026-10-31/11-01). Existing files untouched (seeds 0, 1, 5 from H kept; new seeds added).")
print("commit:", ci.oid, ci.commit_url)
json.dump(dict(commit=ci.oid, url=ci.commit_url, notes=notes, paths=[o.path_in_repo for o in ops]), open(f"{W}/hf_upload.json", "w"), indent=1)
