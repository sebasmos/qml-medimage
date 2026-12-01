#!/usr/bin/env python
"""J2 step: upload the re-extracted data_type5 / data_type11 MedSigLIP parquets (seeds 1-19) + provenance_data_type<t>.json to the gated HF dataset
MITCriticalData/qml-mimic-cxr-embeddings under reextracted-2026-11/medsiglip/seed_<s>/ (seed_1_v2, seed_5_v2 for seeds 1 and 5, as J did),
append a section to reextracted-2026-11/README.md and extend the dataset-card line of `medsiglip-448-embeddings` (only that line).
Never overwrites an existing path (aborts). Old READMEs are saved in L_hf_consolidation/readme_before/. Token from the .env file (never printed)."""
import os, sys, glob, json, argparse
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download
sys.path.insert(0, os.path.dirname(__file__)); from hftok import token
W = os.path.expanduser("~/orcd/pool/code/quantum/experiments/J2_medsiglip_types5_11")
BEFORE = os.path.expanduser("~/orcd/pool/code/quantum/experiments/L_hf_consolidation/readme_before")
REPO = "MITCriticalData/qml-mimic-cxr-embeddings"; PREFIX = "reextracted-2026-11"
ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true"); a = ap.parse_args()
tok = token(); api = HfApi(token=tok)
existing = {s.rfilename for s in api.repo_info(REPO, repo_type="dataset").siblings}
ops, notes = [], []
for s in range(1, 20):
    d = f"{PREFIX}/medsiglip/seed_{s}" + ("_v2" if s in (1, 5) else "")
    files = sorted(glob.glob(f"{W}/embeddings/seed_{s}/data_type*.parquet")) + sorted(glob.glob(f"{W}/embeddings/seed_{s}/provenance_data_type*.json"))
    assert len(files) == 4, (s, files)
    for f in files:
        dest = f"{d}/{os.path.basename(f)}"
        if dest in existing: sys.exit(f"ABORT: {dest} exists")
        ops.append(CommitOperationAdd(path_in_repo=dest, path_or_fileobj=f))
    notes.append(f"seed {s} -> {d}/")
os.makedirs(BEFORE, exist_ok=True); os.makedirs(f"{W}/tmp", exist_ok=True)
def get(path):
    p = hf_hub_download(REPO, path, repo_type="dataset", token=tok, cache_dir=f"{W}/tmp/hfcache", force_download=True)
    return open(p).read()
# reextracted README: append section
cur = get(f"{PREFIX}/README.md"); sec = open(f"{W}/hf_readme_section.md").read()
open(f"{BEFORE}/reextracted-2026-11_README_before_J2.md", "w").write(cur)
assert "check J2" not in cur
open(f"{W}/tmp/README_reextracted_new.md", "w").write(cur.rstrip("\n") + "\n\n" + sec.strip() + "\n")
ops.append(CommitOperationAdd(path_in_repo=f"{PREFIX}/README.md", path_or_fileobj=f"{W}/tmp/README_reextracted_new.md"))
# dataset card: edit only the medsiglip-448-embeddings table line
card = get("README.md"); open(f"{BEFORE}/README_before_J2.md", "w").write(card)
lines = card.split("\n"); idx = [i for i, l in enumerate(lines) if l.startswith("| `medsiglip-448-embeddings/` |")]
assert len(idx) == 1; l = lines[idx[0]]; assert l.endswith(" |") and "types 5 and 11" not in l
lines[idx[0]] = l[:-2] + " Types 5 and 11 of seeds 1 to 19 now also re-extracted, see `reextracted-2026-11/medsiglip/`. |"
open(f"{W}/tmp/README_card_new.md", "w").write("\n".join(lines))
ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=f"{W}/tmp/README_card_new.md"))
print("\n".join(notes)); print(len(ops), "operations", round(sum(os.path.getsize(o.path_or_fileobj) for o in ops) / 1e6), "MB")
import difflib
print("card diff lines changed:", sum(1 for x in difflib.ndiff(card.split("\n"), lines) if x[0] in "+-"))
if a.dry_run: sys.exit(0)
ci = api.create_commit(REPO, repo_type="dataset", operations=ops,
    commit_message="reextracted-2026-11/medsiglip: real google/medsiglip-448 embeddings for data_type5 and data_type11, seeds 1-19, with provenance; README section + card line",
    commit_description="Audit J2_medsiglip_types5_11 (2026-11-01). Follow-up of check J. No existing file overwritten (new paths only; two README edits).")
print("commit:", ci.oid, ci.commit_url)
json.dump(dict(commit=ci.oid, url=ci.commit_url, notes=notes, paths=[o.path_in_repo for o in ops]), open(f"{W}/hf_upload.json", "w"), indent=1)
