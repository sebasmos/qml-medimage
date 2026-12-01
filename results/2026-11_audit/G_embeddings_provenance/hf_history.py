"""Check G(b): commit history of the HF dataset. Token is taken from env HF_TOKEN, never printed.
Usage: HF_TOKEN=... python -I hf_history.py <out_dir>"""
import os
import sys
import json

import pandas as pd
from huggingface_hub import HfApi

out = sys.argv[1]
REPO = "MITCriticalData/qml-mimic-cxr-embeddings"
api = HfApi(token=os.environ["HF_TOKEN"])
commits = api.list_repo_commits(REPO, repo_type="dataset")
rows = []
for i, c in enumerate(commits):
    rows.append({"commit": c.commit_id[:10], "date": c.created_at.isoformat(timespec="minutes"),
                 "authors": "|".join(c.authors or []), "title": c.title})
cdf = pd.DataFrame(rows)
cdf.to_csv(os.path.join(out, "hf_commits.csv"), index=False)
print(len(cdf), "commits"); print(cdf.to_string(max_colwidth=70))

# which seed-level files changed in each commit (diff consecutive trees, by blob id)
def tree(rev):
    return {f.path: (getattr(f, "blob_id", None), getattr(f, "size", None))
            for f in api.list_repo_tree(REPO, repo_type="dataset", revision=rev, recursive=True)
            if hasattr(f, "size")}

changes = []
prev = {}
for c in reversed(commits):
    t = tree(c.commit_id)
    for p, v in t.items():
        if p not in prev:
            changes.append({"commit": c.commit_id[:10], "date": c.created_at.isoformat(timespec="minutes"), "change": "added", "path": p, "size": v[1]})
        elif prev[p][0] != v[0]:
            changes.append({"commit": c.commit_id[:10], "date": c.created_at.isoformat(timespec="minutes"), "change": "modified", "path": p, "size": v[1]})
    for p in prev:
        if p not in t:
            changes.append({"commit": c.commit_id[:10], "date": c.created_at.isoformat(timespec="minutes"), "change": "deleted", "path": p, "size": None})
    prev = t
ch = pd.DataFrame(changes)
ch.to_csv(os.path.join(out, "hf_file_changes.csv"), index=False)
ch["enc"] = ch.path.str.split("/").str[0]
ch["seedlvl"] = ch.path.str.extract(r"(seed_\d+)")[0].fillna("top")
print(ch.groupby(["commit", "date", "change", "enc"]).size().to_string())
