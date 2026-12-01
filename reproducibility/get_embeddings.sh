#!/usr/bin/env bash
# (b) Download the gated dataset MITCriticalData/qml-mimic-cxr-embeddings into $QML_EMBEDDINGS_DIR,
# keeping its folder layout (<encoder>-embeddings/20-seeds/seed_<s>/...), which qml_exact/data.py expects.
# Needs a Hugging Face token with access to the dataset (granted to credentialed PhysioNet users).
#   ENCODERS="medsiglip-448-embeddings-v2 rad-dino-embeddings" bash reproducibility/get_embeddings.sh
set -euo pipefail
: "${HF_TOKEN:?set HF_TOKEN to a Hugging Face token with access to the gated dataset}"
: "${QML_EMBEDDINGS_DIR:?set QML_EMBEDDINGS_DIR to the destination folder}"
ENCODERS="${ENCODERS:-medsiglip-448-embeddings-v2 rad-dino-embeddings vit-base-patch32-224-embeddings}"
export ENCODERS
python - <<'PY'
import os
from huggingface_hub import snapshot_download
dest = os.environ["QML_EMBEDDINGS_DIR"]
encs = os.environ["ENCODERS"].split()
snapshot_download(repo_id="MITCriticalData/qml-mimic-cxr-embeddings", repo_type="dataset",
                  allow_patterns=[f"{e}/*" for e in encs] + ["*.md", "*.py"], local_dir=dest, max_workers=4)
for e in encs:
    n = sum(len(f) for _, _, f in os.walk(os.path.join(dest, e)))
    print(f"{e}: {n} files")
PY
echo "Next: rebuild the clinical columns from your PhysioNet copy with restore_columns.py (see the dataset README)."
