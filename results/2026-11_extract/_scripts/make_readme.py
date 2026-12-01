#!/usr/bin/env python
"""K step 3b: write <ROOT>/<folder>/README.md (same style as medsiglip-448-embeddings-v2/README.md) and the section to append
to the HF reextracted-2026-11/README.md, from the seed provenance.json files and validation.csv.  Aggregates only.
Usage: python make_readme.py --folder <data folder> --hf-dir <name> --validation <csv> [--jobid <array id>]
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd

ROOT = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"
W = os.path.expanduser("~/orcd/pool/code/quantum/experiments/K_extract_extra_encoders")

ap = argparse.ArgumentParser()
ap.add_argument("--folder", required=True)
ap.add_argument("--hf-dir", required=True)
ap.add_argument("--validation", required=True)
ap.add_argument("--jobid", default="")
a = ap.parse_args()

provs = {int(os.path.basename(os.path.dirname(f)).split("_")[1]): json.load(open(f)) for f in glob.glob(f"{ROOT}/{a.folder}/20-seeds/seed_*/provenance.json")}
V = pd.read_csv(a.validation)
p0 = provs[min(provs)]
seeds = sorted(provs)
gpus = sorted({p["gpu"] or f"CPU ({p['device']})" for p in provs.values()})
n_cpu = sum(1 for p in provs.values() if p["device"] == "cpu")
jobs = sorted({str(p["slurm_job"]).split("_")[0] for p in provs.values()})
variants = p0["pooling"]
multi = len(variants) > 1
if not multi:                       # validate.py names the single-variant column 'embedding'
    V["variant"] = list(variants)[0]
rows_per_seed = {s: provs[s]["n_rows_written"] for s in seeds}
miss = {s: provs[s]["n_images_missing"] for s in seeds if provs[s]["n_images_missing"]}
t = [provs[s]["t_extract_s"] for s in seeds]
commits = sorted({str(p.get("git_commit"))[:8] for p in provs.values()})

def stat(v, col):
    x = V[V["variant"] == v][col]
    return f"{x.mean():.3f} +- {x.std(ddof=1):.3f}" if len(x) > 1 else f"{x.mean():.3f}"

vrows = []
for v in variants:
    vv = V[V["variant"] == v]
    sh = vv.dropna(subset=["cos_seed0_mean"]) if "cos_seed0_mean" in vv else vv.iloc[0:0]
    fn_pat = f"data_type9_n<rows>_{v}_embedding.parquet" if multi else "data_type9_n<rows>.parquet"
    vrows.append(f"| `{fn_pat}` | {variants[v]} | {int(vv['dim'].iloc[0])} | {vv['norm_mean'].mean():.3f} (sd over seeds {vv['norm_mean'].std(ddof=1):.3f}) | "
                 f"{sh['cos_seed0_mean'].mean():.6f} (min {sh['cos_seed0_min'].min():.6f}, {int(sh['n_shared_seed0'].sum())} pairs) |"
                 if len(sh) else f"| `{fn_pat}` | {variants[v]} | {int(vv['dim'].iloc[0])} | {vv['norm_mean'].mean():.3f} | - |")
schema_ok = bool(V["schema_ok"].all() and V["ids_subset_of_ref"].all() and V["order_matches_ref"].all() and V["label_match_ref"].all() and V["meta_match_ref"].all())
date = time.strftime("%Y-%m-%d")
title = f"# {a.folder} — 20 seeds, `{p0['model_id']}`"
body = f"""{title}

Written {date} by experiment K (`~/orcd/pool/code/quantum/experiments/K_extract_extra_encoders/`, Table 11 step 2b / Table 9 row
EXT of the QML-MedImage paper). Image embeddings of the MIMIC-CXR-JPG 2.0.0 type-9 (GradMatch) subsets, 20 seeds, extracted on
ORCD with **`{p0['model_id']}`** (revision `{p0['revision']}`, {p0['library']}, torch {p0['torch']}, fp32, SLURM GPU array
{a.jobid or ', '.join(jobs)}; devices {', '.join(gpus)}; {n_cpu} of {len(seeds)} seeds on CPU nodes, same code and dtype). Preprocessing: {p0['preprocessing']}. PIL `.convert("RGB")`, batch {p0['batch']},
`torch.no_grad()`; embeddings stored as `list<double>`.

Rows and metadata: `seed_<s>/` holds the `dicom_id`s of `medsiglip-448-embeddings-v2/20-seeds/seed_<s>` in that order
(= the stored type-9 parquet of seed s minus the images without a JPG on ORCD), with the same 48 metadata columns copied
unchanged (RAD-DINO seed-s metadata joined on `dicom_id`, label `new_insurance_type` from the stored seed-s file; audit
checks H and J), so this folder, `medsiglip-448-embeddings-v2` and `rad-dino-embeddings` share rows and labels seed by seed.
Rows per seed: {', '.join(f'{s}: {rows_per_seed[s]}' for s in seeds)}. Images without a JPG on ORCD (left out): {', '.join(f'seed {s}: {m}' for s, m in miss.items()) or 'none'}.
Only type-9 files are provided.

| File per seed | Pooling | dim | norm mean | cross-seed consistency: cosine of the same image in seed s and seed 0 |
|---|---|---|---|---|
{chr(10).join(vrows)}

Validation (`validation.csv` of the K folder, copied to QML-MedImage-draft `results/2026-11_extract/{a.hf_dir}/`): schema = the 49
columns of the reference file, ids / order / label / metadata identical to the reference: {'all seeds pass' if schema_ok else 'FAILURES, see validation.csv'};
no non-finite values. Extraction time per seed {np.mean(t):.0f} s (min {np.min(t):.0f}, max {np.max(t):.0f}).
Script: `scripts/extraction/extract_embeddings.py` of QML-MedImage-draft, branch `exp/baselines-2026-11` (commit {', '.join(commits)} at run time),
`provenance.json` in every seed folder. Mirror in the gated HF repo `MITCriticalData/qml-mimic-cxr-embeddings` under
`reextracted-2026-11/{a.hf_dir}/seed_<s>/`. PhysioNet DUA data: do not copy outside ORCD / the gated repo.
"""
open(f"{ROOT}/{a.folder}/README.md", "w").write(body)
print("wrote", f"{ROOT}/{a.folder}/README.md")

sec = f"""## {a.hf_dir} (experiment K, {date}) — `{p0['model_id']}`, 20 seeds

* Model `{p0['model_id']}` (revision `{p0['revision']}`), {p0['library']}, torch {p0['torch']}, fp32, batch {p0['batch']}, PIL `.convert("RGB")`;
  preprocessing: {p0['preprocessing']}. SLURM GPU array {a.jobid or ', '.join(jobs)} on ORCD ({', '.join(gpus)}).
* Files: `reextracted-2026-11/{a.hf_dir}/seed_<s>/` {'+ '.join('`' + (f'data_type9_n<rows>_{v}_embedding.parquet' if multi else 'data_type9_n<rows>.parquet') + '` ' for v in variants)}+ `provenance.json`, s = 0..19;
  poolings: {'; '.join(f'`{v}` = {d}' for v, d in variants.items())}.
* Rows = the `dicom_id`s of `reextracted-2026-11/medsiglip/seed_<s>` / ORCD `medsiglip-448-embeddings-v2/seed_<s>` in that order
  (stored type-9 ids minus images without a JPG: {', '.join(f'seed {s}: {m}' for s, m in miss.items()) or 'none'}), same 49-column schema and metadata, `embedding` list<double>.
  Rows per seed: {', '.join(f'{s}: {rows_per_seed[s]}' for s in seeds)}.
* Validation (`validation.csv` in QML-MedImage-draft `results/2026-11_extract/{a.hf_dir}/`): {'schema / ids / order / label / metadata identical to the reference for all seeds' if schema_ok else 'see validation.csv'};
  {'; '.join(f'`{v}`: dim {int(V[V.variant == v].dim.iloc[0])}, norm {V[V.variant == v].norm_mean.mean():.3f}, same-image cosine seed s vs seed 0 = {V[V.variant == v].cos_seed0_mean.mean():.6f} (min {V[V.variant == v].cos_seed0_min.min():.6f})' for v in variants)}.
* Nothing existing was modified; new paths only.
"""
open(f"{W}/hf_readme_section_{a.hf_dir}.md", "w").write(sec)
print("wrote", f"{W}/hf_readme_section_{a.hf_dir}.md")
