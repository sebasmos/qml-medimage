#!/usr/bin/env python3
"""Check H / Item F: record experiment, absolute_path, byte_size, md5, consuming_experiments
for every input and provenance file read across the entire study.

File-level metadata only: zero row content is ever read, parsed, or printed.
Individual MIMIC-CXR radiograph .jpg paths (which carry DICOM UUIDs) are never enumerated.
Supports --smoke (hashes 3 small non-MIMIC files into smoke/inputs_smoke.csv) and full mode
(hashes all files into parts/inputs_part.csv and writes INPUTS.csv).
"""
import argparse
import concurrent.futures
import csv
import glob
import hashlib
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
WORK = os.path.join(REPO, "work")
SHARED = "/orcd/pool/006/lceli_shared"
EMB_BASE = os.path.join(SHARED, "DATASET", "qml-mimic-cxr-embeddings")
ECHO_EMB = os.path.join(SHARED, "jepa-embeddings-mimiciv-echo", "mimic-iv-echo-jepa-embeddings")
UUID_RX = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)

CONS_20_MAIN = (
    "2026-11_rerun_v2;2026-11_repro_20_original;2026-11_favourable_regime_disjoint_pool;"
    "2026-11_favourable_regime_controls_ext;2026-11_finite_shot_large_q_train_only;"
    "2026-11_interpretability_disjoint_pool"
)
CONS_18_MAIN = (
    "2026-11_bands_disjoint_pool;2026-11_bands_disjoint_pool_vit;2026-11_bands_disjoint_pool_extra;"
    "2026-11_favourable_regime_disjoint_pool;2026-11_favourable_regime_controls_ext;"
    "2026-11_scale_disjoint_pool;2026-11_finite_shot_disjoint_pool;"
    "2026-11_finite_shot_large_q_disjoint_pool;2026-11_larger_n_disjoint_cpu;"
    "2026-11_interpretability_disjoint_pool;2026-11_pool_coverage;2026-11_pool_provenance"
)
CONS_18_LISTS = (
    "2026-11_bands_disjoint_pool;2026-11_bands_disjoint_pool_vit;2026-11_bands_disjoint_pool_extra;"
    "2026-11_favourable_regime_disjoint_pool;2026-11_favourable_regime_controls_ext;"
    "2026-11_scale_disjoint_pool;2026-11_finite_shot_disjoint_pool;"
    "2026-11_finite_shot_large_q_disjoint_pool;2026-11_interpretability_disjoint_pool"
)


def build_input_manifest():
    """Return list of (experiment, absolute_path, consuming_experiments) covering all study inputs."""
    specs = [
        ("20_subsets_medsiglip_v2", os.path.join(EMB_BASE, "medsiglip-448-embeddings-v2", "20-seeds", "seed_*", "*.parquet"), CONS_20_MAIN),
        ("20_subsets_rad_dino", os.path.join(EMB_BASE, "rad-dino-embeddings", "20-seeds", "seed_*", "*.parquet"), CONS_20_MAIN),
        ("20_subsets_vit_b32", os.path.join(EMB_BASE, "vit-base-patch32-224-embeddings", "20-seeds", "seed_*", "*.parquet"), "2026-11_rerun_v2;2026-11_repro_20_original;2026-11_pooling"),
        ("20_subsets_vit_b32", os.path.join(EMB_BASE, "vit-base-patch32-224-embeddings", "WARNING_MIXED_MODELS.txt"), "2026-11_audit;2026-11_repro_20_original"),
        ("20_subsets_medsiglip_legacy", os.path.join(EMB_BASE, "medsiglip-448-embeddings", "20-seeds", "seed_*", "*.parquet"), "2026-11_audit;2026-11_repro_20_original"),
        ("20_subsets_medsiglip_legacy", os.path.join(EMB_BASE, "medsiglip-448-embeddings", "WARNING_MIXED_MODELS.txt"), "2026-11_audit;2026-11_repro_20_original"),
        ("20_subsets_9encoders_extra", os.path.join(EMB_BASE, "vit-base-patch16-224-in21k-embeddings", "20-seeds", "seed_*", "*.parquet"), "2026-11_extract;2026-11_pooling;2026-11_repro_20_original"),
        ("20_subsets_9encoders_extra", os.path.join(EMB_BASE, "vit-base-patch32-224-in21k-embeddings", "20-seeds", "seed_*", "*.parquet"), "2026-11_extract;2026-11_pooling;2026-11_repro_20_original"),
        ("20_subsets_9encoders_extra", os.path.join(EMB_BASE, "biomedclip-embeddings", "20-seeds", "seed_*", "*.parquet"), "2026-11_extract;2026-11_pooling;2026-11_repro_20_original"),
        ("20_subsets_9encoders_extra", os.path.join(EMB_BASE, "dinov2-base-embeddings", "20-seeds", "seed_*", "*.parquet"), "2026-11_extract;2026-11_pooling;2026-11_repro_20_original"),
        ("20_subsets_9encoders_extra", os.path.join(EMB_BASE, "medgemma-4b-it-embeddings", "20-seeds", "seed_*", "*.parquet"), "2026-11_extract;2026-11_pooling;2026-11_repro_20_original"),
        ("20_subsets_9encoders_extra", os.path.join(EMB_BASE, "xraysiglip-embeddings", "20-seeds", "seed_*", "*.parquet"), "2026-11_extract;2026-11_pooling;2026-11_repro_20_original"),
        ("20_subsets_provenance_json", os.path.join(EMB_BASE, "*", "20-seeds", "seed_*", "provenance.json"), "2026-11_extract;2026-11_pool_provenance;2026-11_repro_20_original"),
        ("20_subset_lists_coreset_ids", os.path.join(WORK, "provenance_inputs", "coreset-ids", "seed_*", "*.txt"), "2026-11_repro_20_original;2026-11_elixr_coreset_repro"),
        ("18_groups_and_pool_s5_scale", os.path.join(WORK, "s5_scale", "pool_medsiglip.npz"), CONS_18_MAIN),
        ("18_groups_and_pool_s5_scale", os.path.join(WORK, "s5_scale", "pool_rad-dino.npz"), CONS_18_MAIN),
        ("18_groups_and_pool_s5_scale", os.path.join(WORK, "s5_scale", "pool_vit-patch32-cls.npz"), "2026-11_bands_disjoint_pool_vit;2026-11_bands_disjoint_pool_extra;2026-11_scale_disjoint_pool;2026-11_pool_provenance"),
        ("18_groups_and_pool_s5_scale", os.path.join(WORK, "s5_scale", "labels.npz"), "2026-11_method_larger_n;2026-11_larger_n_disjoint_cpu;2026-11_method_interpretability;2026-11_interpretability_disjoint_pool"),
        ("18_groups_and_pool_s5_scale", os.path.join(WORK, "s5_scale", "split.npz"), "2026-11_method_larger_n;2026-11_larger_n_disjoint_cpu;2026-11_method_interpretability;2026-11_interpretability_disjoint_pool"),
        ("18_groups_and_pool_s5_scale", os.path.join(WORK, "s5_scale", "orig_meta.csv"), "2026-11_pool_coverage;2026-11_repro_20_original;2026-11_elixr_coreset_repro;2026-11_method_interpretability;2026-11_interpretability_disjoint_pool"),
        ("18_groups_lists_seed20261125", os.path.join(WORK, "provenance_inputs", "disjoint_groups_18_seed20261125", "group_*.txt"), CONS_18_LISTS),
        ("18_groups_lists_seed20261125", os.path.join(WORK, "provenance_inputs", "disjoint_groups_18_seed20261125", "groups_18_seed20261125.csv"), CONS_18_LISTS),
        ("18_groups_lists_seed20261125", os.path.join(WORK, "provenance_inputs", "disjoint_groups_18_seed20261125", "seed_20261125_meta.json"), CONS_18_LISTS),
        ("provenance_notebooks_and_selection", os.path.join(WORK, "provenance_inputs", "notebooks", "*.ipynb"), "2026-11_repro_20_original;2026-11_elixr_coreset_repro;2026-11_pool_coverage"),
        ("provenance_notebooks_and_selection", os.path.join(WORK, "drive_copy_2026-11-25", "Quantum-Echos", "mimic-cxs_data", "coreset_paper", "sibjid_gender_insurance_has_pathology.csv"), "2026-11_repro_20_original;2026-11_elixr_coreset_repro;2026-11_pool_coverage"),
        ("method_larger_n_n5", os.path.join(WORK, "n5_larger_n", "cohort.parquet"), "2026-11_method_larger_n"),
        ("method_larger_n_n5", os.path.join(WORK, "n5_larger_n", "embeddings", "*", "shard_*.parquet"), "2026-11_method_larger_n"),
        ("mimic_cxr_and_iv_metadata", os.path.join(SHARED, "data", "mimic-cxr-labels", "mimic-cxr-2.0.0-chexpert.csv.gz"), "2026-11_method_chexpert_labels;2026-11_method_comorbidity_labels;2026-11_two_repetition_finding_labels;2026-11_method_larger_n"),
        ("mimic_cxr_and_iv_metadata", os.path.join(SHARED, "data", "mimic-cxr-labels", "mimic-cxr-2.0.0-metadata.csv.gz"), "2026-11_pool_coverage;2026-11_pool_provenance;2026-11_bands_disjoint_pool;2026-11_tier3_labels_v2"),
        ("mimic_cxr_and_iv_metadata", os.path.join(SHARED, "mimic-iv-clinical-dua", "physionet.org", "files", "mimiciv", "3.1", "hosp", "admissions.csv.gz"), "2026-11_pool_coverage;2026-11_tier3_labels_v2"),
        ("mimic_cxr_and_iv_metadata", os.path.join(SHARED, "mimic-iv-clinical-dua", "physionet.org", "files", "mimiciv", "3.1", "hosp", "patients.csv.gz"), "2026-11_pool_coverage;2026-11_tier3_labels_v2;2026-11_method_interpretability"),
        ("mimic_cxr_and_iv_metadata", os.path.join(SHARED, "mimic-iv-clinical-dua", "physionet.org", "files", "mimiciv", "2.2", "hosp", "admissions.csv.gz"), "2026-11_pool_coverage"),
        ("chexpert_insurance_r4", os.path.join(SHARED, "data", "ChestXray", "Resplit_ExcludeSD_CheXpert_test_insurance.tfrecord"), "2026-11_method_chexpert_insurance"),
        ("chexpert_insurance_r4", os.path.join(WORK, "005", "sebasmos", "r4_chexpert", "embeddings", "*.npz"), "2026-11_method_chexpert_insurance"),
        ("chexpert_insurance_r4", os.path.join(WORK, "005", "sebasmos", "r4_chexpert", "embeddings", "*_provenance.json"), "2026-11_method_chexpert_insurance"),
        ("mimic_iv_echo_vjepa2", os.path.join(ECHO_EMB, "vjepa2-vitl", "train-*.parquet"), "2026-11_method_larger_n"),
        ("mimic_iv_echo_vjepa2", os.path.join(ECHO_EMB, "vjepa2.1-vitl-mimic-pt-100", "train-*.parquet"), "2026-11_method_larger_n"),
        ("mimic_iv_echo_cohort_npz", os.path.join(WORK, "s7_scale", "echo_vjepa2-vitl.npz"), "2026-11_method_larger_n;2026-11_round8_followups;2026-11_echo_new_splits"),
        ("mimic_iv_echo_cohort_npz", os.path.join(WORK, "s7_scale", "echo_vjepa2.1-vitl-mimic-pt-100.npz"), "2026-11_method_larger_n;2026-11_round8_followups;2026-11_echo_new_splits"),
        ("openml_tabular_r2", os.path.join(WORK, "r2_datasets", "*.parquet"), "2026-11_method_uci_datasets"),
        ("mnist_fmnist_r5", os.path.join(WORK, "r5_datasets", "mnist.npz"), "2026-11_method_mnist_fmnist"),
        ("mnist_fmnist_r5", os.path.join(WORK, "r5_datasets", "fmnist.npz"), "2026-11_method_mnist_fmnist"),
        ("public_scale_s5", os.path.join(WORK, "s5_scale", "pub_*.npz"), "2026-11_method_larger_n"),
        ("q2sar_dyrk1a", os.path.join(REPO, "results", "2026-11_method_q2sar_replication", "data", "dyrk1a_curated.csv"), "2026-11_method_q2sar_replication"),
        ("q2sar_dyrk1a", os.path.join(REPO, "results", "2026-11_method_q2sar_replication", "data", "dyrk1a_descriptors.csv.gz"), "2026-11_method_q2sar_replication"),
    ]
    rows = []
    seen = set()
    for exp, pat, cons in specs:
        matches = sorted(glob.glob(pat))
        if not matches and "*" not in pat:
            rows.append((exp, os.path.realpath(pat) if os.path.exists(pat) else pat, cons))
        for p in matches:
            rp = os.path.realpath(p)
            key = (exp, rp)
            if key not in seen:
                seen.add(key)
                rows.append((exp, rp, cons))
    elixr_files = [
        "/orcd/pool/006/lceli_shared/models/hf/hub/models--google--cxr-foundation/snapshots/e5af8ea44a17bad5504f7e485388d6b05786860f/elixr-c-v2-pooled/saved_model.pb",
        "/orcd/pool/006/lceli_shared/models/hf/hub/models--google--cxr-foundation/snapshots/e5af8ea44a17bad5504f7e485388d6b05786860f/elixr-c-v2-pooled/variables/variables.index",
        "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/elixr_maps/ref_clip_biomed/clip-biomed-embeddings/20-seeds/seed_0/data_type9_n2371.parquet",
        "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/elixr_maps/ref_clip_biomed/clip-biomed-embeddings/20-seeds/seed_0/data_type11_n2371.parquet",
    ]
    for fp in elixr_files:
        rp = os.path.realpath(fp) if os.path.exists(fp) else fp
        key = ("elixr_coreset_repro", rp)
        if key not in seen:
            seen.add(key)
            rows.append(("elixr_coreset_repro", rp, "2026-11_elixr_coreset_repro"))
    return rows


def hash_one(item):
    exp, path, cons = item
    if UUID_RX.search(path):
        raise ValueError(f"Refusing to record path containing UUID: {os.path.basename(path)}")
    if not os.path.isfile(path):
        return {"experiment": exp, "absolute_path": path, "byte_size": -1, "md5": "MISSING", "consuming_experiments": cons}
    sz = os.path.getsize(path)
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return {"experiment": exp, "absolute_path": path, "byte_size": sz, "md5": h.hexdigest(), "consuming_experiments": cons}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    items = build_input_manifest()
    if args.smoke:
        smoke_items = [x for x in items if x[0] in ("openml_tabular_r2", "q2sar_dyrk1a")][:3]
        out_dir = os.path.join(HERE, "smoke")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "inputs_smoke.csv")
        target = smoke_items
    else:
        os.makedirs(os.path.join(HERE, "parts"), exist_ok=True)
        out_path = os.path.join(HERE, "parts", "inputs_part.csv")
        target = items

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        results = list(ex.map(hash_one, target))

    cols = ["experiment", "absolute_path", "byte_size", "md5", "consuming_experiments"]
    tmp = out_path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    os.replace(tmp, out_path)

    if not args.smoke:
        final_csv = os.path.join(HERE, "INPUTS.csv")
        tmp2 = final_csv + ".tmp"
        with open(tmp2, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
            w.writeheader()
            w.writerows(results)
        os.replace(tmp2, final_csv)

    n_ok = sum(1 for r in results if r["md5"] != "MISSING")
    n_miss = sum(1 for r in results if r["md5"] == "MISSING")
    tot_gb = sum(max(0, r["byte_size"]) for r in results) / (1024 ** 3)
    print(f"hash_inputs done ({'smoke' if args.smoke else 'full'}): {n_ok} hashed, {n_miss} missing, {tot_gb:.2f} GiB -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
