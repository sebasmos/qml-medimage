#!/usr/bin/env python3
"""ELIXR-C (8 x 8 x 1376) feature map extraction and verification against stored clip-biomed-embeddings/.

Strict PhysioNet DUA compliance:
- ZERO subject_id, study_id, dicom_id, MIMIC paths, images, maps, labels, or per-row values
  are printed to stdout/stderr or written to any tracked file, smoke/, or parts/.
- Extracted arrays and reference files remain strictly in untracked work/elixr_maps/.
"""
import argparse
import concurrent.futures
import glob
import hashlib
import io
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

REPO = "/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(REPO, "work", "elixr_maps")
REF_DIR = os.path.join(WORK, "ref_clip_biomed")
IMG_ROOT = "/orcd/pool/006/lceli_shared/data/mimic-cxr-images/files/mimic-cxr-jpg/2.0.0/files"
META_CSV = "/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-metadata.csv.gz"
POOL_NPZ = os.path.join(REPO, "work", "s5_scale", "pool_rad-dino.npz")
LABELS_NPZ = os.path.join(REPO, "work", "s5_scale", "labels.npz")

MODEL_REPO = "google/cxr-foundation"
MODEL_REV = "e5af8ea44a17bad5504f7e485388d6b05786860f"
DATASET_REPO = "MITCriticalData/qml-mimic-cxr-embeddings"
DATASET_REV = "106e53ce3d31093ad26930f8ec352c355d69d33f"
SAVED_MODEL_DIR = (
    "/orcd/pool/006/lceli_shared/models/hf/hub/"
    f"models--google--cxr-foundation/snapshots/{MODEL_REV}/elixr-c-v2-pooled"
)

REF_PARQUETS = {
    "seed_0_type9": os.path.join(
        REF_DIR, "clip-biomed-embeddings/20-seeds/seed_0/data_type9_n2371.parquet"
    ),
    "seed_0_type11": os.path.join(
        REF_DIR, "clip-biomed-embeddings/20-seeds/seed_0/data_type11_n2371.parquet"
    ),
}

EXPECTED_SHAPE = (8, 8, 1376)
FLAT_DIM = 8 * 8 * 1376  # 88064
POOL_V_EXPECTED_N = 34428


def atomic_write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def atomic_write_csv(path, df):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jpg_path_from_ids(subject_id, study_id, dicom_id):
    s = str(int(subject_id))
    return f"{IMG_ROOT}/p{s[:2]}/p{s}/s{int(study_id)}/{dicom_id}.jpg"


def load_elixr_infer():
    import tensorflow as tf
    import tensorflow_text as tf_text  # noqa: F401 - registers SentencepieceOp used by SavedModel graph

    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass
    model_dir = SAVED_MODEL_DIR
    if not os.path.isdir(model_dir):
        from huggingface_hub import snapshot_download

        root = snapshot_download(
            repo_id=MODEL_REPO,
            revision=MODEL_REV,
            allow_patterns=["elixr-c-v2-pooled/**"],
            local_files_only=True,
        )
        model_dir = os.path.join(root, "elixr-c-v2-pooled")
    loaded = tf.saved_model.load(model_dir)
    infer = loaded.signatures["serving_default"]
    dev_info = {
        "tf_version": tf.__version__,
        "tf_text_version": getattr(tf_text, "__version__", "installed"),
        "n_gpus": len(gpus),
        "device_type": "GPU" if gpus else "CPU",
    }
    return tf, infer, dev_info


def make_serialized_example(jpg_path):
    """Read grayscale MIMIC-CXR-JPG, encode lossless grayscale PNG bytes, wrap in tf.train.Example."""
    import tensorflow as tf

    with Image.open(jpg_path) as im:
        gray = im.convert("L")
        buf = io.BytesIO()
        gray.save(buf, format="PNG")
        png_bytes = buf.getvalue()
    ex = tf.train.Example(
        features=tf.train.Features(
            feature={
                "image/encoded": tf.train.Feature(
                    bytes_list=tf.train.BytesList(value=[png_bytes])
                )
            }
        )
    )
    return ex.SerializeToString()


def extract_paths(
    tf, infer, paths, out_arr, start_idx=0, checkpoint_fn=None, checkpoint_every=500, workers=4
):
    """Extract ELIXR-C (8, 8, 1376) float32 flattened to (N, 88064) with threaded PNG prefetch."""
    n_total = len(paths)
    t0 = time.time()
    chunk_size = 32
    n_done = start_idx
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex_pool:
        i = start_idx
        while i < n_total:
            j = min(i + chunk_size, n_total)
            serialized_list = list(ex_pool.map(make_serialized_example, paths[i:j]))
            for offset, ser in enumerate(serialized_list):
                out = infer(input_example=tf.constant([ser]))["feature_maps_0"].numpy()
                if out.shape != (1, *EXPECTED_SHAPE):
                    raise RuntimeError(f"Unexpected ELIXR-C output shape: {out.shape}")
                out_arr[i + offset] = out[0].astype(np.float32, copy=False).reshape(-1)
            n_done = j
            i = j
            if checkpoint_fn is not None and (
                n_done % checkpoint_every < chunk_size or n_done == n_total
            ):
                checkpoint_fn(n_done)
            if n_done % 256 < chunk_size or n_done == n_total:
                dt = max(time.time() - t0, 1e-6)
                rate = (n_done - start_idx) / dt
                print(
                    f"[extract] progress={n_done}/{n_total} elapsed_s={dt:.1f} rate_img_s={rate:.2f}",
                    flush=True,
                )
    return time.time() - t0


def row_metrics(ext_vec, ref_vec):
    """Compute exact per-row comparison metrics in float64 precision (in memory only)."""
    e = np.asarray(ext_vec, dtype=np.float64)
    r = np.asarray(ref_vec, dtype=np.float64)
    en = float(np.linalg.norm(e))
    rn = float(np.linalg.norm(r))
    cos = float(np.dot(e, r) / (en * rn)) if (en > 0.0 and rn > 0.0) else float("nan")
    diff = np.abs(e - r)
    l2 = float(np.linalg.norm(e - r))
    rel_l2 = l2 / rn if rn > 0.0 else float("nan")
    return {
        "cos": cos,
        "mean_abs": float(diff.mean()),
        "max_abs": float(diff.max()),
        "l2": l2,
        "rel_l2": rel_l2,
        "norm_ratio": en / rn if rn > 0.0 else float("nan"),
        "ext_norm": en,
        "ref_norm": rn,
    }


def summarize_metrics(metrics_list, n_total_stored, n_jpg_found, n_nonfinite):
    cos = np.array([m["cos"] for m in metrics_list], dtype=np.float64)
    mabs = np.array([m["mean_abs"] for m in metrics_list], dtype=np.float64)
    xabs = np.array([m["max_abs"] for m in metrics_list], dtype=np.float64)
    l2 = np.array([m["l2"] for m in metrics_list], dtype=np.float64)
    rl2 = np.array([m["rel_l2"] for m in metrics_list], dtype=np.float64)
    nr = np.array([m["norm_ratio"] for m in metrics_list], dtype=np.float64)
    return {
        "n_total_stored": int(n_total_stored),
        "n_jpg_found": int(n_jpg_found),
        "n_verified": int(len(metrics_list)),
        "n_nonfinite": int(n_nonfinite),
        "min_cosine": float(np.min(cos)),
        "p01_cosine": float(np.percentile(cos, 1)),
        "p05_cosine": float(np.percentile(cos, 5)),
        "median_cosine": float(np.median(cos)),
        "mean_cosine": float(np.mean(cos)),
        "p95_cosine": float(np.percentile(cos, 95)),
        "max_cosine": float(np.max(cos)),
        "share_gt_0_99": float(np.mean(cos > 0.99)),
        "share_gt_0_999": float(np.mean(cos > 0.999)),
        "share_gt_0_9999": float(np.mean(cos > 0.9999)),
        "n_below_0_99": int(np.sum(cos <= 0.99)),
        "n_below_0_999": int(np.sum(cos <= 0.999)),
        "mean_abs_diff": float(np.mean(mabs)),
        "max_abs_diff": float(np.max(xabs)),
        "mean_l2_diff": float(np.mean(l2)),
        "max_l2_diff": float(np.max(l2)),
        "mean_rel_l2_diff": float(np.mean(rl2)),
        "max_rel_l2_diff": float(np.max(rl2)),
        "mean_norm_ratio": float(np.mean(nr)),
        "std_norm_ratio": float(np.std(nr)),
        "min_norm_ratio": float(np.min(nr)),
        "max_norm_ratio": float(np.max(nr)),
    }


def evaluate_gate(pooled_stats):
    checks = {
        "all_jpg_rows_verified": (
            pooled_stats["n_verified"] == pooled_stats["n_jpg_found"]
            and pooled_stats["n_verified"] > 0
        ),
        "zero_nonfinite": pooled_stats["n_nonfinite"] == 0,
        "share_gt_0_99_ge_0_99": pooled_stats["share_gt_0_99"] >= 0.99,
        "median_cosine_ge_0_995": pooled_stats["median_cosine"] >= 0.995,
        "mean_cosine_ge_0_99": pooled_stats["mean_cosine"] >= 0.99,
    }
    passed = all(checks.values())
    return ("VERIFIED" if passed else "MISMATCH"), checks


def run_smoke(n_smoke):
    t0 = time.time()
    p9 = REF_PARQUETS["seed_0_type9"]
    df_meta = pd.read_parquet(p9, columns=["dicom_id", "subject_id", "study_id"])
    sel_rows = []
    sel_paths = []
    for idx, (s, st, d) in enumerate(
        zip(df_meta["subject_id"], df_meta["study_id"], df_meta["dicom_id"])
    ):
        jp = jpg_path_from_ids(s, st, str(d))
        if os.path.exists(jp):
            sel_rows.append(idx)
            sel_paths.append(jp)
            if len(sel_rows) >= n_smoke:
                break
    assert len(sel_rows) == n_smoke, f"Expected {n_smoke} smoke JPGs, found {len(sel_rows)}"

    tf, infer, dev_info = load_elixr_infer()
    ext = np.empty((n_smoke, FLAT_DIM), dtype=np.float32)
    t_ext = extract_paths(tf, infer, sel_paths, ext, workers=4)

    t_emb = pq.read_table(p9, columns=["embedding"])["embedding"]
    metrics = []
    n_nonfinite = 0
    for k, row_idx in enumerate(sel_rows):
        ref_arr = np.asarray(t_emb[row_idx].as_py(), dtype=np.float32)
        assert ref_arr.shape == EXPECTED_SHAPE, f"Unexpected ref shape: {ref_arr.shape}"
        if not np.isfinite(ext[k]).all() or not np.isfinite(ref_arr).all():
            n_nonfinite += 1
        metrics.append(row_metrics(ext[k], ref_arr.reshape(-1)))

    stats = summarize_metrics(
        metrics, n_total_stored=n_smoke, n_jpg_found=n_smoke, n_nonfinite=n_nonfinite
    )
    gate_status, gate_checks = evaluate_gate(stats)
    out = {
        "mode": "smoke",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_repo": MODEL_REPO,
        "model_revision": MODEL_REV,
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REV,
        "expected_shape": list(EXPECTED_SHAPE),
        "device": dev_info,
        "extract_sec": round(t_ext, 2),
        "total_sec": round(time.time() - t0, 2),
        "smoke_stats": stats,
        "smoke_gate_preview": gate_status,
        "smoke_gate_checks": gate_checks,
    }
    atomic_write_json(os.path.join(HERE, "smoke", "smoke_verify.json"), out)
    print(json.dumps(out, indent=2), flush=True)


def build_verify_manifest():
    """Deterministically build the deduplicated 4,597-row seed_0 verification manifest (in memory only)."""
    source_meta = {}
    unique_dids = []
    did_to_u = {}
    unique_paths = []
    source_row_maps = {}

    for src_name, pq_path in REF_PARQUETS.items():
        df = pd.read_parquet(pq_path, columns=["dicom_id", "subject_id", "study_id"])
        n_total = len(df)
        pairs = []
        for r_idx, (s, st, d) in enumerate(
            zip(df["subject_id"], df["study_id"], df["dicom_id"])
        ):
            d_str = str(d)
            jp = jpg_path_from_ids(s, st, d_str)
            if os.path.exists(jp):
                if d_str not in did_to_u:
                    did_to_u[d_str] = len(unique_dids)
                    unique_dids.append(d_str)
                    unique_paths.append(jp)
                pairs.append((r_idx, did_to_u[d_str]))
        source_meta[src_name] = {"n_total_stored": n_total, "n_jpg_found": len(pairs)}
        source_row_maps[src_name] = pairs

    n_total_union_stored = len(
        set().union(
            *[
                set(pd.read_parquet(p, columns=["dicom_id"])["dicom_id"].astype(str))
                for p in REF_PARQUETS.values()
            ]
        )
    )
    return {
        "n_unique": len(unique_dids),
        "n_total_union_stored": int(n_total_union_stored),
        "unique_paths": unique_paths,
        "source_meta": source_meta,
        "source_row_maps": source_row_maps,
    }


def run_verify_shard(shard_id, num_shards, workers):
    """Run one sharded slice of Step 2 verification on CPU or GPU (resumable, aggregate-only)."""
    t0 = time.time()
    man = build_verify_manifest()
    n_unique = man["n_unique"]
    start = (shard_id * n_unique) // num_shards
    end = ((shard_id + 1) * n_unique) // num_shards
    n_shard = end - start

    vshard_dir = os.path.join(WORK, "verify_shards")
    os.makedirs(vshard_dir, exist_ok=True)
    npz_path = os.path.join(vshard_dir, f"vshard_{shard_id:02d}_of_{num_shards:02d}.npz")
    part_path = os.path.join(HERE, "parts", f"verify_shard_{shard_id:02d}.json")

    if os.path.exists(npz_path) and os.path.exists(part_path):
        st = json.load(open(part_path))
        if st.get("n_shard") == n_shard and st.get("model_revision") == MODEL_REV:
            print(f"[verify-shard] shard {shard_id} already complete ({n_shard} rows)", flush=True)
            return

    tf, infer, dev_info = load_elixr_infer()
    shard_paths = man["unique_paths"][start:end]
    ext = np.empty((n_shard, FLAT_DIM), dtype=np.float32)
    t_ext = extract_paths(tf, infer, shard_paths, ext, workers=workers)

    # Compare extracted slice against stored reference parquets in memory
    metric_keys = ("cos", "mean_abs", "max_abs", "l2", "rel_l2", "norm_ratio")
    per_src = {}
    for src_name, pq_path in REF_PARQUETS.items():
        local_pairs = [(r_idx, u_idx - start) for (r_idx, u_idx) in man["source_row_maps"][src_name] if start <= u_idx < end]
        t_emb = pq.read_table(pq_path, columns=["embedding"])["embedding"]
        src_vals = {k: [] for k in metric_keys}
        src_u = []
        src_nf = []
        for r_idx, l_idx in local_pairs:
            ref_arr = np.asarray(t_emb[r_idx].as_py(), dtype=np.float32)
            if ref_arr.shape != EXPECTED_SHAPE:
                raise RuntimeError(f"Unexpected stored shape in {src_name}: {ref_arr.shape}")
            e_vec = ext[l_idx]
            nf = int((not np.isfinite(e_vec).all()) or (not np.isfinite(ref_arr).all()))
            m = row_metrics(e_vec, ref_arr.reshape(-1))
            src_u.append(start + l_idx)
            src_nf.append(nf)
            for k in metric_keys:
                src_vals[k].append(m[k])
        del t_emb
        per_src[src_name] = (src_u, src_nf, src_vals)

    # Save scalar-only shard metrics (zero IDs, zero vectors) to untracked scratch
    save_dict = {"start": np.int64(start), "end": np.int64(end)}
    for src_name in REF_PARQUETS:
        src_u, src_nf, src_vals = per_src[src_name]
        save_dict[f"{src_name}__u"] = np.asarray(src_u, dtype=np.int64)
        save_dict[f"{src_name}__nf"] = np.asarray(src_nf, dtype=np.int8)
        for k in metric_keys:
            save_dict[f"{src_name}__{k}"] = np.asarray(src_vals[k], dtype=np.float64)
    tmp_npz = f"{npz_path}.tmp.{os.getpid()}.npz"
    np.savez(tmp_npz, **save_dict)
    os.replace(tmp_npz, npz_path)

    # Aggregate shard preview for parts/
    pooled_cos = {}
    n_nf_u = set()
    for src_name in REF_PARQUETS:
        src_u, src_nf, src_vals = per_src[src_name]
        for u, nf, c in zip(src_u, src_nf, src_vals["cos"]):
            if nf:
                n_nf_u.add(u)
            if u not in pooled_cos:
                pooled_cos[u] = c
    cos_arr = np.array([pooled_cos[u] for u in range(start, end)], dtype=np.float64)
    out = {
        "mode": "verify-shard",
        "shard_id": int(shard_id),
        "num_shards": int(num_shards),
        "start_row": int(start),
        "end_row": int(end),
        "n_shard": int(n_shard),
        "n_nonfinite": int(len(n_nf_u)),
        "min_cosine": float(np.min(cos_arr)),
        "median_cosine": float(np.median(cos_arr)),
        "mean_cosine": float(np.mean(cos_arr)),
        "max_cosine": float(np.max(cos_arr)),
        "share_gt_0_99": float(np.mean(cos_arr > 0.99)),
        "extract_sec": round(t_ext, 2),
        "total_sec": round(time.time() - t0, 2),
        "device": dev_info,
        "model_revision": MODEL_REV,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(part_path, out)
    print(json.dumps(out, indent=2), flush=True)


def run_verify_merge(num_shards):
    """Merge all sharded Step 2 verification metrics into exact parts/verify_summary.json & verify_by_source.csv."""
    t0 = time.time()
    man = build_verify_manifest()
    n_unique = man["n_unique"]
    vshard_dir = os.path.join(WORK, "verify_shards")
    metric_keys = ("cos", "mean_abs", "max_abs", "l2", "rel_l2", "norm_ratio")

    by_source_lists = {src: [] for src in REF_PARQUETS}
    by_source_nf = {src: 0 for src in REF_PARQUETS}
    pooled_by_u = {}
    pooled_nf_u = set()
    ref_consistency_diffs = []
    shard_extract_sec_sum = 0.0
    dev_info = None

    for k in range(num_shards):
        npz_path = os.path.join(vshard_dir, f"vshard_{k:02d}_of_{num_shards:02d}.npz")
        p_json = os.path.join(HERE, "parts", f"verify_shard_{k:02d}.json")
        if not os.path.exists(npz_path) or not os.path.exists(p_json):
            raise RuntimeError(f"Missing verification shard {k}: {npz_path} / {p_json}")
        st = json.load(open(p_json))
        shard_extract_sec_sum += float(st.get("extract_sec", 0.0))
        if dev_info is None:
            dev_info = st.get("device", {})
        d = np.load(npz_path)
        for src_name in REF_PARQUETS:
            us = d[f"{src_name}__u"]
            nfs = d[f"{src_name}__nf"]
            vals = {mk: d[f"{src_name}__{mk}"] for mk in metric_keys}
            for i in range(len(us)):
                u = int(us[i])
                nf = int(nfs[i])
                m = {mk: float(vals[mk][i]) for mk in metric_keys}
                by_source_lists[src_name].append(m)
                if nf:
                    by_source_nf[src_name] += 1
                    pooled_nf_u.add(u)
                if u not in pooled_by_u:
                    pooled_by_u[u] = m
                else:
                    ref_consistency_diffs.append(abs(m["cos"] - pooled_by_u[u]["cos"]))

    if len(pooled_by_u) != n_unique:
        raise RuntimeError(f"Expected {n_unique} merged unique rows, got {len(pooled_by_u)}")

    by_source_stats = {}
    for src_name in REF_PARQUETS:
        by_source_stats[src_name] = summarize_metrics(
            by_source_lists[src_name],
            n_total_stored=man["source_meta"][src_name]["n_total_stored"],
            n_jpg_found=man["source_meta"][src_name]["n_jpg_found"],
            n_nonfinite=by_source_nf[src_name],
        )

    pooled_metrics = [pooled_by_u[u] for u in range(n_unique)]
    pooled_stats = summarize_metrics(
        pooled_metrics,
        n_total_stored=man["n_total_union_stored"],
        n_jpg_found=n_unique,
        n_nonfinite=len(pooled_nf_u),
    )
    gate_status, gate_checks = evaluate_gate(pooled_stats)

    summary = {
        "mode": "verify-merge",
        "num_shards": int(num_shards),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_repo": MODEL_REPO,
        "model_revision": MODEL_REV,
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REV,
        "expected_shape": list(EXPECTED_SHAPE),
        "device": dev_info,
        "sum_shard_extract_sec": round(shard_extract_sec_sum, 2),
        "merge_sec": round(time.time() - t0, 2),
        "gate_status": gate_status,
        "gate_checks": gate_checks,
        "overlap_between_s0_t9_and_t11_n": len(ref_consistency_diffs),
        "overlap_ref_max_cos_diff": float(max(ref_consistency_diffs))
        if ref_consistency_diffs
        else 0.0,
        "pooled_unique": pooled_stats,
        "by_source": by_source_stats,
        "reference_files": {
            k: {"bytes": os.path.getsize(v), "md5": file_md5(v)}
            for k, v in REF_PARQUETS.items()
        },
    }
    atomic_write_json(os.path.join(HERE, "parts", "verify_summary.json"), summary)

    rows = []
    for label, st_dict in [("pooled_unique", pooled_stats)] + list(by_source_stats.items()):
        row = {"source": label, "gate_status": gate_status if label == "pooled_unique" else ""}
        row.update(st_dict)
        rows.append(row)
    atomic_write_csv(os.path.join(HERE, "parts", "verify_by_source.csv"), pd.DataFrame(rows))
    print(json.dumps({"gate_status": gate_status, "pooled_unique": pooled_stats}, indent=2), flush=True)


def run_verify(workers):
    t0 = time.time()
    source_meta = {}
    unique_dids = []
    did_to_u = {}
    unique_paths = []
    source_row_maps = {}

    for src_name, pq_path in REF_PARQUETS.items():
        df = pd.read_parquet(pq_path, columns=["dicom_id", "subject_id", "study_id"])
        n_total = len(df)
        pairs = []
        for r_idx, (s, st, d) in enumerate(
            zip(df["subject_id"], df["study_id"], df["dicom_id"])
        ):
            d_str = str(d)
            jp = jpg_path_from_ids(s, st, d_str)
            if os.path.exists(jp):
                if d_str not in did_to_u:
                    did_to_u[d_str] = len(unique_dids)
                    unique_dids.append(d_str)
                    unique_paths.append(jp)
                pairs.append((r_idx, did_to_u[d_str]))
        source_meta[src_name] = {"n_total_stored": n_total, "n_jpg_found": len(pairs)}
        source_row_maps[src_name] = pairs

    n_unique = len(unique_dids)
    n_total_union_stored = len(
        set().union(
            *[
                set(pd.read_parquet(p, columns=["dicom_id"])["dicom_id"].astype(str))
                for p in REF_PARQUETS.values()
            ]
        )
    )
    print(
        f"[verify] unique_stored={n_total_union_stored} unique_jpg_found={n_unique} "
        f"sources={source_meta}",
        flush=True,
    )

    cache_dir = os.path.join(WORK, "verify_cache")
    os.makedirs(cache_dir, exist_ok=True)
    arr_path = os.path.join(cache_dir, "extracted_s0_u911.npy")
    state_path = os.path.join(cache_dir, "state.json")

    start_idx = 0
    if os.path.exists(arr_path) and os.path.exists(state_path):
        st = json.load(open(state_path))
        if st.get("n_unique") == n_unique and st.get("model_revision") == MODEL_REV:
            start_idx = int(st.get("n_done", 0))
            ext = np.lib.format.open_memmap(arr_path, mode="r+")
        else:
            ext = np.lib.format.open_memmap(
                arr_path, mode="w+", dtype=np.float32, shape=(n_unique, FLAT_DIM)
            )
    else:
        ext = np.lib.format.open_memmap(
            arr_path, mode="w+", dtype=np.float32, shape=(n_unique, FLAT_DIM)
        )

    tf, infer, dev_info = load_elixr_infer()

    def save_ckpt(n_done):
        ext.flush()
        atomic_write_json(
            state_path,
            {"n_unique": n_unique, "n_done": int(n_done), "model_revision": MODEL_REV},
        )

    t_ext = 0.0
    if start_idx < n_unique:
        t_ext = extract_paths(
            tf,
            infer,
            unique_paths,
            ext,
            start_idx=start_idx,
            checkpoint_fn=save_ckpt,
            checkpoint_every=256,
            workers=workers,
        )
    else:
        print(f"[verify] reusing cached extractions n_done={start_idx}/{n_unique}", flush=True)

    # Compare against stored parquets row-by-row (zero IDs printed)
    by_source_stats = {}
    pooled_by_u = {}
    pooled_nonfinite_u = set()
    ref_consistency_diffs = []

    for src_name, pq_path in REF_PARQUETS.items():
        t_emb = pq.read_table(pq_path, columns=["embedding"])["embedding"]
        m_list = []
        n_nf = 0
        for r_idx, u_idx in source_row_maps[src_name]:
            ref_arr = np.asarray(t_emb[r_idx].as_py(), dtype=np.float32)
            if ref_arr.shape != EXPECTED_SHAPE:
                raise RuntimeError(f"Unexpected stored shape in {src_name}: {ref_arr.shape}")
            e_vec = np.asarray(ext[u_idx], dtype=np.float32)
            if not np.isfinite(e_vec).all() or not np.isfinite(ref_arr).all():
                n_nf += 1
                pooled_nonfinite_u.add(u_idx)
            m = row_metrics(e_vec, ref_arr.reshape(-1))
            m_list.append(m)
            if u_idx not in pooled_by_u:
                pooled_by_u[u_idx] = m
            else:
                ref_consistency_diffs.append(abs(m["cos"] - pooled_by_u[u_idx]["cos"]))
        del t_emb
        by_source_stats[src_name] = summarize_metrics(
            m_list,
            n_total_stored=source_meta[src_name]["n_total_stored"],
            n_jpg_found=source_meta[src_name]["n_jpg_found"],
            n_nonfinite=n_nf,
        )

    pooled_metrics = [pooled_by_u[u] for u in range(n_unique)]
    pooled_stats = summarize_metrics(
        pooled_metrics,
        n_total_stored=n_total_union_stored,
        n_jpg_found=n_unique,
        n_nonfinite=len(pooled_nonfinite_u),
    )
    gate_status, gate_checks = evaluate_gate(pooled_stats)

    summary = {
        "mode": "verify",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_repo": MODEL_REPO,
        "model_revision": MODEL_REV,
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REV,
        "expected_shape": list(EXPECTED_SHAPE),
        "device": dev_info,
        "extract_sec": round(t_ext, 2),
        "total_sec": round(time.time() - t0, 2),
        "gate_status": gate_status,
        "gate_checks": gate_checks,
        "overlap_between_s0_t9_and_t11_n": len(ref_consistency_diffs),
        "overlap_ref_max_cos_diff": float(max(ref_consistency_diffs))
        if ref_consistency_diffs
        else 0.0,
        "pooled_unique": pooled_stats,
        "by_source": by_source_stats,
        "reference_files": {
            k: {"bytes": os.path.getsize(v), "md5": file_md5(v)}
            for k, v in REF_PARQUETS.items()
        },
    }
    atomic_write_json(os.path.join(HERE, "parts", "verify_summary.json"), summary)

    rows = []
    for label, st_dict in [("pooled_unique", pooled_stats)] + list(by_source_stats.items()):
        row = {"source": label, "gate_status": gate_status if label == "pooled_unique" else ""}
        row.update(st_dict)
        rows.append(row)
    atomic_write_csv(os.path.join(HERE, "parts", "verify_by_source.csv"), pd.DataFrame(rows))
    print(json.dumps({"gate_status": gate_status, "pooled_unique": pooled_stats}, indent=2), flush=True)


def assert_verified_gate():
    vpath = os.path.join(HERE, "parts", "verify_summary.json")
    if not os.path.exists(vpath):
        raise RuntimeError("Missing parts/verify_summary.json: Step 2 verification must run first.")
    v = json.load(open(vpath))
    if v.get("gate_status") != "VERIFIED":
        raise RuntimeError(
            f"Pre-registered Step 2 verification gate did NOT pass (gate_status={v.get('gate_status')}). "
            "Step 3 pool extraction is blocked by RUNBOOK."
        )
    return v


def build_pool_v_manifest():
    """Deterministically build Pool V (34,428 rows = u911 & pool_42837), sorted lexicographically by dicom_id."""
    c9 = set().union(
        *[
            set(
                l.strip()
                for l in open(
                    glob.glob(
                        os.path.join(
                            REF_DIR, f"coreset-ids/seed_{s}/coreset-has_pathology-9-*-seed_{s}.txt"
                        )
                    )[0]
                )
                if l.strip()
            )
            for s in range(20)
        ]
    )
    c11 = set().union(
        *[
            set(
                l.strip()
                for l in open(
                    glob.glob(
                        os.path.join(
                            REF_DIR, f"coreset-ids/seed_{s}/coreset-has_pathology-11-*-seed_{s}.txt"
                        )
                    )[0]
                )
                if l.strip()
            )
            for s in range(20)
        ]
    )
    u911 = c9 | c11

    p = np.load(POOL_NPZ)
    lab = np.load(LABELS_NPZ)
    dic = p["dicom_id"].astype(str)
    ins = p["y"].astype(np.int64)
    pth = lab["path"].astype(np.int64)
    sty = lab["study_id"].astype(np.int64)

    mask = np.isin(dic, list(u911))
    idx = np.where(mask)[0]
    order = idx[np.argsort(dic[idx])]
    if len(order) != POOL_V_EXPECTED_N:
        raise RuntimeError(f"Expected Pool V size {POOL_V_EXPECTED_N}, got {len(order)}")

    dids = dic[order]
    mdf = (
        pd.read_csv(META_CSV, usecols=["dicom_id", "subject_id", "study_id"])
        .drop_duplicates("dicom_id")
        .set_index("dicom_id")
    )
    subs = mdf.loc[dids, "subject_id"].to_numpy(np.int64)
    stys = mdf.loc[dids, "study_id"].to_numpy(np.int64)
    assert np.array_equal(stys, sty[order]), "study_id mismatch vs labels.npz"
    paths = [jpg_path_from_ids(s, st, d) for s, st, d in zip(subs, stys, dids)]
    return {
        "dicom_id": dids,
        "subject_id": subs,
        "study_id": stys,
        "y_ins": ins[order],
        "y_path": pth[order],
        "paths": paths,
    }


def run_pool_shard(shard_id, num_shards, workers):
    assert_verified_gate()
    t0 = time.time()
    manifest = build_pool_v_manifest()
    n_total = len(manifest["dicom_id"])
    start = (shard_id * n_total) // num_shards
    end = ((shard_id + 1) * n_total) // num_shards
    n_shard = end - start
    shard_paths = manifest["paths"][start:end]

    shard_dir = os.path.join(WORK, "shards")
    os.makedirs(shard_dir, exist_ok=True)
    npy_path = os.path.join(shard_dir, f"shard_{shard_id:02d}_of_{num_shards:02d}.npy")
    state_path = os.path.join(shard_dir, f"shard_{shard_id:02d}_of_{num_shards:02d}.state.json")
    part_path = os.path.join(HERE, "parts", f"extract_shard_{shard_id:02d}.json")

    if os.path.exists(part_path) and os.path.exists(npy_path):
        st_part = json.load(open(part_path))
        if st_part.get("n_rows") == n_shard and st_part.get("n_nonfinite") == 0:
            print(f"[pool-shard] shard {shard_id} already complete ({n_shard} rows)", flush=True)
            return

    start_local = 0
    if os.path.exists(npy_path) and os.path.exists(state_path):
        st = json.load(open(state_path))
        if st.get("n_shard") == n_shard and st.get("model_revision") == MODEL_REV:
            start_local = int(st.get("n_done", 0))
            arr = np.lib.format.open_memmap(npy_path, mode="r+")
        else:
            arr = np.lib.format.open_memmap(
                npy_path, mode="w+", dtype=np.float32, shape=(n_shard, FLAT_DIM)
            )
    else:
        arr = np.lib.format.open_memmap(
            npy_path, mode="w+", dtype=np.float32, shape=(n_shard, FLAT_DIM)
        )

    tf, infer, dev_info = load_elixr_infer()

    def save_ckpt(n_done):
        arr.flush()
        atomic_write_json(
            state_path,
            {
                "shard_id": shard_id,
                "num_shards": num_shards,
                "n_shard": n_shard,
                "n_done": int(n_done),
                "model_revision": MODEL_REV,
            },
        )

    t_ext = 0.0
    if start_local < n_shard:
        t_ext = extract_paths(
            tf,
            infer,
            shard_paths,
            arr,
            start_idx=start_local,
            checkpoint_fn=save_ckpt,
            checkpoint_every=256,
            workers=workers,
        )
    arr.flush()

    n_nonfinite = 0
    norms = np.empty(n_shard, dtype=np.float64)
    for i in range(0, n_shard, 256):
        blk = np.asarray(arr[i : i + 256], dtype=np.float32)
        n_nonfinite += int((~np.isfinite(blk)).any(axis=1).sum())
        norms[i : i + len(blk)] = np.linalg.norm(blk.astype(np.float64), axis=1)

    if n_nonfinite > 0:
        raise RuntimeError(f"Found {n_nonfinite} non-finite rows in shard {shard_id}")

    out = {
        "shard_id": int(shard_id),
        "num_shards": int(num_shards),
        "start_row": int(start),
        "end_row": int(end),
        "n_rows": int(n_shard),
        "n_nonfinite": int(n_nonfinite),
        "mean_l2_norm": float(norms.mean()),
        "min_l2_norm": float(norms.min()),
        "max_l2_norm": float(norms.max()),
        "extract_sec": round(t_ext, 2),
        "total_sec": round(time.time() - t0, 2),
        "device": dev_info,
        "model_revision": MODEL_REV,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(part_path, out)
    print(json.dumps(out, indent=2), flush=True)


def run_pool_assemble(num_shards, cleanup_shards):
    assert_verified_gate()
    t0 = time.time()
    manifest = build_pool_v_manifest()
    n_total = len(manifest["dicom_id"])

    out_npy = os.path.join(WORK, "pool_v_elixr_c.npy")
    out_idx = os.path.join(WORK, "pool_v_index.npz")
    shard_dir = os.path.join(WORK, "shards")

    shard_paths = []
    for k in range(num_shards):
        p_json = os.path.join(HERE, "parts", f"extract_shard_{k:02d}.json")
        p_npy = os.path.join(shard_dir, f"shard_{k:02d}_of_{num_shards:02d}.npy")
        if not os.path.exists(p_json) or not os.path.exists(p_npy):
            raise RuntimeError(f"Missing shard {k}: {p_json} / {p_npy}")
        st = json.load(open(p_json))
        start = (k * n_total) // num_shards
        end = ((k + 1) * n_total) // num_shards
        assert st["n_rows"] == (end - start) and st["n_nonfinite"] == 0
        shard_paths.append((k, start, end, p_npy))

    tmp_npy = f"{out_npy}.tmp.{os.getpid()}.npy"
    mm = np.lib.format.open_memmap(tmp_npy, mode="w+", dtype=np.float32, shape=(n_total, FLAT_DIM))
    n_nonfinite = 0
    norms = np.empty(n_total, dtype=np.float64)
    for k, start, end, p_npy in shard_paths:
        sh = np.load(p_npy, mmap_mode="r")
        assert sh.shape == (end - start, FLAT_DIM)
        for off in range(0, end - start, 512):
            blk = np.asarray(sh[off : off + 512], dtype=np.float32)
            mm[start + off : start + off + len(blk)] = blk
            n_nonfinite += int((~np.isfinite(blk)).any(axis=1).sum())
            norms[start + off : start + off + len(blk)] = np.linalg.norm(
                blk.astype(np.float64), axis=1
            )
        print(f"[assemble] copied shard {k}/{num_shards} rows={start}:{end}", flush=True)
    mm.flush()
    del mm
    if n_nonfinite != 0:
        raise RuntimeError(f"Assembled pool has {n_nonfinite} non-finite rows")
    os.replace(tmp_npy, out_npy)

    tmp_idx = f"{out_idx}.tmp.{os.getpid()}.npz"
    np.savez(
        tmp_idx,
        dicom_id=manifest["dicom_id"],
        subject_id=manifest["subject_id"],
        study_id=manifest["study_id"],
        y_ins=manifest["y_ins"],
        y_path=manifest["y_path"],
    )
    os.replace(tmp_idx, out_idx)

    did_to_pos = {d: i for i, d in enumerate(manifest["dicom_id"])}
    pool_mm = np.load(out_npy, mmap_mode="r")
    check_metrics = {}
    for src_name, pq_path in REF_PARQUETS.items():
        df_id = pd.read_parquet(pq_path, columns=["dicom_id"])["dicom_id"].astype(str)
        t_emb = pq.read_table(pq_path, columns=["embedding"])["embedding"]
        for r_idx, d in enumerate(df_id):
            if d in did_to_pos and d not in check_metrics:
                pos = did_to_pos[d]
                ref_arr = np.asarray(t_emb[r_idx].as_py(), dtype=np.float32).reshape(-1)
                check_metrics[d] = row_metrics(np.asarray(pool_mm[pos], dtype=np.float32), ref_arr)
        del t_emb
    del pool_mm

    xchk_stats = summarize_metrics(
        list(check_metrics.values()),
        n_total_stored=len(check_metrics),
        n_jpg_found=len(check_metrics),
        n_nonfinite=0,
    )
    xchk_gate, _ = evaluate_gate(xchk_stats)
    if xchk_gate != "VERIFIED":
        raise RuntimeError(f"Assembled pool cross-check failed: {xchk_stats}")

    if cleanup_shards:
        for _, _, _, p_npy in shard_paths:
            if os.path.exists(p_npy):
                os.remove(p_npy)

    summary = {
        "mode": "pool-assemble",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_repo": MODEL_REPO,
        "model_revision": MODEL_REV,
        "pool_name": "Pool_V_u911_in_pool42837",
        "n_rows": int(n_total),
        "n_features": int(FLAT_DIM),
        "feature_shape": list(EXPECTED_SHAPE),
        "dtype": "float32",
        "n_nonfinite": int(n_nonfinite),
        "pool_private_rate": float(manifest["y_ins"].mean()),
        "pool_has_pathology_rate": float(manifest["y_path"].mean()),
        "mean_l2_norm": float(norms.mean()),
        "min_l2_norm": float(norms.min()),
        "max_l2_norm": float(norms.max()),
        "assembled_bytes": int(os.path.getsize(out_npy)),
        "assembled_cross_check_s0_overlap": xchk_stats,
        "assembled_cross_check_gate": xchk_gate,
        "shards_cleaned": bool(cleanup_shards),
        "total_sec": round(time.time() - t0, 2),
    }
    atomic_write_json(os.path.join(HERE, "parts", "pool_extract_summary.json"), summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        required=True,
        choices=["smoke", "verify", "verify-shard", "verify-merge", "pool-shard", "pool-assemble"],
    )
    ap.add_argument("--n-smoke", type=int, default=16)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--keep-shards", action="store_true")
    args = ap.parse_args()

    if args.mode == "smoke":
        run_smoke(args.n_smoke)
    elif args.mode == "verify":
        run_verify(args.workers)
    elif args.mode == "verify-shard":
        run_verify_shard(args.shard_id, args.num_shards, args.workers)
    elif args.mode == "verify-merge":
        run_verify_merge(args.num_shards)
    elif args.mode == "pool-shard":
        run_pool_shard(args.shard_id, args.num_shards, args.workers)
    elif args.mode == "pool-assemble":
        run_pool_assemble(args.num_shards, cleanup_shards=(not args.keep_shards))


if __name__ == "__main__":
    main()
