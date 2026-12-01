#!/usr/bin/env python3
"""rd_select.py: Deterministic 10% clean-export sample and 5% determinism manifest builder.

Pre-registered seed: REPRO_SAMPLE_SEED = 20261126 (RUNBOOK.md of this folder).
Wave-invariant per-folder seeding ensures Wave 2 additions never perturb Wave 1 selections.
Also builds clean git-archive exports into untracked work/clean_export_repro_det/<folder>/export.

Strict PhysioNet DUA: file/unit metadata and aggregates only. Zero per-row records or patient IDs.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
REPO = os.path.dirname(RESULTS)
WORK_BASE = os.path.join(REPO, "work", "clean_export_repro_det")
EXCLUDE_FILE = os.path.join(REPO, "work", "qrp_candidates", "exclude_nodes.txt")

REPRO_SAMPLE_SEED = 20261126
SAMPLE_FRAC = 0.10
DET_FRAC = 0.05

# Pinned Wave 1 registry (verified Final Gate commits).
# Wave 2 folders are appended via dated Amendments as each clears Final Gate.
FOLDER_REGISTRY = [
    {
        "folder": "2026-11_repro_20_original",
        "commit": "6a2c3b60",
        "wave": 1,
        "env": "qml-medimage",
        "omp_mode": "1",
        "cpus": 8,
        "mem": "24G",
        "n_expected": 73,
    },
    {
        "folder": "2026-11_bands_disjoint_pool",
        "commit": "15bf4350e347b7d81e743a2f350ba72a3977ba67",
        "wave": 1,
        "env": "qml-medimage",
        "omp_mode": "1",
        "cpus": 8,
        "mem": "32G",
        "n_expected": 828,
    },
    {
        "folder": "2026-11_bands_disjoint_pool_vit",
        "commit": "6eb5439f54aca21514526654703e4b3758cd129c",
        "wave": 1,
        "env": "qml-medimage",
        "omp_mode": "1",
        "cpus": 8,
        "mem": "32G",
        "n_expected": 414,
    },
    {
        "folder": "2026-11_scale_disjoint_pool",
        "commit": "966587e2de0043f475709aa87950551a862de5e2",
        "wave": 1,
        "env": "qml-medimage",
        "omp_mode": "1",
        "cpus": 8,
        "mem": "32G",
        "n_expected": 1188,
    },
    {
        "folder": "2026-11_larger_n_disjoint_cpu",
        "commit": "76d983d794fcf1e558355f7a2f1ea1989cb9a6e9",
        "wave": 1,
        "env": "qml-medimage",
        "omp_mode": "1",
        "cpus": 8,
        "mem": "24G",
        "n_expected": 270,
    },
    {
        "folder": "2026-11_finite_shot_large_q_train_only",
        "commit": "155c0feed6601b20c287fa667475e07009007cd7",
        "wave": 1,
        "env": "qml-medimage",
        "omp_mode": "auto",
        "cpus": 4,
        "mem": "16G",
        "n_expected": 100,
    },
    {
        "folder": "2026-11_finite_shot_disjoint_pool",
        "commit": "48614d30206b23e8166e2dc7557283dc949fc565",
        "wave": 1,
        "env": "qml-medimage",
        "omp_mode": "auto",
        "cpus": 4,
        "mem": "16G",
        "n_expected": 216,
    },
    {
        "folder": "2026-11_finite_shot_large_q_disjoint_pool",
        "commit": "ed8102b7029e6dacd26a37145fc51374580cb8b7",
        "wave": 1,
        "env": "qml-medimage",
        "omp_mode": "auto",
        "cpus": 4,
        "mem": "16G",
        "n_expected": 180,
    },
    {
        "folder": "2026-11_pool_coverage",
        "commit": "4781308a542c422b65c8847fc21e03c13cb850d5",
        "wave": 1,
        "env": "qml-medimage",
        "omp_mode": "1",
        "cpus": 8,
        "mem": "32G",
        "n_expected": 1,
    },
    {
        "folder": "2026-11_pool_provenance",
        "commit": "1ac848c0e193e0b826cbd5a61a276c5e8cc6c78c",
        "wave": 1,
        "env": "qml-embed",
        "omp_mode": "1",
        "cpus": 16,
        "mem": "32G",
        "n_expected": 2,
    },
    {
        "folder": "2026-11_interpretability_disjoint_pool",
        "commit": "e3338950",
        "wave": 2,
        "env": "qml-medimage",
        "omp_mode": "1",
        "cpus": 8,
        "mem": "24G",
        "n_expected": 232,
    },
    {
        "folder": "2026-11_bands_disjoint_pool_extra",
        "commit": "7a78152f",
        "wave": 2,
        "env": "qml-medimage",
        "omp_mode": "1",
        "cpus": 8,
        "mem": "32G",
        "n_expected": 1188,
    },
    {
        "folder": "2026-11_favourable_regime_disjoint_pool",
        "commit": "a399b8e0",
        "wave": 2,
        "env": "qml-medimage",
        "omp_mode": "auto",
        "cpus": 16,
        "mem": "48G",
        "n_expected": 1100,
    },
]

REGISTRY_BY_NAME = {r["folder"]: r for r in FOLDER_REGISTRY}


def folder_seed(folder_name):
    h = hashlib.sha256(f"{REPRO_SAMPLE_SEED}:{folder_name}".encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def parse_slurm_nodelist(nl):
    """Expand compact Slurm node strings like node[1300-1302,1305] into a sorted list."""
    if not nl or nl in ("None assigned", "unknown", ""):
        return []
    nl = nl.strip()
    if "[" not in nl:
        return [x.strip() for x in nl.split(",") if x.strip()]
    out = []
    # Split outside brackets
    parts = re.findall(r"[^\s,]+\[[^\]]+\]|[^\s,]+", nl)
    for part in parts:
        m = re.match(r"^([^\[]+)\[([^\]]+)\](.*)$", part)
        if not m:
            out.append(part)
            continue
        pref, body, suff = m.group(1), m.group(2), m.group(3)
        for tok in body.split(","):
            if "-" in tok:
                a, b = tok.split("-", 1)
                width = len(a)
                for v in range(int(a), int(b) + 1):
                    out.append(f"{pref}{v:0{width}d}{suff}")
            else:
                out.append(f"{pref}{tok}{suff}")
    return sorted(set(out))


def sacct_nodes_for_folder(folder_name):
    """Fallback: query sacct for all job IDs in results/<folder>/jobs_submitted.txt."""
    jfile = os.path.join(RESULTS, folder_name, "jobs_submitted.txt")
    if not os.path.exists(jfile):
        return []
    txt = open(jfile, "r", encoding="utf-8", errors="ignore").read()
    jids = sorted(set(re.findall(r"\b(30\d{6}|29\d{6})\b", txt)))
    if not jids:
        return []
    try:
        res = subprocess.run(
            ["sacct", "-j", ",".join(jids), "--format=JobID,NodeList,State", "-n", "-P"],
            capture_output=True, text=True, timeout=30, check=False,
        )
    except Exception:
        return []
    nodes = set()
    for line in res.stdout.splitlines():
        cols = line.split("|")
        if len(cols) < 3:
            continue
        jid, nl, st = cols[0].strip(), cols[1].strip(), cols[2].strip()
        if "." in jid:
            continue
        if st.startswith("CANCELLED") or st == "PENDING":
            continue
        for n in parse_slurm_nodelist(nl):
            if n and not n.startswith("None"):
                nodes.add(n)
    return sorted(nodes)


def scan_logs_for_units(folder_name, patterns):
    """Extract {unit_id: host} from results/<folder>/logs/* using regex patterns."""
    log_dir = os.path.join(RESULTS, folder_name, "logs")
    mapping = {}
    if not os.path.isdir(log_dir):
        return mapping
    for lp in sorted(glob.glob(os.path.join(log_dir, "*"))):
        if not os.path.isfile(lp):
            continue
        txt = open(lp, "r", encoding="utf-8", errors="ignore").read()
        cur_host = None
        for line in txt.splitlines():
            mh = re.search(r"host=([A-Za-z0-9_.-]+)", line)
            if mh:
                cur_host = mh.group(1)
            if not cur_host:
                continue
            for pat in patterns:
                for m in re.finditer(pat, line):
                    mapping[m.group(1)] = cur_host
    return mapping


def enumerate_units(folder_name):
    """Return sorted list of canonical unit dicts for a folder."""
    fdir = os.path.join(RESULTS, folder_name)
    pdir = os.path.join(fdir, "parts")
    assert os.path.isdir(pdir), f"Missing parts directory: {pdir}"
    units = []

    if folder_name == "2026-11_repro_20_original":
        jsons = sorted(glob.glob(os.path.join(pdir, "part_*.json")))
        for p in jsons:
            bn = os.path.basename(p)
            stem = bn[:-5]
            obj = json.load(open(p, "r", encoding="utf-8"))
            enc = str(obj.get("model", obj.get("arm", "audit")))
            host = str(obj.get("host") or "")
            if not host and obj.get("rows"):
                host = str(obj["rows"][0].get("host", "unknown"))
            if not host:
                host = "unknown"
            est = int(max(30, min(600, round(float(obj.get("elapsed_sec", 120))))))
            units.append({
                "unit_id": stem,
                "encoder": enc,
                "orig_node": host,
                "expected_files": [bn],
                "est_sec": est,
            })

    elif folder_name in ("2026-11_bands_disjoint_pool", "2026-11_bands_disjoint_pool_vit"):
        csvs = sorted(glob.glob(os.path.join(pdir, "cell_*.csv")) + glob.glob(os.path.join(pdir, "full_*.csv")))
        for p in csvs:
            bn = os.path.basename(p)
            stem = bn[:-4]
            df = pd.read_csv(p, usecols=["model", "host"])
            enc = str(df["model"].iloc[0])
            host = str(df["host"].iloc[0])
            if "_q16_" in stem:
                est = 210
            elif stem.startswith("full_"):
                est = 70
            else:
                est = 30
            units.append({
                "unit_id": stem,
                "encoder": enc,
                "orig_node": host,
                "expected_files": [bn],
                "est_sec": est,
            })

    elif folder_name == "2026-11_scale_disjoint_pool":
        csvs = sorted(glob.glob(os.path.join(pdir, "unit_*.csv")))
        for p in csvs:
            bn = os.path.basename(p)
            stem = bn[:-4]
            df = pd.read_csv(p, usecols=["model", "q_label", "host"])
            enc = str(df["model"].iloc[0])
            ql = str(df["q_label"].iloc[0])
            host = str(df["host"].iloc[0])
            est = 160 if ql in ("full", "512") else (90 if ql in ("256", "128") else 45)
            units.append({
                "unit_id": stem,
                "encoder": enc,
                "orig_node": host,
                "expected_files": [bn],
                "est_sec": est,
            })

    elif folder_name == "2026-11_larger_n_disjoint_cpu":
        jsons = sorted(glob.glob(os.path.join(pdir, "*.json")))
        log_map = scan_logs_for_units(folder_name, [r"done ([A-Za-z0-9_.-]+) in ", r"skip existing ([A-Za-z0-9_.-]+)"])
        sacct_fallback = None
        for p in jsons:
            bn = os.path.basename(p)
            stem = bn[:-5]
            obj = json.load(open(p, "r", encoding="utf-8"))
            enc = str(obj["encoder"])
            host = log_map.get(stem, "")
            if not host:
                if sacct_fallback is None:
                    sacct_fallback = sacct_nodes_for_folder(folder_name)
                host = "|".join(sacct_fallback[:12]) if sacct_fallback else "unknown"
            est = int(max(30, min(420, round(float(obj.get("total_sec", 90))))))
            units.append({
                "unit_id": stem,
                "encoder": enc,
                "orig_node": host,
                "expected_files": [bn],
                "est_sec": est,
            })

    elif folder_name in (
        "2026-11_finite_shot_large_q_train_only",
        "2026-11_finite_shot_disjoint_pool",
        "2026-11_finite_shot_large_q_disjoint_pool",
    ):
        s_files = sorted(glob.glob(os.path.join(pdir, "S_*.csv")))
        pats = [
            r"task=\d+ unit=([A-Za-z0-9_.-]+)",
            r"unit=\d+ task=\d+ tag=([A-Za-z0-9_.-]+)",
            r"SKIP completed unit ([A-Za-z0-9_.-]+)",
        ]
        log_map = scan_logs_for_units(folder_name, pats)
        sacct_fallback = None
        for p in s_files:
            bn = os.path.basename(p)
            tag = bn[2:-4]
            enc = tag.split("_q")[0]
            host = log_map.get(tag, "")
            if not host:
                if sacct_fallback is None:
                    sacct_fallback = sacct_nodes_for_folder(folder_name)
                host = "|".join(sacct_fallback[:12]) if sacct_fallback else "unknown"
            est = 210 if "_qfull_" in tag else 110
            units.append({
                "unit_id": tag,
                "encoder": enc,
                "orig_node": host,
                "expected_files": [f"S_{tag}.csv", f"K_{tag}.csv", f"R_{tag}.csv"],
                "est_sec": est,
            })

    elif folder_name == "2026-11_pool_coverage":
        p = os.path.join(pdir, "part_full.json")
        obj = json.load(open(p, "r", encoding="utf-8"))
        units.append({
            "unit_id": "part_full",
            "encoder": "all",
            "orig_node": str(obj.get("host", "unknown")),
            "expected_files": ["part_full.json"],
            "est_sec": 200,
        })

    elif folder_name == "2026-11_interpretability_disjoint_pool":
        jsons = sorted(glob.glob(os.path.join(pdir, "*.json")))
        log_map = scan_logs_for_units(folder_name, [r"done ([A-Za-z0-9_.-]+) in ", r"skip existing ([A-Za-z0-9_.-]+)"])
        sacct_fallback = None
        for p in jsons:
            bn = os.path.basename(p)
            stem = bn[:-5]
            obj = json.load(open(p, "r", encoding="utf-8"))
            enc = str(obj.get("encoder", "unknown"))
            host = log_map.get(stem, "")
            if not host:
                if sacct_fallback is None:
                    sacct_fallback = sacct_nodes_for_folder(folder_name)
                host = "|".join(sacct_fallback[:12]) if sacct_fallback else "unknown"
            est = int(max(45, min(900, round(float(obj.get("sec", 250))))))
            units.append({
                "unit_id": stem,
                "encoder": enc,
                "orig_node": host,
                "expected_files": [bn],
                "est_sec": est,
            })

    elif folder_name == "2026-11_bands_disjoint_pool_extra":
        u_files = sorted(glob.glob(os.path.join(pdir, "unit_*.csv")))
        for p in u_files:
            bn = os.path.basename(p)
            stem = bn[5:-4]  # strip unit_ and .csv
            df = pd.read_csv(p, usecols=["model", "q", "host"])
            enc = str(df["model"].iloc[0])
            q_val = int(df["q"].iloc[0])
            host = str(df["host"].iloc[0])
            est = 420 if q_val == 16 else 220
            units.append({
                "unit_id": stem,
                "encoder": enc,
                "orig_node": host,
                "expected_files": [f"unit_{stem}.csv", f"grid_{stem}.csv", f"geom_{stem}.csv"],
                "est_sec": est,
            })

    elif folder_name == "2026-11_favourable_regime_disjoint_pool":
        csvs = sorted(
            glob.glob(os.path.join(pdir, "t2a_*.csv"))
            + glob.glob(os.path.join(pdir, "t2b_*.csv"))
            + glob.glob(os.path.join(pdir, "s20_*.csv"))
        )
        for p in csvs:
            bn = os.path.basename(p)
            stem = bn[:-4]
            df = pd.read_csv(p, usecols=["model", "host", "sec_total"])
            enc = str(df["model"].iloc[0])
            host = str(df["host"].iloc[0])
            if stem.startswith("t2a_"):
                est = int(max(120, min(400, round(float(df["sec_total"].iloc[0])))))
            else:
                # Heavy Tier 2b / Item D s20 units: force 1 unit per Slurm task (est > target_sec=750)
                est = 800
            units.append({
                "unit_id": stem,
                "encoder": enc,
                "orig_node": host,
                "expected_files": [bn],
                "est_sec": est,
            })

    elif folder_name == "2026-11_pool_provenance":
        for enc in ("medsiglip-v2", "rad-dino"):
            p = os.path.join(pdir, f"prov_{enc}.json")
            obj = json.load(open(p, "r", encoding="utf-8"))
            units.append({
                "unit_id": enc,
                "encoder": enc,
                "orig_node": str(obj.get("host", "unknown")),
                "expected_files": [f"prov_{enc}.json", f"prov_{enc}.csv", "pool_image_check.json"],
                "est_sec": 360,
            })
    else:
        raise ValueError(f"Unsupported folder: {folder_name}")

    units.sort(key=lambda u: u["unit_id"])
    expected_n = REGISTRY_BY_NAME[folder_name]["n_expected"]
    assert len(units) == expected_n, f"{folder_name}: found {len(units)} units, expected {expected_n}"
    return units


def stratified_sample(units, folder_name):
    """Deterministically draw ceil(0.10*N) units stratified by encoder and flag first ceil(0.05*N) for double run."""
    n_total = len(units)
    n_repro = int(math.ceil(SAMPLE_FRAC * n_total))
    n_det = int(math.ceil(DET_FRAC * n_total))
    rng = np.random.RandomState(folder_seed(folder_name))

    by_enc = {}
    for u in units:
        by_enc.setdefault(u["encoder"], []).append(u)
    encs = sorted(by_enc.keys())
    n_encs = len(encs)

    # Proportional allocation with largest-remainder rounding
    exact = {e: n_repro * len(by_enc[e]) / float(n_total) for e in encs}
    quotas = {e: int(math.floor(exact[e])) for e in encs}
    if n_repro >= n_encs:
        for e in encs:
            if quotas[e] == 0 and len(by_enc[e]) > 0:
                quotas[e] = 1
    rem = n_repro - sum(quotas.values())
    if rem > 0:
        order = sorted(encs, key=lambda e: (-(exact[e] - quotas[e]), e))
        for e in order:
            if rem == 0:
                break
            if quotas[e] < len(by_enc[e]):
                quotas[e] += 1
                rem -= 1
    elif rem < 0:
        order = sorted(encs, key=lambda e: (exact[e] - quotas[e], e))
        for e in order:
            if rem == 0:
                break
            if quotas[e] > (1 if n_repro >= n_encs else 0):
                quotas[e] -= 1
                rem += 1
    assert sum(quotas.values()) == n_repro

    # If n_repro < n_encs (e.g. pool_provenance N=2, n_repro=1), choose stratum via rng
    if n_repro < n_encs:
        quotas = {e: 0 for e in encs}
        chosen_encs = list(rng.choice(encs, size=n_repro, replace=False))
        for e in chosen_encs:
            quotas[str(e)] = 1

    draws_by_enc = {}
    for e in encs:
        q = quotas[e]
        pool = by_enc[e]
        if q == 0:
            draws_by_enc[e] = []
        else:
            idx = rng.choice(len(pool), size=q, replace=False)
            draws_by_enc[e] = [pool[int(i)] for i in idx]

    # Round-robin interleave so first n_det units span all encoders proportionally
    selected = []
    max_len = max((len(v) for v in draws_by_enc.values()), default=0)
    for pos in range(max_len):
        for e in encs:
            if pos < len(draws_by_enc[e]):
                selected.append(dict(draws_by_enc[e][pos]))

    assert len(selected) == n_repro
    for i, u in enumerate(selected):
        u["sample_order"] = i
        u["is_det_5pct"] = 1 if i < n_det else 0
    return selected


def build_task_plan(manifest_rows, target_sec=750, max_nodes_per_batch=24):
    """Pack selected units into Slurm tasks and submission batches respecting node-exclusion bounds."""
    base_exclude = ["node2413", "node2020", "node3310"]
    if os.path.exists(EXCLUDE_FILE):
        raw = open(EXCLUDE_FILE, "r", encoding="utf-8").read().strip()
        base_exclude = sorted(set(base_exclude) | {x.strip() for x in raw.split(",") if x.strip()})

    # Separate qml-embed (pool_provenance) from qml-medimage
    batches = []
    task_id = 0

    for env_name in ("qml-medimage", "qml-embed"):
        env_rows = [r for r in manifest_rows if r["env"] == env_name]
        if not env_rows:
            continue
        # Sort by (folder, orig_node, unit_id) so units sharing orig_node cluster together!
        env_rows.sort(key=lambda r: (r["folder"], r["orig_node"], r["unit_id"]))

        # Pack into tasks of ~target_sec
        tasks = []
        cur_units = []
        cur_sec = 0
        cur_nodes = set()
        for r in env_rows:
            w = int(r["est_sec"]) * (2 if int(r["is_det_5pct"]) == 1 else 1)
            r_nodes = {n for n in str(r["orig_node"]).split("|") if n and n != "unknown"}
            if cur_units and (cur_sec + w > target_sec or len(cur_nodes | r_nodes) > 10 or cur_units[0]["omp_mode"] != r["omp_mode"]):
                tasks.append({
                    "task_id": task_id,
                    "env": env_name,
                    "omp_mode": cur_units[0]["omp_mode"],
                    "cpus": max(u["cpus"] for u in cur_units),
                    "est_sec": cur_sec,
                    "orig_nodes": sorted(cur_nodes),
                    "units": cur_units,
                })
                task_id += 1
                cur_units = []
                cur_sec = 0
                cur_nodes = set()
            cur_units.append(r)
            cur_sec += w
            cur_nodes |= r_nodes
        if cur_units:
            tasks.append({
                "task_id": task_id,
                "env": env_name,
                "omp_mode": cur_units[0]["omp_mode"],
                "cpus": max(u["cpus"] for u in cur_units),
                "est_sec": cur_sec,
                "orig_nodes": sorted(cur_nodes),
                "units": cur_units,
            })
            task_id += 1

        # Group tasks into submission batches so each batch excludes <= max_nodes_per_batch original nodes
        cur_batch_tasks = []
        cur_batch_nodes = set()
        for t in tasks:
            tn = set(t["orig_nodes"])
            if cur_batch_tasks and (
                len(cur_batch_nodes | tn) > max_nodes_per_batch
                or cur_batch_tasks[0]["omp_mode"] != t["omp_mode"]
                or cur_batch_tasks[0]["cpus"] != t["cpus"]
            ):
                bidx = len(batches)
                excl = sorted(set(base_exclude) | cur_batch_nodes)
                batches.append({
                    "batch_id": bidx,
                    "env": env_name,
                    "omp_mode": cur_batch_tasks[0]["omp_mode"],
                    "cpus": cur_batch_tasks[0]["cpus"],
                    "n_tasks": len(cur_batch_tasks),
                    "task_ids": [x["task_id"] for x in cur_batch_tasks],
                    "orig_nodes_excluded": sorted(cur_batch_nodes),
                    "exclude_arg": ",".join(excl),
                })
                cur_batch_tasks = []
                cur_batch_nodes = set()
            cur_batch_tasks.append(t)
            cur_batch_nodes |= tn
        if cur_batch_tasks:
            bidx = len(batches)
            excl = sorted(set(base_exclude) | cur_batch_nodes)
            batches.append({
                "batch_id": bidx,
                "env": env_name,
                "omp_mode": cur_batch_tasks[0]["omp_mode"],
                "cpus": cur_batch_tasks[0]["cpus"],
                "n_tasks": len(cur_batch_tasks),
                "task_ids": [x["task_id"] for x in cur_batch_tasks],
                "orig_nodes_excluded": sorted(cur_batch_nodes),
                "exclude_arg": ",".join(excl),
            })

    # Flatten all tasks indexed by task_id
    all_tasks = []
    # Reconstruct cleanly from batches
    task_lookup = {}
    for env_name in ("qml-medimage", "qml-embed"):
        pass
    return batches


def generate_manifest_and_plan(folders, out_dir, plan_out=None, manifest_only=False, plan_folders=None):
    rows = []
    for folder_name in folders:
        spec = REGISTRY_BY_NAME[folder_name]
        all_u = enumerate_units(folder_name)
        sel = stratified_sample(all_u, folder_name)
        for u in sel:
            rows.append({
                "folder": folder_name,
                "wave": spec["wave"],
                "commit": spec["commit"],
                "env": spec["env"],
                "omp_mode": spec["omp_mode"],
                "cpus": spec["cpus"],
                "n_folder_units": len(all_u),
                "sample_order": u["sample_order"],
                "is_det_5pct": u["is_det_5pct"],
                "unit_id": u["unit_id"],
                "encoder": u["encoder"],
                "orig_node": u["orig_node"],
                "est_sec": u["est_sec"],
                "expected_files": ";".join(u["expected_files"]),
            })

    # Build tasks and batches cleanly in one pass (optionally scoped to plan_folders to avoid disturbing live plans)
    plan_set = set(plan_folders) if plan_folders else set(folders)
    plan_rows = [r for r in rows if r["folder"] in plan_set]
    base_exclude = ["node2413", "node2020", "node3310"]
    if os.path.exists(EXCLUDE_FILE):
        raw = open(EXCLUDE_FILE, "r", encoding="utf-8").read().strip()
        base_exclude = sorted(set(base_exclude) | {x.strip() for x in raw.split(",") if x.strip()})

    tasks = []
    batches = []
    task_id = 0
    for env_name in ("qml-medimage", "qml-embed"):
        env_rows = [r for r in plan_rows if r["env"] == env_name]
        env_rows.sort(key=lambda r: (r["omp_mode"], r["cpus"], r["folder"], r["orig_node"], r["unit_id"]))
        env_tasks = []
        cur_units = []
        cur_sec = 0
        cur_nodes = set()
        for r in env_rows:
            w = int(r["est_sec"]) * (2 if int(r["is_det_5pct"]) == 1 else 1)
            r_nodes = {n for n in str(r["orig_node"]).split("|") if n and n != "unknown"}
            if cur_units and (
                cur_sec + w > 750
                or len(cur_nodes | r_nodes) > 10
                or cur_units[0]["omp_mode"] != r["omp_mode"]
                or cur_units[0]["cpus"] != r["cpus"]
            ):
                env_tasks.append({
                    "task_id": task_id,
                    "env": env_name,
                    "omp_mode": cur_units[0]["omp_mode"],
                    "cpus": cur_units[0]["cpus"],
                    "est_sec": cur_sec,
                    "orig_nodes": sorted(cur_nodes),
                    "units": [
                        {
                            "folder": u["folder"],
                            "commit": u["commit"],
                            "unit_id": u["unit_id"],
                            "is_det_5pct": u["is_det_5pct"],
                            "orig_node": u["orig_node"],
                            "expected_files": u["expected_files"].split(";"),
                        }
                        for u in cur_units
                    ],
                })
                for u in cur_units:
                    u["task_id"] = task_id
                task_id += 1
                cur_units = []
                cur_sec = 0
                cur_nodes = set()
            cur_units.append(r)
            cur_sec += w
            cur_nodes |= r_nodes
        if cur_units:
            env_tasks.append({
                "task_id": task_id,
                "env": env_name,
                "omp_mode": cur_units[0]["omp_mode"],
                "cpus": cur_units[0]["cpus"],
                "est_sec": cur_sec,
                "orig_nodes": sorted(cur_nodes),
                "units": [
                    {
                        "folder": u["folder"],
                        "commit": u["commit"],
                        "unit_id": u["unit_id"],
                        "is_det_5pct": u["is_det_5pct"],
                        "orig_node": u["orig_node"],
                        "expected_files": u["expected_files"].split(";"),
                    }
                    for u in cur_units
                ],
            })
            for u in cur_units:
                u["task_id"] = task_id
            task_id += 1

        tasks.extend(env_tasks)

        cur_b = []
        cur_bnodes = set()
        for t in env_tasks:
            tn = set(t["orig_nodes"])
            if cur_b and (
                len(cur_bnodes | tn) > 24
                or cur_b[0]["omp_mode"] != t["omp_mode"]
                or cur_b[0]["cpus"] != t["cpus"]
            ):
                bidx = len(batches)
                excl = sorted(set(base_exclude) | cur_bnodes)
                batches.append({
                    "batch_id": bidx,
                    "env": env_name,
                    "omp_mode": cur_b[0]["omp_mode"],
                    "cpus": cur_b[0]["cpus"],
                    "n_tasks": len(cur_b),
                    "task_ids": [x["task_id"] for x in cur_b],
                    "orig_nodes_excluded": sorted(cur_bnodes),
                    "exclude_arg": ",".join(excl),
                })
                cur_b = []
                cur_bnodes = set()
            cur_b.append(t)
            cur_bnodes |= tn
        if cur_b:
            bidx = len(batches)
            excl = sorted(set(base_exclude) | cur_bnodes)
            batches.append({
                "batch_id": bidx,
                "env": env_name,
                "omp_mode": cur_b[0]["omp_mode"],
                "cpus": cur_b[0]["cpus"],
                "n_tasks": len(cur_b),
                "task_ids": [x["task_id"] for x in cur_b],
                "orig_nodes_excluded": sorted(cur_bnodes),
                "exclude_arg": ",".join(excl),
            })

    # Attach batch_id to planned rows (leave -1 for folders outside plan_folders)
    tid_to_bid = {}
    for b in batches:
        for tid in b["task_ids"]:
            tid_to_bid[tid] = b["batch_id"]
    for r in rows:
        if "task_id" in r:
            r["batch_id"] = tid_to_bid[r["task_id"]]
        else:
            r["task_id"] = -1
            r["batch_id"] = -1

    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame(rows)
    df = df.sort_values(["folder", "sample_order"]).reset_index(drop=True)
    manifest_csv = os.path.join(out_dir, "manifest_units.csv")
    df.to_csv(manifest_csv, index=False)

    if manifest_only:
        print(f"Wrote {manifest_csv} ({len(df)} units, {int(df['is_det_5pct'].sum())} doubled)", flush=True)
        return

    plan = {
        "repro_sample_seed": REPRO_SAMPLE_SEED,
        "sample_frac": SAMPLE_FRAC,
        "det_frac": DET_FRAC,
        "folders": [REGISTRY_BY_NAME[f] for f in folders if f in plan_set],
        "n_selected_units": int(len(plan_rows)),
        "n_det_5pct_units": int(sum(int(r["is_det_5pct"]) for r in plan_rows)),
        "n_tasks": len(tasks),
        "n_batches": len(batches),
        "batches": batches,
        "tasks": tasks,
    }
    plan_json = plan_out or os.path.join(out_dir, "task_plan.json")
    with open(plan_json, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)

    print(
        f"Wrote {manifest_csv} ({len(df)} total units, {int(df['is_det_5pct'].sum())} doubled) "
        f"and {plan_json} ({len(plan_rows)} planned units, {len(tasks)} tasks across {len(batches)} batches)",
        flush=True,
    )
    for b in batches:
        print(
            f"  batch {b['batch_id']}: env={b['env']} omp={b['omp_mode']} cpus={b['cpus']} "
            f"tasks={b['task_ids'][0]}..{b['task_ids'][-1]} ({b['n_tasks']} tasks, "
            f"{len(b['orig_nodes_excluded'])} orig nodes excluded)",
            flush=True,
        )


def export_clean_archives(folders, force=False, work_base=None):
    """Export clean git-archive snapshots for each folder into work_base (node-local /tmp preferred)."""
    base = work_base or WORK_BASE
    os.makedirs(base, exist_ok=True)
    src_s5 = os.path.join(REPO, "work", "s5_scale")
    assert os.path.isdir(src_s5), f"Missing read-only pool dir: {src_s5}"

    for folder_name in folders:
        spec = REGISTRY_BY_NAME[folder_name]
        commit = spec["commit"]
        f_work = os.path.join(base, folder_name)
        exp_dir = os.path.join(f_work, "export")
        commit_txt = os.path.join(f_work, "export_commit.txt")

        if (not force) and os.path.isfile(commit_txt):
            existing = open(commit_txt, "r", encoding="utf-8").read().strip()
            if (existing == commit or existing.startswith(commit)) and os.path.isdir(exp_dir) and not os.path.exists(os.path.join(exp_dir, ".git")):
                print(f"clean export already ready: {folder_name} @ {existing[:8]}", flush=True)
                continue

        if os.path.exists(exp_dir):
            shutil.rmtree(exp_dir)
        os.makedirs(exp_dir, exist_ok=True)
        cmd = f"git -C '{REPO}' archive --format=tar '{commit}' | tar -x -C '{exp_dir}'"
        subprocess.run(["bash", "-c", cmd], check=True)
        assert not os.path.exists(os.path.join(exp_dir, ".git")), "clean export must not contain .git"

        # Symlink strictly read-only input data directories (zero .py code)
        exp_work = os.path.join(exp_dir, "work")
        os.makedirs(exp_work, exist_ok=True)
        for sub_name in ("s5_scale", "hf_upload_2026-11-25"):
            src_sub = os.path.join(REPO, "work", sub_name)
            if os.path.isdir(src_sub):
                dst_sub = os.path.join(exp_work, sub_name)
                if os.path.islink(dst_sub) or os.path.exists(dst_sub):
                    os.unlink(dst_sub)
                os.symlink(src_sub, dst_sub)
        for rel_sub in (os.path.join("qtq_bands_tuned", "units"), os.path.join("qe6_bands_widegrid", "units")):
            src_sub = os.path.join(REPO, "work", rel_sub)
            if os.path.isdir(src_sub):
                dst_sub = os.path.join(exp_work, rel_sub)
                os.makedirs(os.path.dirname(dst_sub), exist_ok=True)
                if os.path.islink(dst_sub) or os.path.exists(dst_sub):
                    os.unlink(dst_sub)
                os.symlink(src_sub, dst_sub)

        full_commit = subprocess.check_output(["git", "-C", REPO, "rev-parse", commit], text=True).strip()
        with open(commit_txt, "w", encoding="utf-8") as f:
            f.write(full_commit + "\n")
        print(f"exported clean archive: {folder_name} @ {full_commit[:8]} -> {exp_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Select 10%/5% units and build clean git-archive exports.")
    ap.add_argument("--folders", default=None, help="Comma-separated folder names (default: all registered).")
    ap.add_argument("--write-manifest", action="store_true", help="Write manifest_units.csv and task plan JSON.")
    ap.add_argument("--plan-out", default=None, help="Optional custom output path for task plan JSON (avoids disturbing live task_plan.json).")
    ap.add_argument("--plan-folders", default=None, help="Comma-separated subset of folders to include in --plan-out.")
    ap.add_argument("--export-clean", action="store_true", help="Create clean git-archive exports under --work-base.")
    ap.add_argument("--work-base", default=None, help="Target root for clean exports (e.g. /tmp/rd_export_<jobid>).")
    ap.add_argument("--force-export", action="store_true", help="Recreate clean exports even if commit matches.")
    ap.add_argument("--out-dir", default=HERE)
    args = ap.parse_args()

    if args.folders:
        folders = [x.strip() for x in args.folders.split(",") if x.strip()]
    else:
        folders = [r["folder"] for r in FOLDER_REGISTRY]

    plan_folders = [x.strip() for x in args.plan_folders.split(",") if x.strip()] if args.plan_folders else None

    if args.write_manifest:
        generate_manifest_and_plan(folders, args.out_dir, plan_out=args.plan_out, plan_folders=plan_folders)
    if args.export_clean:
        export_clean_archives(folders, force=args.force_export, work_base=args.work_base)
    if not args.write_manifest and not args.export_clean:
        ap.error("Specify --write-manifest and/or --export-clean.")


if __name__ == "__main__":
    main()
