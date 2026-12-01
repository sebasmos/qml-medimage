#!/usr/bin/env python3
"""Collect Slurm CPU hours and GPU hours via sacct across all campaign folders' jobs_submitted.txt."""
import csv
import glob
import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.abspath(os.path.join(HERE, ".."))

CAMPAIGN_FOLDERS = [
    "2026-11_pool_provenance",
    "2026-11_bands_disjoint_pool",
    "2026-11_bands_disjoint_pool_vit",
    "2026-11_bands_disjoint_pool_extra",
    "2026-11_favourable_regime_disjoint_pool",
    "2026-11_scale_disjoint_pool",
    "2026-11_pool_coverage",
    "2026-11_finite_shot_disjoint_pool",
    "2026-11_finite_shot_large_q_train_only",
    "2026-11_finite_shot_large_q_disjoint_pool",
    "2026-11_repro_determinism_check",
    "2026-11_larger_n_disjoint_cpu",
    "2026-11_interpretability_disjoint_pool",
    "2026-11_repro_20_original",
    "2026-11_elixr_coreset_repro",
    "2026-11_main_analysis_ledger",
]

JOB_RX = re.compile(r"\b(\d{7,9})\b")
GPU_RX = re.compile(r"gres/gpu(?:=|:[^=]+=)(\d+)")


def parse_job_ids(path):
    ids = []
    seen = set()
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            for m in JOB_RX.findall(line):
                if m not in seen:
                    seen.add(m)
                    ids.append(m)
    return ids


def query_sacct(job_ids):
    if not job_ids:
        return []
    cmd = [
        "sacct", "-j", ",".join(job_ids), "-X", "-P", "--noheader",
        "--format=JobID,JobName,Partition,State,ElapsedRaw,NCPUS,CPUTimeRAW,AllocTRES,NodeList"
    ]
    out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
    rows = []
    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) < 9:
            continue
        jid, jname, part, state, elap, ncpus, cputime, tres, nodes = parts[:9]
        elap_s = float(elap) if elap.isdigit() else 0.0
        cpu_s = float(cputime) if cputime.isdigit() else 0.0
        m = GPU_RX.search(tres)
        ngpu = int(m.group(1)) if m else 0
        gpu_h = (elap_s * ngpu) / 3600.0
        rows.append({
            "job_id": jid, "job_name": jname, "partition": part, "state": state,
            "elapsed_sec": elap_s, "ncpus": ncpus, "cpu_hours": cpu_s / 3600.0,
            "ngpus": ngpu, "gpu_hours": gpu_h, "nodelist": nodes,
        })
    return rows


def main():
    detail = []
    summary = []
    for folder in CAMPAIGN_FOLDERS:
        jp = os.path.join(RESULTS, folder, "jobs_submitted.txt")
        if not os.path.isfile(jp):
            continue
        jids = parse_job_ids(jp)
        srows = query_sacct(jids)
        tot_cpu = sum(r["cpu_hours"] for r in srows)
        tot_gpu = sum(r["gpu_hours"] for r in srows)
        summary.append({
            "folder": folder, "n_submitted_ids": len(jids), "n_sacct_records": len(srows),
            "cpu_hours": f"{tot_cpu:.4f}", "gpu_hours": f"{tot_gpu:.4f}",
        })
        for r in srows:
            r["folder"] = folder
            detail.append(r)

    with open(os.path.join(HERE, "compute_hours_sacct.csv"), "w", newline="", encoding="utf-8") as fh:
        cols = ["folder", "n_submitted_ids", "n_sacct_records", "cpu_hours", "gpu_hours"]
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    print(f"Wrote compute_hours_sacct.csv ({len(summary)} folders, total CPU-h={sum(float(x['cpu_hours']) for x in summary):.2f}, GPU-h={sum(float(x['gpu_hours']) for x in summary):.2f})")


if __name__ == "__main__":
    main()
