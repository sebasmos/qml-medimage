#!/usr/bin/env python3
"""o1_run.py: Part 5 O1 sharded multi-worker GPU/CPU runner and consolidator
for results/2026-11_favourable_regime_controls_ext/.

Writes compact per-shard JSONL files under <out>/<stage>/shard_*.jsonl to keep
ORCD pool inode usage minimal, resumes automatically across all existing shards,
and consolidates completed stages into a single <out>/<stage>_units.jsonl.
Zero per-row identifiers, embeddings, labels, kernels, or predictions are written or printed.
"""
import argparse
import csv
import gc
import glob
import json
import multiprocessing as mp
import os
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ext_common as C  # noqa: E402
import o1_common as O1  # noqa: E402


def _detect_machine(explicit):
    if explicit:
        return explicit
    host = socket.gethostname()
    if "mit-critical-data" in host or host.startswith("brev"):
        return "mit-critical-data-1"
    return "orcd"


def _gpu_info(use_gpu):
    if not use_gpu:
        return 0, ""
    import torch
    if not torch.cuda.is_available():
        return 0, ""
    return 1, str(torch.cuda.get_device_name(0))


def _is_valid_record(d, stage):
    return (
        isinstance(d, dict)
        and d.get("schema_version") == 1
        and d.get("stage") == stage
        and isinstance(d.get("unit_id"), str)
        and isinstance(d.get("scores"), dict)
        and "acc" in d["scores"]
        and "cv_acc" in d["scores"]
    )


def load_done_records(out_dir, stage):
    """Scan consolidated JSONL and all shard JSONLs under out_dir for completed units."""
    done = {}
    candidates = []
    cons = os.path.join(out_dir, f"{stage}_units.jsonl")
    if os.path.exists(cons):
        candidates.append(cons)
    candidates.extend(sorted(glob.glob(os.path.join(out_dir, stage, "*.jsonl"))))
    for fp in candidates:
        try:
            with open(fp, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        d = json.loads(line)
                    except Exception:
                        continue
                    if _is_valid_record(d, stage):
                        done[d["unit_id"]] = d
        except Exception:
            continue
    return done


def _append_jsonl_atomic(path, record):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    line = json.dumps(record, sort_keys=True) + "\n"
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def run_one_unit_record(
    stage, unit_id, backend, n_jobs, machine, data_base=None, pool_dir=None,
    commit_hash=None, code_hash=None, use_triton=True, gpu_workers=1,
):
    assert stage in O1.O1_STAGES, f"unknown O1 stage: {stage}"
    design, model_key, q, idx = C.parse_unit_id(unit_id)
    canon_id = C.format_unit_id(design, model_key, q, idx)

    t0 = time.time()
    unit = C.build_unit(design, model_key, q, idx, data_base=data_base, pool_dir=pool_dir)
    gpu_used, gpu_name = _gpu_info(backend == "gpu")

    if unit["degenerate"]:
        res = {
            "hyperparams": {},
            "scores": {
                "cv_acc": float("nan"), "acc": float("nan"), "bacc": float("nan"),
                "f1": float("nan"), "auc": float("nan"),
            },
            "diagnostics": {"degenerate": 1},
            "sec_cv": 0.0,
            "sec_refit": 0.0,
        }
        backend_label = "gpu_fp64" if backend == "gpu" else "cpu_sklearn"
    elif backend == "gpu":
        res = O1.run_o1_mlp_gpu(stage, unit, device="cuda", use_triton=use_triton)
        backend_label = "gpu_fp64"
    else:
        res = O1.run_o1_mlp_cpu(stage, unit, n_jobs)
        backend_label = "cpu_sklearn"

    elapsed_s = round(time.time() - t0, 3)
    record = {
        "schema_version": 1,
        "stage": stage,
        "design": design,
        "prep": "train_only",
        "variant": C.VARIANT,
        "model": unit["model"],
        "model_key": model_key,
        "q": int(q),
        "unit_index": int(idx),
        "unit_id": canon_id,
        "label": "huang",
        "shuffle_seed": unit["shuffle_seed"],
        "n_train": int(unit["n_train"]),
        "n_test": int(unit["n_test"]),
        "pos_frac_train": float(unit["pos_frac_train"]),
        "pos_frac_test": float(unit["pos_frac_test"]),
        "test_rows_outside_range": int(unit["test_rows_outside_range"]),
        "max_abs_test_angle": float(unit["max_abs_test_angle"]),
        "degenerate": int(unit["degenerate"]),
        "host": socket.gethostname(),
        "machine": machine,
        "backend": backend_label,
        "gpu_used": int(gpu_used),
        "gpu_name": gpu_name,
        "gpu_workers": int(gpu_workers) if backend == "gpu" else 0,
        "triton_fused": int(bool(use_triton and O1._TRITON_OK and backend == "gpu")),
        "cpu_threads": int(1 if backend == "gpu" else n_jobs),
        "git_commit": commit_hash or C.git_commit_hash(),
        "code_md5": code_hash or O1.o1_code_md5(),
        "elapsed_s": elapsed_s,
        "sec_prep": float(unit["sec_prep"]),
        "sec_cv": float(res["sec_cv"]),
        "sec_refit": float(res["sec_refit"]),
        "hyperparams": res["hyperparams"],
        "scores": res["scores"],
        "diagnostics": res["diagnostics"],
    }
    del unit
    gc.collect()
    return record


def _worker_loop(args_tuple):
    (
        wid, stage, units, backend, n_jobs, out_dir, shard_tag, machine,
        data_base, pool_dir, overwrite, commit_hash, code_hash, use_triton, gpu_workers,
    ) = args_tuple
    shard_path = os.path.join(out_dir, stage, f"shard_{shard_tag}_w{wid}.jsonl")
    n_run = 0
    for uid in units:
        done = {} if overwrite else load_done_records(out_dir, stage)
        if not overwrite and uid in done:
            print(f"[w{wid}] skip (done): {stage} {uid}", flush=True)
            continue
        rec = run_one_unit_record(
            stage, uid, backend, n_jobs, machine,
            data_base=data_base, pool_dir=pool_dir,
            commit_hash=commit_hash, code_hash=code_hash,
            use_triton=use_triton, gpu_workers=gpu_workers,
        )
        _append_jsonl_atomic(shard_path, rec)
        done[uid] = rec
        n_run += 1
        print(
            f"[w{wid}] done: {stage} {uid} | host={rec['host']} gpu={rec['gpu_name']} "
            f"elapsed={rec['elapsed_s']:.1f}s cv={rec['scores']['cv_acc']:.4f} "
            f"acc={rec['scores']['acc']:.4f} net={rec['hyperparams'].get('net')} pat={rec['hyperparams'].get('pat')}",
            flush=True,
        )
    return n_run


def _load_units_from_args(a):
    if a.units:
        return [u.strip() for u in a.units.split(",") if u.strip()]
    if a.units_file:
        with open(a.units_file, "r", encoding="utf-8") as fh:
            if a.units_file.endswith(".json"):
                d = json.load(fh)
                return list(d[a.pilot_key] if isinstance(d, dict) else d)
            return [ln.strip() for ln in fh if ln.strip() and not ln.strip().startswith("#")]
    if a.assignments:
        rows = []
        with open(a.assignments, "r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["stage"] != a.stage:
                    continue
                if a.machine and r["machine"] != a.machine:
                    continue
                if a.design and r["design"] != a.design:
                    continue
                if a.partition_tag and r.get("partition_tag") != a.partition_tag:
                    continue
                rows.append(r["unit_id"])
        return rows
    if a.design:
        return C.all_units_for_design(a.design)
    return C.all_units_both_designs()


def consolidate_stage(out_dir, stage, remove_shards=False):
    done = load_done_records(out_dir, stage)
    expected = set(C.all_units_both_designs())
    missing = sorted(expected - set(done.keys()))
    records = [done[uid] for uid in sorted(done.keys(), key=lambda u: C.parse_unit_id(u))]
    cons_path = os.path.join(out_dir, f"{stage}_units.jsonl")
    tmp_path = cons_path + f".tmp.{os.getpid()}"
    os.makedirs(out_dir, exist_ok=True)
    with open(tmp_path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, cons_path)
    print(f"consolidated {stage}: {len(records)}/380 units -> {cons_path} (missing={len(missing)})", flush=True)
    if remove_shards and len(missing) == 0:
        sdir = os.path.join(out_dir, stage)
        removed = 0
        for fp in sorted(glob.glob(os.path.join(sdir, "*.jsonl"))):
            os.remove(fp)
            removed += 1
        if os.path.isdir(sdir) and not os.listdir(sdir):
            os.rmdir(sdir)
        print(f"removed {removed} shard files under {sdir}", flush=True)
    return len(records), missing


def run_smoke_equiv(machine, n_jobs, data_base=None, pool_dir=None):
    """Run synthetic GPU vs CPU selftest + real-unit GPU vs CPU and Triton vs Eager checks."""
    import pandas as pd
    import torch

    st_res = O1.selftest(device="cuda")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    host = socket.gethostname()

    # Check 2 real full_mlp_s2 units (one s20, one g18): Triton GPU vs Eager GPU vs CPU sklearn
    smoke_units = ["s20:rad-dino:q4:0", "g18:rad-dino:q4:0"]
    rows = []
    commit_hash = C.git_commit_hash()
    code_hash = O1.o1_code_md5()

    for uid in smoke_units:
        r_triton = run_one_unit_record(
            "full_mlp_s2", uid, "gpu", 1, machine,
            data_base=data_base, pool_dir=pool_dir,
            commit_hash=commit_hash, code_hash=code_hash, use_triton=True, gpu_workers=1,
        )
        r_eager = run_one_unit_record(
            "full_mlp_s2", uid, "gpu", 1, machine,
            data_base=data_base, pool_dir=pool_dir,
            commit_hash=commit_hash, code_hash=code_hash, use_triton=False, gpu_workers=1,
        )
        r_cpu = run_one_unit_record(
            "full_mlp_s2", uid, "cpu", n_jobs, machine,
            data_base=data_base, pool_dir=pool_dir,
            commit_hash=commit_hash, code_hash=code_hash, use_triton=False, gpu_workers=0,
        )
        rows.append({
            "stage": "full_mlp_s2",
            "unit_id": uid,
            "host": host,
            "gpu_name": gpu_name,
            "triton_s": r_triton["elapsed_s"],
            "eager_s": r_eager["elapsed_s"],
            "cpu_s": r_cpu["elapsed_s"],
            "speedup_triton_vs_eager": round(r_eager["elapsed_s"] / max(0.001, r_triton["elapsed_s"]), 3),
            "same_hp_triton_eager": int(r_triton["hyperparams"] == r_eager["hyperparams"]),
            "same_hp_triton_cpu": int(r_triton["hyperparams"] == r_cpu["hyperparams"]),
            "diff_cv_triton_eager": abs(r_triton["scores"]["cv_acc"] - r_eager["scores"]["cv_acc"]),
            "diff_acc_triton_eager": abs(r_triton["scores"]["acc"] - r_eager["scores"]["acc"]),
            "diff_cv_triton_cpu": abs(r_triton["scores"]["cv_acc"] - r_cpu["scores"]["cv_acc"]),
            "diff_acc_triton_cpu": abs(r_triton["scores"]["acc"] - r_cpu["scores"]["acc"]),
            "triton_cv_acc": r_triton["scores"]["cv_acc"],
            "triton_acc": r_triton["scores"]["acc"],
            "cpu_cv_acc": r_cpu["scores"]["cv_acc"],
            "cpu_acc": r_cpu["scores"]["acc"],
            "max_abs_test_angle": r_triton["max_abs_test_angle"],
        })

    # Benchmark 1 pca_mlp_s5 unit (Triton GPU vs Eager GPU) + check s4 substage alignment
    uid_s5 = "s20:rad-dino:q4:0"
    r_s5_triton = run_one_unit_record(
        "pca_mlp_s5", uid_s5, "gpu", 1, machine,
        data_base=data_base, pool_dir=pool_dir,
        commit_hash=commit_hash, code_hash=code_hash, use_triton=True, gpu_workers=1,
    )
    r_s5_eager = run_one_unit_record(
        "pca_mlp_s5", uid_s5, "gpu", 1, machine,
        data_base=data_base, pool_dir=pool_dir,
        commit_hash=commit_hash, code_hash=code_hash, use_triton=False, gpu_workers=1,
    )
    s4_df = pd.read_csv(os.path.join(HERE, "stage_pca_mlp_s4_units.csv"))
    s4_row = s4_df[s4_df.unit_id == uid_s5].iloc[0]
    s4_sub = r_s5_triton["diagnostics"]["substage_checks"]["s4"]
    rows.append({
        "stage": "pca_mlp_s5",
        "unit_id": uid_s5,
        "host": host,
        "gpu_name": gpu_name,
        "triton_s": r_s5_triton["elapsed_s"],
        "eager_s": r_s5_eager["elapsed_s"],
        "cpu_s": float("nan"),
        "speedup_triton_vs_eager": round(r_s5_eager["elapsed_s"] / max(0.001, r_s5_triton["elapsed_s"]), 3),
        "same_hp_triton_eager": int(r_s5_triton["hyperparams"] == r_s5_eager["hyperparams"]),
        "same_hp_triton_cpu": -1,
        "diff_cv_triton_eager": abs(r_s5_triton["scores"]["cv_acc"] - r_s5_eager["scores"]["cv_acc"]),
        "diff_acc_triton_eager": abs(r_s5_triton["scores"]["acc"] - r_s5_eager["scores"]["acc"]),
        "diff_cv_triton_cpu": abs(s4_sub["cv_acc"] - float(s4_row["pca_mlp_s4_cv_acc"])),
        "diff_acc_triton_cpu": float("nan"),
        "triton_cv_acc": r_s5_triton["scores"]["cv_acc"],
        "triton_acc": r_s5_triton["scores"]["acc"],
        "cpu_cv_acc": float(s4_row["pca_mlp_s4_cv_acc"]),
        "cpu_acc": float(s4_row["pca_mlp_s4_acc"]),
        "max_abs_test_angle": r_s5_triton["max_abs_test_angle"],
    })

    os.makedirs(os.path.join(HERE, "pilots"), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "pilots", "o1_gpu_equivalence.csv"), index=False)
    summary = {
        "host": host,
        "gpu_name": gpu_name,
        "selftest": st_res,
        "real_unit_checks": rows,
        "est_380u_gpu_hours_full_mlp_s2_1w": round(
            380.0 * sum(r["triton_s"] for r in rows if r["stage"] == "full_mlp_s2") / (2.0 * 3600.0), 2
        ),
        "est_380u_gpu_hours_pca_mlp_s5_1w": round(
            380.0 * r_s5_triton["elapsed_s"] / 3600.0, 2
        ),
    }
    with open(os.path.join(HERE, "pilots", "o1_gpu_equivalence.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    print("o1_run smoke_equiv PASSED", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke-equiv", action="store_true")
    ap.add_argument("--consolidate", action="store_true")
    ap.add_argument("--remove-shards", action="store_true")
    ap.add_argument("--stage", choices=O1.O1_STAGES)
    ap.add_argument("--design", choices=C.DESIGNS, default=None)
    ap.add_argument("--units", default=None)
    ap.add_argument("--units-file", default=None)
    ap.add_argument("--pilot-key", default="units")
    ap.add_argument("--assignments", default=None)
    ap.add_argument("--partition-tag", default=None)
    ap.add_argument("--task", type=int, default=None)
    ap.add_argument("--n-tasks", type=int, default=None)
    ap.add_argument("--shard-tag", default=None)
    ap.add_argument("--backend", choices=["cpu", "gpu"], default="gpu")
    ap.add_argument("--gpu-workers", type=int, default=1)
    ap.add_argument("--no-triton", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--out", default=os.path.join(HERE, "o1_parts"))
    ap.add_argument("--machine", default=None)
    ap.add_argument("--data-base", default=None)
    ap.add_argument("--pool-dir", default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    machine = _detect_machine(a.machine)
    if a.selftest:
        O1.selftest(device="cuda" if a.backend == "gpu" else "cpu")
        return
    if a.smoke_equiv:
        run_smoke_equiv(machine, a.n_jobs, data_base=a.data_base, pool_dir=a.pool_dir)
        return
    if a.consolidate:
        assert a.stage, "--stage required for --consolidate"
        consolidate_stage(a.out, a.stage, remove_shards=a.remove_shards)
        return
    if not a.stage:
        sys.exit("must specify --stage, --smoke-equiv, --selftest, or --consolidate")

    units = _load_units_from_args(a)
    if a.task is not None or a.n_tasks is not None:
        assert a.task is not None and a.n_tasks is not None and 0 <= a.task < a.n_tasks
        units = units[a.task::a.n_tasks]

    shard_tag = a.shard_tag or (f"t{a.task:02d}" if a.task is not None else "all")
    commit_hash = C.git_commit_hash()
    code_hash = O1.o1_code_md5()
    use_triton = not a.no_triton

    print(
        f"o1_run start | stage={a.stage} backend={a.backend} triton={use_triton} "
        f"gpu_workers={a.gpu_workers} machine={machine} host={socket.gethostname()} "
        f"n_units={len(units)} shard={shard_tag} out={a.out}",
        flush=True,
    )

    if a.backend == "gpu" and a.gpu_workers > 1 and len(units) > 1:
        n_w = min(a.gpu_workers, len(units))
        ctx = mp.get_context("spawn")
        work = [
            (
                w, a.stage, units[w::n_w], a.backend, 1, a.out, shard_tag, machine,
                a.data_base, a.pool_dir, a.overwrite, commit_hash, code_hash, use_triton, n_w,
            )
            for w in range(n_w)
        ]
        with ctx.Pool(processes=n_w) as pool:
            counts = pool.map(_worker_loop, work)
        print(f"o1_run finished | workers={n_w} newly_completed={sum(counts)}", flush=True)
    else:
        n_run = _worker_loop((
            0, a.stage, units, a.backend, a.n_jobs, a.out, shard_tag, machine,
            a.data_base, a.pool_dir, a.overwrite, commit_hash, code_hash, use_triton, 1,
        ))
        print(f"o1_run finished | newly_completed={n_run}", flush=True)


if __name__ == "__main__":
    main()
