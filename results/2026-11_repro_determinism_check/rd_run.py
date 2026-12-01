#!/usr/bin/env python3
"""rd_run.py: Execute a single clean-export reproducibility / determinism unit.

Runs strictly against a clean git-archive export (RD_EXPORT) with pyhook/sitecustomize.py
and PYTHONPATH isolation. Asserts zero project modules were loaded from the working clone.
Writes unit aggregate outputs atomically into --out-dir and records meta_<unit_id>.json.

Strict PhysioNet DUA: aggregates and runtime metadata only. Zero per-row data printed/written.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import sys
import time
import warnings

CLONE = "/orcd/pool/005/sebasmos/code/QML-MedImage-draft"


def rp(p):
    return os.path.realpath(p)


def under(p, root):
    p_r, r_r = rp(p), rp(root)
    return p_r == r_r or p_r.startswith(r_r + os.sep)


def cpu_model():
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require_clean_export(export_root):
    """Assert that RD_EXPORT points to a non-git clean export and pyhook redirects QML-MedImage."""
    env_exp = os.environ.get("RD_EXPORT")
    assert env_exp and rp(env_exp) == rp(export_root), f"RD_EXPORT mismatch: env={env_exp} arg={export_root}"
    assert os.path.isdir(export_root), f"Missing export root: {export_root}"
    assert not os.path.exists(os.path.join(export_root, ".git")), "Clean export must not contain .git"
    hooked = rp(os.path.expanduser("~/orcd/pool/code/QML-MedImage"))
    assert hooked == rp(export_root), f"pyhook not active: ~/orcd/pool/code/QML-MedImage -> {hooked} != {rp(export_root)}"
    if export_root not in sys.path:
        sys.path.insert(0, export_root)


def verify_provenance(export_root):
    """Assert ZERO project modules (outside the harness itself) loaded from working clone outside RD_EXPORT."""
    harness_dir = os.path.join(CLONE, "results", "2026-11_repro_determinism_check")
    bad = []
    for name, mod in list(sys.modules.items()):
        if name in ("__main__", "__mp_main__"):
            continue
        mf = getattr(mod, "__file__", None)
        if not mf or not os.path.isabs(mf):
            continue
        if name == "sitecustomize" and under(mf, os.path.join(harness_dir, "pyhook")):
            continue
        if under(mf, CLONE) and not under(mf, export_root):
            bad.append((name, mf))
    assert not bad, f"Project modules loaded from working clone outside clean export: {bad[:5]}"

    if "qml_exact" in sys.modules:
        import qml_exact
        assert under(qml_exact.__file__, export_root), f"qml_exact outside export: {qml_exact.__file__}"
    if "qml_exact.data" in sys.modules:
        from qml_exact import data as qdata
        assert under(qdata.__file__, export_root), f"qml_exact.data outside export: {qdata.__file__}"
        assert under(qdata.REPO, export_root), f"qml_exact.data.REPO outside export: {qdata.REPO}"
    return True


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def execute_unit(folder, unit_id, export_root, out_dir, n_jobs):
    """Dispatch single unit execution strictly using the clean export's unmodified runner code."""
    res_dir = os.path.join(export_root, "results", folder)
    os.makedirs(out_dir, exist_ok=True)

    if folder == "2026-11_repro_20_original":
        m = re.match(r"^part_(\d{3})$", unit_id)
        assert m, f"Unrecognized repro_20_original unit_id: {unit_id}"
        tid = int(m.group(1))
        r20 = load_module("rd_r20_run", os.path.join(res_dir, "r20_run.py"))
        t0_u = time.time()
        if 0 <= tid <= 32:
            model = r20.MODELS_3[tid // 11]
            q = r20.QS_11[tid % 11]
            payload = r20.run_arm1_pca(model, q, list(range(20)), n_jobs)
        elif 33 <= tid <= 47:
            sub = tid - 33
            model = r20.MODELS_3[sub // 5]
            chunk_i = sub % 5
            seeds = list(range(4 * chunk_i, 4 * chunk_i + 4))
            payload = r20.run_arm1_full(model, seeds, n_jobs)
        elif 48 <= tid <= 71:
            sub = tid - 48
            model = r20.MODELS_4[sub // 6]
            dt = r20.DATA_TYPES[(sub % 6) // 2]
            half = sub % 2
            seeds = list(range(0, 10)) if half == 0 else list(range(10, 20))
            payload = r20.run_arm2_coreset(model, dt, seeds, r20.QS_3, n_jobs)
        else:
            payload = r20.run_arm3_forensics_and_ledger(smoke_only=False)
        payload["task_id"] = tid
        payload["elapsed_sec"] = round(time.time() - t0_u, 2)
        r20.write_json_atomic(os.path.join(out_dir, f"{unit_id}.json"), payload)
        return [f"{unit_id}.json"]

    elif folder == "2026-11_bands_disjoint_pool":
        dp = load_module("rd_dp_run", os.path.join(res_dir, "dp_run.py"))
        m_cell = re.match(r"^cell_(train_only|transductive)_(.+)_q(\d+)_k(\d+)$", unit_id)
        m_full = re.match(r"^full_(.+)_k(\d+)$", unit_id)
        if m_cell:
            prep, model, q, k = m_cell.group(1), m_cell.group(2), int(m_cell.group(3)), int(m_cell.group(4))
            dp.run_cell(model, [q], [k], [prep], n_jobs, out_dir)
            return [f"{unit_id}.csv"]
        elif m_full:
            model, k = m_full.group(1), int(m_full.group(2))
            dp.run_full(model, [k], n_jobs, out_dir)
            return [f"{unit_id}.csv"]
        else:
            raise ValueError(f"Unrecognized bands_disjoint_pool unit_id: {unit_id}")

    elif folder == "2026-11_bands_disjoint_pool_vit":
        vit = load_module("rd_vit_bands_run", os.path.join(res_dir, "vit_bands_run.py"))
        m_cell = re.match(r"^cell_(train_only|transductive)_(.+)_q(\d+)_k(\d+)$", unit_id)
        m_full = re.match(r"^full_(.+)_k(\d+)$", unit_id)
        if m_cell:
            prep, model, q, k = m_cell.group(1), m_cell.group(2), int(m_cell.group(3)), int(m_cell.group(4))
            vit.dp_run.run_cell(model, [q], [k], [prep], n_jobs, out_dir)
            return [f"{unit_id}.csv"]
        elif m_full:
            model, k = m_full.group(1), int(m_full.group(2))
            vit.dp_run.run_full(model, [k], n_jobs, out_dir)
            return [f"{unit_id}.csv"]
        else:
            raise ValueError(f"Unrecognized bands_disjoint_pool_vit unit_id: {unit_id}")

    elif folder == "2026-11_scale_disjoint_pool":
        sc = load_module("rd_scale_dp_run", os.path.join(res_dir, "scale_dp_run.py"))
        m = re.match(r"^unit_(train_only|transductive)__(.+)__q(.+)__k(\d+)$", unit_id)
        assert m, f"Unrecognized scale_disjoint_pool unit_id: {unit_id}"
        prep, model, q_s, k = m.group(1), m.group(2), m.group(3), int(m.group(4))
        q = "full" if q_s == "full" else int(q_s)
        subsets = sc.make_subsets(sc.N_POOL)
        X_pool, y_pool = sc.load_pool(model)
        sc.run_unit(prep, model, q, k, X_pool, y_pool, subsets, n_jobs, out_dir)
        return [f"{unit_id}.csv"]

    elif folder == "2026-11_larger_n_disjoint_cpu":
        lnd = load_module("rd_lnd_run", os.path.join(res_dir, "lnd_run.py"))
        u_map = {lnd.unit_stem(u): u for u in lnd.all_units()}
        assert unit_id in u_map, f"Unknown lnd unit_id: {unit_id}"
        lnd.run_unit(u_map[unit_id], out_dir, n_jobs)
        return [f"{unit_id}.json"]

    elif folder == "2026-11_finite_shot_large_q_train_only":
        fslq = load_module("rd_fslq_run", os.path.join(res_dir, "fslq_run.py"))
        fs, fsl = fslq.fs, fslq.fsl
        found = None
        for e, model in enumerate(fs.ENCODERS):
            for c in range(6, 11):
                q, bname = fsl.CELLS[c]
                for seed in range(len(fs.SEEDS)):
                    tag = f"{model}_q{q}_{fs.BETA_TAG[bname]}_s{seed}"
                    if tag == unit_id:
                        task = e * fsl.N_PER_ENC + c * len(fs.SEEDS) + seed
                        found = (task, model, q, bname, seed)
                        break
        assert found is not None, f"Unknown fslq unit_id: {unit_id}"
        task, model, q, bname, seed = found
        r_path = os.path.join(out_dir, f"R_{unit_id}.csv")
        fslq._CTX.clear()
        fslq._CTX.update(
            tag=unit_id,
            common={"model": model, "q": str(q), "beta_name": bname, "seed": int(seed)},
            dest_r=r_path,
        )
        fs.run_s(task, out_dir, n_jobs, False)
        return [f"S_{unit_id}.csv", f"K_{unit_id}.csv", f"R_{unit_id}.csv"]

    elif folder == "2026-11_finite_shot_disjoint_pool":
        fsd = load_module("rd_fsd_run", os.path.join(res_dir, "fsd_run.py"))
        fs = fsd.fs
        found = None
        for task in range(fs.N_TASKS_S):
            e, rest = divmod(task, len(fs.CELLS) * len(fs.SEEDS))
            c, seed = divmod(rest, len(fs.SEEDS))
            model = fs.ENCODERS[e]
            q, bname = fs.CELLS[c]
            tag = f"{model}_q{q}_{fs.BETA_TAG[bname]}_s{seed}"
            if tag == unit_id:
                found = (task, model, q, bname, seed)
                break
        assert found is not None, f"Unknown fsd unit_id: {unit_id}"
        task, model, q, bname, seed = found
        r_path = os.path.join(out_dir, f"R_{unit_id}.csv")
        fsd._CTX.clear()
        fsd._CTX.update(
            tag=unit_id,
            common={"model": model, "q": int(q), "beta_name": bname, "subset": int(seed)},
            dest_r=r_path,
        )
        fs.run_s(task, out_dir, n_jobs, False)
        return [f"S_{unit_id}.csv", f"K_{unit_id}.csv", f"R_{unit_id}.csv"]

    elif folder == "2026-11_finite_shot_large_q_disjoint_pool":
        fslqd = load_module("rd_fslqd_run", os.path.join(res_dir, "fslqd_run.py"))
        fs, fsl = fslqd.fs, fslqd.fsl
        found = None
        for u_idx in range(180):
            e, rem = divmod(u_idx, 90)
            ci, subset = divmod(rem, fslqd.K_SUBSETS)
            c = 6 + ci
            model = fs.ENCODERS[e]
            q, bname = fsl.CELLS[c]
            tag = f"{model}_q{q}_{fs.BETA_TAG[bname]}_s{subset}"
            if tag == unit_id:
                task = e * fsl.N_PER_ENC + c * fslqd.K_SUBSETS + subset
                found = (task, model, q, bname, subset)
                break
        assert found is not None, f"Unknown fslqd unit_id: {unit_id}"
        task, model, q, bname, subset = found
        r_path = os.path.join(out_dir, f"R_{unit_id}.csv")
        fslqd._CTX.clear()
        fslqd._CTX.update(
            tag=unit_id,
            common={"model": model, "q": str(q), "beta_name": bname, "subset": int(subset)},
            dest_r=r_path,
        )
        fs.run_s(task, out_dir, n_jobs, False)
        return [f"S_{unit_id}.csv", f"K_{unit_id}.csv", f"R_{unit_id}.csv"]

    elif folder == "2026-11_pool_coverage":
        assert unit_id == "part_full", f"Unexpected pool_coverage unit_id: {unit_id}"
        pc = load_module("rd_pc_count", os.path.join(res_dir, "pc_count.py"))
        tmp_parent = os.path.join(out_dir, f"_pc_tmp_{os.getpid()}")
        os.makedirs(os.path.join(tmp_parent, "parts"), exist_ok=True)
        pc.HERE = tmp_parent
        try:
            pc.run_counts(smoke=False, n_jobs=n_jobs)
            src = os.path.join(tmp_parent, "parts", "part_full.json")
            dst = os.path.join(out_dir, "part_full.json")
            os.replace(src, dst)
        finally:
            shutil.rmtree(tmp_parent, ignore_errors=True)
        return ["part_full.json"]

    elif folder == "2026-11_interpretability_disjoint_pool":
        idp = load_module("rd_idp_run", os.path.join(res_dir, "idp_run.py"))
        u_map = {}
        for u_list in idp.all_tasks_map().values():
            for u in u_list:
                u_map[idp.unit_stem(u)] = u
        assert unit_id in u_map, f"Unknown idp unit_id: {unit_id}"
        idp.run_unit(u_map[unit_id], out_dir, n_jobs)
        return [f"{unit_id}.json"]

    elif folder == "2026-11_bands_disjoint_pool_extra":
        m = re.match(r"^(train_only|transductive)_(.+)_q(\d+)_k(\d+)$", unit_id)
        assert m, f"Unrecognized bands_disjoint_pool_extra unit_id: {unit_id}"
        prep, model, q, k = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        if res_dir not in sys.path:
            sys.path.insert(0, res_dir)
        os.environ["PYTHONPATH"] = res_dir + os.pathsep + os.environ.get("PYTHONPATH", "")
        import extra_run as ex
        ex.run_units(model, [q], [k], [prep], n_jobs, out_dir, ex.DEFAULT_POOL_DIR, ex.resolve_pool_files(), run_bandc=False)
        return [f"unit_{unit_id}.csv", f"grid_{unit_id}.csv", f"geom_{unit_id}.csv"]

    elif folder == "2026-11_favourable_regime_disjoint_pool":
        label_to_model = {"medsiglip-448-v2": "medsiglip-448", "rad-dino": "rad-dino"}
        if res_dir not in sys.path:
            sys.path.insert(0, res_dir)
        os.environ["PYTHONPATH"] = res_dir + os.pathsep + os.environ.get("PYTHONPATH", "")
        m_t2a = re.match(r"^t2a_(train_only|transductive)_(.+)_(bsp_r2|bsp_b1)_q(\d+)_k(\d+)$", unit_id)
        m_t2b = re.match(r"^t2b_(.+)_bsp_r2_q(\d+)_k(\d+)$", unit_id)
        m_s20 = re.match(r"^s20_t2b_(.+)_bsp_r2_q(\d+)_s(\d+)$", unit_id)
        if m_t2a:
            prep, mlabel, variant, q, subset = (
                m_t2a.group(1), m_t2a.group(2), m_t2a.group(3), int(m_t2a.group(4)), int(m_t2a.group(5))
            )
            assert mlabel in label_to_model, f"Unknown fdp model label: {mlabel}"
            import fdp_run
            fdp_run.run_one(prep, label_to_model[mlabel], variant, q, subset, n_jobs, out_dir)
            return [f"{unit_id}.csv"]
        elif m_t2b:
            mlabel, q, subset = m_t2b.group(1), int(m_t2b.group(2)), int(m_t2b.group(3))
            assert mlabel in label_to_model, f"Unknown fdp model label: {mlabel}"
            import fdp_ctrl_run
            fdp_ctrl_run.run_one(label_to_model[mlabel], q, subset, n_jobs, out_dir, do_check_path=False)
            return [f"{unit_id}.csv"]
        elif m_s20:
            mlabel, q, seed = m_s20.group(1), int(m_s20.group(2)), int(m_s20.group(3))
            assert mlabel in label_to_model, f"Unknown fdp model label: {mlabel}"
            import fdp_s20_run
            fdp_s20_run.run_one_s20(label_to_model[mlabel], q, seed, n_jobs, out_dir, verify_stored=False)
            return [f"{unit_id}.csv"]
        else:
            raise ValueError(f"Unrecognized favourable_regime_disjoint_pool unit_id: {unit_id}")

    elif folder == "2026-11_pool_provenance":
        assert unit_id in ("medsiglip-v2", "rad-dino"), f"Unexpected pool_provenance unit_id: {unit_id}"
        pp = load_module("rd_pp_run", os.path.join(res_dir, "pp_run.py"))
        img_root, _, _ = pp.load_stored_extract_spec()
        paths, _, _ = pp.resolve_pool_paths(img_root)
        pp.check_pool_images(paths, out_dir)
        pp.run_one_encoder(unit_id, paths, out_dir, pp.SAMPLE_SEED, pp.N_SAMPLE, 32, is_smoke=False)
        return [f"prov_{unit_id}.json", f"prov_{unit_id}.csv", "pool_image_check.json"]

    else:
        raise ValueError(f"Unsupported folder: {folder}")


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description="Execute one clean-export reproducibility/determinism unit.")
    ap.add_argument("--folder", required=True)
    ap.add_argument("--unit-id", required=True)
    ap.add_argument("--run-label", choices=["run_a", "run_b"], required=True)
    ap.add_argument("--export-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--orig-node", default="unknown")
    ap.add_argument("--n-jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    require_clean_export(a.export_root)
    host = platform.node()
    meta_path = os.path.join(a.out_dir, f"meta_{a.unit_id}.json")

    if (not a.force) and os.path.isfile(meta_path):
        try:
            old = json.load(open(meta_path, "r", encoding="utf-8"))
            if old.get("provenance_ok") and all(
                os.path.isfile(os.path.join(a.out_dir, fn)) for fn in old.get("expected_files", [])
            ):
                print(f"SKIP completed {a.folder} {a.unit_id} ({a.run_label}) host={old.get('host')}", flush=True)
                return
        except Exception:
            pass

    # If force or incomplete (meta missing), remove ONLY exact candidate filenames for this unit_id (never substring match!)
    os.makedirs(a.out_dir, exist_ok=True)
    exact_candidates = {
        f"{a.unit_id}.csv", f"{a.unit_id}.json",
        f"S_{a.unit_id}.csv", f"K_{a.unit_id}.csv", f"R_{a.unit_id}.csv",
        f"unit_{a.unit_id}.csv", f"grid_{a.unit_id}.csv", f"geom_{a.unit_id}.csv",
        f"prov_{a.unit_id}.json", f"prov_{a.unit_id}.csv",
    }
    for fn in exact_candidates:
        fp = os.path.join(a.out_dir, fn)
        if os.path.isfile(fp):
            try:
                os.unlink(fp)
            except OSError:
                pass
    commit_file = os.path.join(os.path.dirname(a.export_root), "export_commit.txt")
    export_commit = open(commit_file, "r", encoding="utf-8").read().strip() if os.path.isfile(commit_file) else "unknown"

    print(
        f"[rd_run] START folder={a.folder} unit={a.unit_id} run={a.run_label} "
        f"host={host} orig_node={a.orig_node} export_commit={export_commit[:8]} n_jobs={a.n_jobs}",
        flush=True,
    )
    t0 = time.time()
    written_files = execute_unit(a.folder, a.unit_id, a.export_root, a.out_dir, a.n_jobs)
    elapsed = round(time.time() - t0, 3)

    # Hard provenance check before writing metadata
    prov_ok = verify_provenance(a.export_root)
    assert prov_ok

    file_md5s = {}
    for fn in written_files:
        fp = os.path.join(a.out_dir, fn)
        assert os.path.isfile(fp), f"Expected output missing after run: {fp}"
        file_md5s[fn] = md5_file(fp)

    orig_nodes = {n for n in str(a.orig_node).split("|") if n and n != "unknown"}
    meta = {
        "folder": a.folder,
        "unit_id": a.unit_id,
        "run_label": a.run_label,
        "export_commit": export_commit,
        "host": host,
        "cpu": cpu_model(),
        "orig_node": a.orig_node,
        "different_node_from_orig": bool(host not in orig_nodes) if orig_nodes else None,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "elapsed_sec": elapsed,
        "n_jobs": int(a.n_jobs),
        "python_exe": sys.executable,
        "provenance_ok": True,
        "expected_files": written_files,
        "file_md5s": file_md5s,
    }
    tmp_meta = meta_path + f".tmp{os.getpid()}"
    with open(tmp_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp_meta, meta_path)
    print(
        f"[rd_run] DONE folder={a.folder} unit={a.unit_id} run={a.run_label} "
        f"host={host} diff_node={meta['different_node_from_orig']} elapsed={elapsed}s prov=OK",
        flush=True,
    )


if __name__ == "__main__":
    main()
