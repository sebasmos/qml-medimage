#!/usr/bin/env python3
"""Conditional Step 3 DeepCore selection (Type 9 GradMatch and Type 11 Uncertainty) on extracted ELIXR-C maps.

Runs under /orcd/pool/005/sebasmos/envs/qml-embed (torch 2.6.0+cu124 + upstream PatrickZH/DeepCore 74ec709).
Hard programmatic gate: refuses to run production selections unless parts/verify_summary.json has gate_status == VERIFIED.

Strict PhysioNet DUA compliance:
- Selected index arrays remain strictly in untracked work/elixr_maps/selections/.
- ZERO subject_id, study_id, dicom_id, embeddings, or per-row values printed or written to parts/ or smoke/.
"""
import argparse
import glob
import itertools
import json
import os
import sys
import time
import types
from datetime import datetime, timezone

import numpy as np
import torch
from scipy.stats import hypergeom

REPO = "/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(REPO, "work", "elixr_maps")
REF_DIR = os.path.join(WORK, "ref_clip_biomed")
SEL_DIR = os.path.join(WORK, "selections")
DEEPCORE_SRC = "/orcd/pool/005/sebasmos/envs/s6_src/DeepCore"

sys.path.insert(0, DEEPCORE_SRC)
import deepcore.methods as methods  # noqa: E402

# Exact compatibility mapping for PyTorch 2.6 (matching results/2026-11_method_larger_n/S6/s6_select.py)
torch.lstsq = lambda B, A: (torch.linalg.lstsq(A, B).solution, None)

METHOD_TO_TYPE = {"GradMatch": 9, "Uncertainty": 11}
FLAT_DIM = 8 * 8 * 1376


def atomic_write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


class ArrayDS(torch.utils.data.Dataset):
    """Exact in-memory stand-in for H5FolderDataset Subset (original_code/deepcore/elixir.py)."""

    def __init__(self, X_tensor, y_arr):
        self.X = X_tensor
        self.targets = np.asarray(y_arr, dtype=np.int64)
        self.classes = ["False", "True"]
        self.imgs = [(str(i), int(t)) for i, t in enumerate(self.targets)]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return self.X[i], torch.tensor(self.targets[i], dtype=torch.long)


def make_args(n_feat, device, selection_epochs=10, batch=128):
    return types.SimpleNamespace(
        model="MLP",
        num_classes=2,
        channel=1,
        im_size=(1, int(n_feat)),
        class_names=["False", "True"],
        device=device,
        gpu=None,
        workers=0,
        print_freq=10**9,
        selection_epochs=int(selection_epochs),
        selection_batch=int(batch),
        selection_optimizer="SGD",
        selection_lr=0.1,
        selection_momentum=0.9,
        selection_weight_decay=5e-4,
        selection_nesterov=True,
        selection_test_interval=1,
        selection_test_fraction=1.0,
        balance=True,
        uncertainty="Entropy",
        submodular="GraphCut",
        submodular_greedy="LazyGreedy",
        batch=int(batch),
        lr=0.01,
        optimizer="SGD",
        dataset="ELIXIR",
        label="has_pathology",
    )


def run_deepcore_method(method, ds, fraction, seed, device, selection_epochs=10, batch=128):
    torch.manual_seed(int(seed))
    args = make_args(ds.X.shape[1], device=device, selection_epochs=selection_epochs, batch=batch)
    kw = dict(
        epochs=args.selection_epochs,
        selection_method=args.uncertainty,
        balance=args.balance,
        greedy=args.submodular_greedy,
        function=args.submodular,
    )
    res = methods.__dict__[method](ds, args, float(fraction), int(seed), **kw).select()
    return np.asarray(res["indices"], dtype=np.int64)


def assert_verified_gate():
    vpath = os.path.join(HERE, "parts", "verify_summary.json")
    if not os.path.exists(vpath):
        raise RuntimeError("Missing parts/verify_summary.json: Step 2 verification must run first.")
    v = json.load(open(vpath))
    if v.get("gate_status") != "VERIFIED":
        raise RuntimeError(
            f"Pre-registered Step 2 verification gate did NOT pass (gate_status={v.get('gate_status')}). "
            "Step 3 DeepCore selection is blocked by RUNBOOK."
        )
    return v


def load_stored_id_sets():
    out = {}
    for method, typ in METHOD_TO_TYPE.items():
        for s in range(20):
            f = glob.glob(
                os.path.join(
                    REF_DIR, f"coreset-ids/seed_{s}/coreset-has_pathology-{typ}-*-seed_{s}.txt"
                )
            )[0]
            out[(method, s)] = set(l.strip() for l in open(f) if l.strip())
    return out


def hypergeom_two_sided_p(k, M, n, N):
    """Exact two-sided hypergeometric p-value (sum of probabilities <= P(X=k))."""
    rv = hypergeom(M, n, N)
    p_obs = rv.pmf(k)
    lo = max(0, n + N - M)
    hi = min(n, N)
    ks = np.arange(lo, hi + 1)
    pmfs = rv.pmf(ks)
    p_two = float(pmfs[pmfs <= p_obs + 1e-15].sum())
    p_upper = float(rv.sf(k - 1))
    return min(1.0, p_upper), min(1.0, p_two)


def run_smoke():
    """Synthetic MLP(1, 2, (1, 88064)) dry-run for DeepCore Uncertainty & GradMatch (zero MIMIC data)."""
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(123)
    n_syn = 256
    X_syn = torch.from_numpy(rng.standard_normal((n_syn, FLAT_DIM)).astype(np.float32))
    y_syn = (rng.random(n_syn) > 0.5).astype(np.int64)
    ds = ArrayDS(X_syn, y_syn)

    res = {}
    for m in ("Uncertainty", "GradMatch"):
        tm = time.time()
        ix = run_deepcore_method(m, ds, fraction=0.08, seed=0, device=device, selection_epochs=1, batch=64)
        assert len(ix) > 0 and len(set(ix.tolist())) == len(ix)
        res[m] = {"n_selected": int(len(ix)), "sec": round(time.time() - tm, 2)}

    out = {
        "mode": "smoke_deepcore",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "torch_version": torch.__version__,
        "n_synthetic": n_syn,
        "n_features": FLAT_DIM,
        "methods": res,
        "total_sec": round(time.time() - t0, 2),
        "pass": True,
    }
    atomic_write_json(os.path.join(HERE, "smoke", "smoke_deepcore.json"), out)
    print(json.dumps(out, indent=2), flush=True)


def run_selection(arm, method, seeds, fraction):
    assert_verified_gate()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        print("[warn] CUDA unavailable; running DeepCore on CPU", flush=True)

    idx_path = os.path.join(WORK, "pool_v_index.npz")
    npy_path = os.path.join(WORK, "pool_v_elixr_c.npy")
    if not os.path.exists(idx_path) or not os.path.exists(npy_path):
        raise RuntimeError(f"Missing assembled Pool V ELIXR-C files: {idx_path} / {npy_path}")

    meta = np.load(idx_path)
    dids = meta["dicom_id"].astype(str)
    y_ins = meta["y_ins"].astype(np.int64)
    y_path = meta["y_path"].astype(np.int64)
    n_pool = len(dids)
    assert list(dids) == sorted(dids.tolist()), "Pool V dicom_id must be sorted lexicographically"
    did_to_pos = {d: i for i, d in enumerate(dids)}

    stored_ids = load_stored_id_sets()
    stored_pos = {
        (m, s): set(did_to_pos[d] for d in ids if d in did_to_pos)
        for (m, s), ids in stored_ids.items()
    }
    stored_raw_n = {k: len(v) for k, v in stored_ids.items()}

    pool_mm = np.load(npy_path, mmap_mode="r")
    assert pool_mm.shape == (n_pool, FLAT_DIM)

    os.makedirs(SEL_DIR, exist_ok=True)

    # Check which seeds still need work
    todo = []
    for s in seeds:
        p_json = os.path.join(HERE, "parts", f"dc_{arm}_{method}_s{s:02d}.json")
        p_sel = os.path.join(SEL_DIR, f"{arm}_{method}_s{s:02d}.npy")
        if os.path.exists(p_json) and os.path.exists(p_sel):
            print(f"[deepcore] skip existing {arm} {method} seed={s}", flush=True)
        else:
            todo.append(s)
    if not todo:
        print(f"[deepcore] all requested seeds complete for {arm} {method}", flush=True)
        return

    cached_split_tr = None
    cached_X_tr = None
    cached_ds = None
    if arm == "fixed_split_42":
        np.random.seed(42)
        perm = np.arange(n_pool)
        np.random.shuffle(perm)
        cached_split_tr = perm[: int(n_pool * 0.8)]
        print(f"[deepcore] loading fixed_split_42 train tensor ({len(cached_split_tr)} x {FLAT_DIM})...", flush=True)
        X_np = np.empty((len(cached_split_tr), FLAT_DIM), dtype=np.float32)
        for off in range(0, len(cached_split_tr), 1024):
            X_np[off : off + 1024] = pool_mm[cached_split_tr[off : off + 1024]]
        cached_X_tr = torch.from_numpy(X_np)
        cached_ds = ArrayDS(cached_X_tr, y_path[cached_split_tr])

    for s in todo:
        t0 = time.time()
        if arm == "fixed_split_42":
            tr = cached_split_tr
            ds = cached_ds
        elif arm == "per_seed_split":
            np.random.seed(int(s))
            perm = np.arange(n_pool)
            np.random.shuffle(perm)
            tr = perm[: int(n_pool * 0.8)]
            X_np = np.empty((len(tr), FLAT_DIM), dtype=np.float32)
            for off in range(0, len(tr), 1024):
                X_np[off : off + 1024] = pool_mm[tr[off : off + 1024]]
            ds = ArrayDS(torch.from_numpy(X_np), y_path[tr])
        else:
            raise ValueError(f"Unknown arm: {arm}")

        ix_local = run_deepcore_method(method, ds, fraction=fraction, seed=s, device=device)
        sel_global = tr[ix_local]
        assert len(set(sel_global.tolist())) == len(sel_global), "Duplicate selected indices"

        sel_path = os.path.join(SEL_DIR, f"{arm}_{method}_s{s:02d}.npy")
        tmp_sel = f"{sel_path}.tmp.{os.getpid()}.npy"
        np.save(tmp_sel, sel_global)
        os.replace(tmp_sel, sel_path)

        tr_set = set(tr.tolist())
        g_set = set(sel_global.tolist())
        a_same_in_pool = stored_pos[(method, s)]
        a_same_raw_n = stored_raw_n[(method, s)]
        a_same_in_tr = a_same_in_pool & tr_set

        k_same = len(g_set & a_same_in_pool)
        n_sel = len(g_set)
        n_tr = len(tr_set)
        n_a_tr = len(a_same_in_tr)

        ov_over_stored = k_same / a_same_raw_n
        chance_over_stored = (n_a_tr / a_same_raw_n) * (n_sel / n_tr)
        ov_in_split = k_same / n_a_tr if n_a_tr > 0 else float("nan")
        chance_in_split = n_sel / n_tr
        ratio_to_chance = ov_in_split / chance_in_split if chance_in_split > 0 else float("nan")

        jacc_overall = k_same / (n_sel + a_same_raw_n - k_same)
        jacc_in_split = k_same / (n_sel + n_a_tr - k_same) if (n_sel + n_a_tr - k_same) > 0 else float("nan")
        p_upper, p_two = hypergeom_two_sided_p(k_same, n_tr, n_a_tr, n_sel)

        # Off-diagonal overlap against the 19 other stored seeds of the same method
        other_ov_stored = []
        other_ov_in_split = []
        for s2 in range(20):
            if s2 == s:
                continue
            a2_pool = stored_pos[(method, s2)]
            a2_tr = a2_pool & tr_set
            k2 = len(g_set & a2_pool)
            other_ov_stored.append(k2 / stored_raw_n[(method, s2)])
            other_ov_in_split.append(k2 / len(a2_tr) if len(a2_tr) > 0 else float("nan"))

        stored_idx_arr = np.fromiter(a_same_in_pool, dtype=np.int64)
        out = {
            "arm": arm,
            "method": method,
            "type_id": int(METHOD_TO_TYPE[method]),
            "seed": int(s),
            "fraction": float(fraction),
            "device": device,
            "n_pool": int(n_pool),
            "n_train_split": int(n_tr),
            "n_selected": int(n_sel),
            "n_stored_seed_raw": int(a_same_raw_n),
            "n_stored_seed_in_pool": int(len(a_same_in_pool)),
            "n_stored_seed_in_train_split": int(n_a_tr),
            "share_stored_in_train_split": float(n_a_tr / a_same_raw_n),
            "n_overlap_same_seed": int(k_same),
            "overlap_same_seed_over_stored": float(ov_over_stored),
            "chance_overlap_over_stored": float(chance_over_stored),
            "overlap_same_seed_in_split": float(ov_in_split),
            "chance_overlap_in_split": float(chance_in_split),
            "ratio_to_chance": float(ratio_to_chance),
            "jaccard_same_seed_overall": float(jacc_overall),
            "jaccard_same_seed_in_split": float(jacc_in_split),
            "hypergeom_p_upper": float(p_upper),
            "hypergeom_p_two_sided": float(p_two),
            "mean_other_seed_overlap_over_stored": float(np.mean(other_ov_stored)),
            "mean_other_seed_overlap_in_split": float(np.mean(other_ov_in_split)),
            "same_minus_other_overlap_over_stored": float(ov_over_stored - np.mean(other_ov_stored)),
            "same_minus_other_overlap_in_split": float(ov_in_split - np.mean(other_ov_in_split)),
            "selected_private_rate": float(y_ins[sel_global].mean()),
            "selected_has_pathology_rate": float(y_path[sel_global].mean()),
            "stored_private_rate": float(y_ins[stored_idx_arr].mean()),
            "stored_has_pathology_rate": float(y_path[stored_idx_arr].mean()),
            "pool_private_rate": float(y_ins.mean()),
            "pool_has_pathology_rate": float(y_path.mean()),
            "wall_sec": round(time.time() - t0, 2),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        part_path = os.path.join(HERE, "parts", f"dc_{arm}_{method}_s{s:02d}.json")
        atomic_write_json(part_path, out)
        print(
            f"[deepcore] done arm={arm} method={method} seed={s} n_sel={n_sel} "
            f"k_same={k_same} ov_in_split={ov_in_split:.4f} chance={chance_in_split:.4f} "
            f"p_up={p_upper:.4g} sec={out['wall_sec']}",
            flush=True,
        )
        if arm == "per_seed_split":
            del ds, X_np


def run_pairwise(arm):
    assert_verified_gate()
    stored_ids = load_stored_id_sets()
    meta = np.load(os.path.join(WORK, "pool_v_index.npz"))
    dids = meta["dicom_id"].astype(str)
    did_to_pos = {d: i for i, d in enumerate(dids)}

    new_sets = {}
    for method in ("GradMatch", "Uncertainty"):
        for s in range(20):
            p_sel = os.path.join(SEL_DIR, f"{arm}_{method}_s{s:02d}.npy")
            if not os.path.exists(p_sel):
                raise RuntimeError(f"Missing selection array: {p_sel}")
            new_sets[(method, s)] = set(np.load(p_sel).tolist())

    out = {"arm": arm, "timestamp_utc": datetime.now(timezone.utc).isoformat(), "methods": {}}
    for method in ("GradMatch", "Uncertainty"):
        j_new = []
        ov_new = []
        j_sto = []
        ov_sto = []
        for a, b in itertools.combinations(range(20), 2):
            sa, sb = new_sets[(method, a)], new_sets[(method, b)]
            j_new.append(len(sa & sb) / len(sa | sb))
            ov_new.append(len(sa & sb) / len(sa))
            ta, tb = stored_ids[(method, a)], stored_ids[(method, b)]
            j_sto.append(len(ta & tb) / len(ta | tb))
            ov_sto.append(len(ta & tb) / len(ta))
        u_new = set().union(*[new_sets[(method, s)] for s in range(20)])
        u_sto = set().union(*[stored_ids[(method, s)] for s in range(20)])
        out["methods"][method] = {
            "new_pairwise_jaccard_mean": float(np.mean(j_new)),
            "new_pairwise_jaccard_sd": float(np.std(j_new, ddof=1)),
            "new_pairwise_overlap_mean": float(np.mean(ov_new)),
            "new_union_20_seeds_n": int(len(u_new)),
            "stored_pairwise_jaccard_mean": float(np.mean(j_sto)),
            "stored_pairwise_jaccard_sd": float(np.std(j_sto, ddof=1)),
            "stored_pairwise_overlap_mean": float(np.mean(ov_sto)),
            "stored_union_20_seeds_n": int(len(u_sto)),
        }

    # Cross-method same-seed overlap (Type 9 vs Type 11)
    cross_new = [
        len(new_sets[("GradMatch", s)] & new_sets[("Uncertainty", s)]) / len(new_sets[("GradMatch", s)])
        for s in range(20)
    ]
    cross_sto = [
        len(stored_ids[("GradMatch", s)] & stored_ids[("Uncertainty", s)]) / len(stored_ids[("GradMatch", s)])
        for s in range(20)
    ]
    u911_new = set().union(*new_sets.values())
    u911_sto = set().union(*stored_ids.values())
    u911_sto_in_pool = set(did_to_pos[d] for d in u911_sto if d in did_to_pos)
    out["cross_method_same_seed_overlap_new_mean"] = float(np.mean(cross_new))
    out["cross_method_same_seed_overlap_stored_mean"] = float(np.mean(cross_sto))
    out["union_both_methods_20_seeds_new_n"] = int(len(u911_new))
    out["union_both_methods_20_seeds_stored_raw_n"] = int(len(u911_sto))
    out["union_both_methods_20_seeds_stored_in_pool_n"] = int(len(u911_sto_in_pool))

    part_path = os.path.join(HERE, "parts", f"dc_{arm}_pairwise.json")
    atomic_write_json(part_path, out)
    print(json.dumps(out, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pairwise", action="store_true")
    ap.add_argument("--arm", choices=["fixed_split_42", "per_seed_split"], default="fixed_split_42")
    ap.add_argument("--method", choices=["GradMatch", "Uncertainty"], default="GradMatch")
    ap.add_argument("--seeds", type=str, default="0,1,2,3,4")
    ap.add_argument("--fraction", type=float, default=0.08)
    args = ap.parse_args()

    if args.smoke:
        run_smoke()
    elif args.pairwise:
        run_pairwise(args.arm)
    else:
        seed_list = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        run_selection(args.arm, args.method, seed_list, args.fraction)


if __name__ == "__main__":
    main()
