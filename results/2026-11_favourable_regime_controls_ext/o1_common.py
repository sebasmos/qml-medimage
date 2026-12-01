#!/usr/bin/env python3
"""o1_common.py: Part 5 O1 widening stage grids and Triton-fused FP64 GPU engine
for results/2026-11_favourable_regime_controls_ext/.

Imports ext_common.py read-only without modifying any Phase 2 file.
Implements:
  - full_mlp_s2 (cumulative stages 0..2 on full embeddings, 1,392 pts / 250 trajectories)
  - pca_mlp_s5  (cumulative stages 0..5 on PCA features, 3,852 pts / 590 trajectories)
  - Conditional full_mlp_s3 and pca_mlp_s6 (loaded from o1_stage_grids.json if triggered)

Exact IEEE-754 float64 math matching sklearn 1.6.1 SnapMLP / OversampleMLP and ext_common.py:
  - Batched per-(net, fold) FP64 forward/backward with Triton-fused FP64 Adam update
    (falls back cleanly to eager PyTorch if Triton is unavailable).
  - Pre-generated 128-epoch CPU shuffle blocks transferring identical sklearn rng permutations.
  - Zero per-row identifiers, embeddings, labels, kernels, or predictions written or printed.
"""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.utils import gen_batches, shuffle

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ext_common as C  # noqa: E402

G = C.G
O1_GRIDS_PATH = os.path.join(HERE, "o1_stage_grids.json")
O1_STAGES = ["full_mlp_s2", "pca_mlp_s5", "full_mlp_s3", "pca_mlp_s6"]
O1_STAGE_META = {
    "full_mlp_s2": {"kind": "mlp", "fs": "full", "max_stage": 2, "gpu_capable": True},
    "pca_mlp_s5":  {"kind": "mlp", "fs": "pca",  "max_stage": 5, "gpu_capable": True},
    "full_mlp_s3": {"kind": "mlp", "fs": "full", "max_stage": 3, "gpu_capable": True},
    "pca_mlp_s6":  {"kind": "mlp", "fs": "pca",  "max_stage": 6, "gpu_capable": True},
}


def load_o1_stage_grids():
    with open(O1_GRIDS_PATH, "r", encoding="utf-8") as fh:
        raw = json.load(fh)["o1_stages"]
    grids = {k: dict(v) for k, v in C.STAGE_GRIDS.items()}
    # Ensure stage keys 2, 3, 5, 6 exist cleanly without mutating C.STAGE_GRIDS
    if raw["full_mlp_s2"].get("lists") is not None:
        grids["2"]["full"] = raw["full_mlp_s2"]["lists"]
    if raw["full_mlp_s3"].get("lists") is not None:
        grids["3"]["full"] = raw["full_mlp_s3"]["lists"]
    if raw["pca_mlp_s5"].get("lists") is not None:
        grids["5"] = {"pca": raw["pca_mlp_s5"]["lists"], "full": None}
    if raw["pca_mlp_s6"].get("lists") is not None:
        grids["6"] = {"pca": raw["pca_mlp_s6"]["lists"], "full": None}
    return grids


def build_o1_mlp_plan(fs, max_stage):
    grids = load_o1_stage_grids()
    traj_variants = {}
    point_meta = {}
    stages_run = list(range(max_stage + 1))
    for k in stages_run:
        lists = grids.get(str(k), {}).get(fs)
        assert lists is not None, f"stage {k} has no grid for {fs} in o1_stage_grids.json"
        pats = G.values("pat", *lists["pat"])
        for order_i, p in enumerate(G.points(lists)):
            kk = G.key(*p)
            if kk not in point_meta:
                point_meta[kk] = (k, order_i, float(p[0]), p[1], float(p[2]), int(p[3]), int(G.cap_of(*p)))
        for t in G.trajectories(lists):
            s = traj_variants.setdefault(t, set())
            for pat in pats:
                s.add((int(pat), int(G.cap_of(*t, pat))))
    traj_variants = {t: sorted(vs) for t, vs in traj_variants.items()}
    return traj_variants, point_meta, stages_run, grids


def o1_code_md5():
    h = hashlib.md5()
    h.update(C.code_md5().encode("utf-8"))
    for fname in ("o1_common.py", "o1_run.py", "o1_stage_grids.json"):
        fp = os.path.join(HERE, fname)
        if os.path.exists(fp):
            with open(fp, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()


# ----------------------------------------------------------------------------- Triton FP64 fused Adam
_TRITON_OK = False
try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def _fused_adam_w_kernel(
        W_ptr, m_ptr, v_ptr, g_ptr, alphas_ptr, lrs_ptr, sc_ptr,
        total, S,
        BLOCK_SIZE: tl.constexpr,
    ):
        inv_bs = tl.load(sc_ptr + 0)
        lr_scale = tl.load(sc_ptr + 1)
        beta1 = tl.load(sc_ptr + 2)
        beta2 = tl.load(sc_ptr + 3)
        one_m_b1 = tl.load(sc_ptr + 4)
        one_m_b2 = tl.load(sc_ptr + 5)
        eps = tl.load(sc_ptr + 6)
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        b = offs // S
        w = tl.load(W_ptr + offs, mask=mask, other=0.0)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        alpha = tl.load(alphas_ptr + b, mask=mask, other=0.0)
        lr = tl.load(lrs_ptr + b, mask=mask, other=0.0)
        g = (g + alpha * w) * inv_bs
        m = beta1 * m + one_m_b1 * g
        v = beta2 * v + one_m_b2 * (g * g)
        step = lr * lr_scale
        denom = libdevice.sqrt_rn(v) + eps
        w = w + libdevice.div_rn(-step * m, denom)
        tl.store(W_ptr + offs, w, mask=mask)
        tl.store(m_ptr + offs, m, mask=mask)
        tl.store(v_ptr + offs, v, mask=mask)

    @triton.jit
    def _fused_adam_b_kernel(
        b_ptr, m_ptr, v_ptr, g_ptr, lrs_ptr, sc_ptr,
        total, S,
        BLOCK_SIZE: tl.constexpr,
    ):
        lr_scale = tl.load(sc_ptr + 1)
        beta1 = tl.load(sc_ptr + 2)
        beta2 = tl.load(sc_ptr + 3)
        one_m_b1 = tl.load(sc_ptr + 4)
        one_m_b2 = tl.load(sc_ptr + 5)
        eps = tl.load(sc_ptr + 6)
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        row = offs // S
        bv = tl.load(b_ptr + offs, mask=mask, other=0.0)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        lr = tl.load(lrs_ptr + row, mask=mask, other=0.0)
        m = beta1 * m + one_m_b1 * g
        v = beta2 * v + one_m_b2 * (g * g)
        step = lr * lr_scale
        denom = libdevice.sqrt_rn(v) + eps
        bv = bv + libdevice.div_rn(-step * m, denom)
        tl.store(b_ptr + offs, bv, mask=mask)
        tl.store(m_ptr + offs, m, mask=mask)
        tl.store(v_ptr + offs, v, mask=mask)

    _TRITON_OK = True
except Exception:
    _TRITON_OK = False


def _o1_gpu_forward_batch(X_2d, Ws, bs):
    import torch
    a = torch.matmul(X_2d, Ws[0]) + bs[0].unsqueeze(1)
    acts = [X_2d]
    n_layers = len(Ws)
    for l in range(n_layers - 1):
        a = torch.relu(a)
        acts.append(a)
        a = torch.bmm(a, Ws[l + 1]) + bs[l + 1].unsqueeze(1)
    a = torch.sigmoid(a)
    acts.append(a)
    return acts


def _o1_gpu_eval_probs(X_2d, Ws, bs):
    import torch
    a = torch.matmul(X_2d, Ws[0]) + bs[0].unsqueeze(1)
    n_layers = len(Ws)
    for l in range(n_layers - 1):
        a = torch.relu(a)
        a = torch.bmm(a, Ws[l + 1]) + bs[l + 1].unsqueeze(1)
    return torch.sigmoid(a).squeeze(-1)


def o1_gpu_fit_group_fold(
    X_tr_fold, y_tr_fold, X_eval, y_eval, net, traj_items, seed,
    device="cuda", return_best_weights=False, use_triton=True,
):
    """Exact IEEE-754 float64 GPU training matching ext_common._gpu_fit_group_fold
    and sklearn 1.6.1 SnapMLP, accelerated with Triton-fused FP64 Adam and
    block-prefetched CPU shuffle permutations."""
    import torch

    t0 = time.time()
    X_in_np, X_val_np, y_in_np, y_val_np, coefs_init, intercepts_init, rng = C._sklearn_init_and_split(
        X_tr_fold, y_tr_fold, net, seed
    )
    n_samples = X_in_np.shape[0]
    batch_size = min(200, n_samples)
    batch_slices = list(gen_batches(n_samples, batch_size))
    B_orig = len(traj_items)
    n_layers = len(coefs_init)

    dev = torch.device(device)
    do_triton = bool(use_triton and _TRITON_OK and dev.type == "cuda")

    with torch.no_grad():
        X_in = torch.as_tensor(X_in_np, dtype=torch.float64, device=dev)
        y_in = torch.as_tensor(y_in_np, dtype=torch.float64, device=dev)
        X_val = torch.as_tensor(X_val_np, dtype=torch.float64, device=dev)
        y_val = torch.as_tensor(y_val_np, dtype=torch.int64, device=dev)
        X_ev = torch.as_tensor(np.asarray(X_eval, dtype=np.float64), dtype=torch.float64, device=dev)

        Ws = [torch.as_tensor(w, dtype=torch.float64, device=dev).unsqueeze(0).expand(B_orig, -1, -1).contiguous() for w in coefs_init]
        bs = [torch.as_tensor(b, dtype=torch.float64, device=dev).unsqueeze(0).expand(B_orig, -1).contiguous() for b in intercepts_init]
        best_Ws = [w.clone() for w in Ws]
        best_bs = [b.clone() for b in bs]
        ms_W = [torch.zeros_like(w) for w in Ws]
        vs_W = [torch.zeros_like(w) for w in Ws]
        ms_b = [torch.zeros_like(b) for b in bs]
        vs_b = [torch.zeros_like(b) for b in bs]

        alphas = torch.tensor([float(it[0]) for it in traj_items], dtype=torch.float64, device=dev).contiguous()
        lrs = torch.tensor([float(it[1]) for it in traj_items], dtype=torch.float64, device=dev).contiguous()
        max_pats = [max(v[0] for v in it[2]) for it in traj_items]
        max_caps = [max(v[1] for v in it[2]) for it in traj_items]
        global_max_iter = max(max_caps)

        best_val = [-math.inf] * B_orig
        no_improv = [0] * B_orig
        snaps = [{} for _ in range(B_orig)]
        best_weights_out = [None] * B_orig if return_best_weights else None

        active = list(range(B_orig))
        sample_idx = np.arange(n_samples, dtype=np.int64)
        adam_t = 0
        beta1, beta2, eps, tol = 0.9, 0.999, 1e-8, 1e-4
        one_m_b1, one_m_b2 = 1.0 - beta1, 1.0 - beta2
        shuf_block = 128
        shuf_t = None

        def _eval_single(local_i):
            a = X_ev @ best_Ws[0][local_i] + best_bs[0][local_i]
            for l in range(n_layers - 1):
                a = torch.relu(a)
                a = a @ best_Ws[l + 1][local_i] + best_bs[l + 1][local_i]
            return torch.sigmoid(a).squeeze(-1)

        for it in range(global_max_iter):
            if not active:
                break
            mod_i = it % shuf_block
            if mod_i == 0:
                rem = min(shuf_block, global_max_iter - it)
                buf = np.empty((rem, n_samples), dtype=np.int64)
                for j in range(rem):
                    sample_idx = shuffle(sample_idx, random_state=rng)
                    buf[j] = sample_idx
                shuf_t = torch.as_tensor(buf, dtype=torch.long, device=dev)

            idx_t = shuf_t[mod_i]
            X_shuf = X_in.index_select(0, idx_t)
            y_shuf = y_in.index_select(0, idx_t)

            if not do_triton:
                alphas_3d = alphas.view(-1, 1, 1)
                lrs_3d = lrs.view(-1, 1, 1)
                lrs_2d = lrs.view(-1, 1)

            if do_triton:
                n_b = len(batch_slices)
                sc_np = np.empty((n_b, 7), dtype=np.float64)
                for bi, sl in enumerate(batch_slices):
                    b_n = sl.stop - sl.start
                    at = adam_t + bi + 1
                    sc_np[bi, 0] = 1.0 / float(b_n)
                    sc_np[bi, 1] = math.sqrt(1.0 - beta2 ** at) / (1.0 - beta1 ** at)
                    sc_np[bi, 2] = beta1
                    sc_np[bi, 3] = beta2
                    sc_np[bi, 4] = one_m_b1
                    sc_np[bi, 5] = one_m_b2
                    sc_np[bi, 6] = eps
                sc_epoch = torch.as_tensor(sc_np, dtype=torch.float64, device=dev)

            for bi, sl in enumerate(batch_slices):
                Xb = X_shuf[sl]
                yb = y_shuf[sl]
                inv_bs = 1.0 / float(Xb.shape[0])

                acts = _o1_gpu_forward_batch(Xb, Ws, bs)
                delta = acts[-1] - yb.unsqueeze(0)

                adam_t += 1
                lr_scale = math.sqrt(1.0 - beta2 ** adam_t) / (1.0 - beta1 ** adam_t)
                if not do_triton:
                    step_3d = lrs_3d * lr_scale
                    step_2d = lrs_2d * lr_scale
                else:
                    sc_row = sc_epoch[bi]

                for l in range(n_layers - 1, -1, -1):
                    if l == 0:
                        gW = torch.matmul(Xb.transpose(0, 1), delta)
                    else:
                        gW = torch.bmm(acts[l].transpose(1, 2), delta)
                    gb = delta.mean(dim=1)

                    if l > 0:
                        delta_prev = torch.bmm(delta, Ws[l].transpose(1, 2))
                        delta_prev.masked_fill_(acts[l] == 0.0, 0.0)
                        delta = delta_prev

                    if do_triton:
                        if not gW.is_contiguous():
                            gW = gW.contiguous()
                        if not gb.is_contiguous():
                            gb = gb.contiguous()
                        total_w = Ws[l].numel()
                        S_w = Ws[l].shape[1] * Ws[l].shape[2]
                        grid_w = (triton.cdiv(total_w, 1024),)
                        _fused_adam_w_kernel[grid_w](
                            Ws[l], ms_W[l], vs_W[l], gW, alphas, lrs, sc_row,
                            total_w, S_w,
                            BLOCK_SIZE=1024,
                        )
                        total_b = bs[l].numel()
                        S_b = bs[l].shape[1]
                        grid_b = (triton.cdiv(total_b, 256),)
                        _fused_adam_b_kernel[grid_b](
                            bs[l], ms_b[l], vs_b[l], gb, lrs, sc_row,
                            total_b, S_b,
                            BLOCK_SIZE=256,
                        )
                    else:
                        gW = (gW + alphas_3d * Ws[l]) * inv_bs
                        ms_W[l].mul_(beta1).add_(gW, alpha=one_m_b1)
                        vs_W[l].mul_(beta2).addcmul_(gW, gW, value=one_m_b2)
                        Ws[l].add_((-step_3d * ms_W[l]) / (torch.sqrt(vs_W[l]) + eps))

                        ms_b[l].mul_(beta1).add_(gb, alpha=one_m_b1)
                        vs_b[l].mul_(beta2).addcmul_(gb, gb, value=one_m_b2)
                        bs[l].add_((-step_2d * ms_b[l]) / (torch.sqrt(vs_b[l]) + eps))

            n_iter = it + 1
            val_probs = _o1_gpu_eval_probs(X_val, Ws, bs)
            val_preds = (val_probs > 0.5).to(torch.int64)
            val_accs = (val_preds == y_val.unsqueeze(0)).to(torch.float64).mean(dim=1).cpu().tolist()

            improved_locals = []
            still_local = []
            for loc_i, orig_i in enumerate(active):
                vs_cur = val_accs[loc_i]
                if vs_cur < best_val[orig_i] + tol:
                    no_improv[orig_i] += 1
                else:
                    no_improv[orig_i] = 0
                if vs_cur > best_val[orig_i]:
                    best_val[orig_i] = vs_cur
                    improved_locals.append(loc_i)

            if improved_locals:
                imp_idx = torch.tensor(improved_locals, dtype=torch.long, device=dev)
                for l in range(n_layers):
                    best_Ws[l].index_copy_(0, imp_idx, Ws[l].index_select(0, imp_idx))
                    best_bs[l].index_copy_(0, imp_idx, bs[l].index_select(0, imp_idx))

            for loc_i, orig_i in enumerate(active):
                variants = traj_items[orig_i][2]
                ni = no_improv[orig_i]
                for v in variants:
                    if v not in snaps[orig_i] and (ni > v[0] or n_iter >= v[1]):
                        is_fin = all(
                            bool(torch.isfinite(best_Ws[l][loc_i]).all().item())
                            and bool(torch.isfinite(best_bs[l][loc_i]).all().item())
                            for l in range(n_layers)
                        )
                        at_cap = int(ni <= v[0])
                        if not is_fin:
                            snaps[orig_i][v] = (
                                (float("nan"), 0, 0) if y_eval is not None else (np.full(len(X_eval), np.nan), 0, 0)
                            )
                        else:
                            probs_ev = _eval_single(loc_i).cpu().numpy()
                            if y_eval is not None:
                                ev_acc = float(accuracy_score(y_eval, (probs_ev > 0.5).astype(int)))
                                snaps[orig_i][v] = (ev_acc, int(n_iter), at_cap)
                            else:
                                snaps[orig_i][v] = (probs_ev, int(n_iter), at_cap)
                        if return_best_weights and v == variants[-1]:
                            best_weights_out[orig_i] = (
                                [best_Ws[l][loc_i].cpu().numpy().copy() for l in range(n_layers)],
                                [best_bs[l][loc_i].cpu().numpy().copy() for l in range(n_layers)],
                            )
                if not (ni > max_pats[orig_i] or n_iter >= max_caps[orig_i]):
                    still_local.append(loc_i)

            if len(still_local) < len(active):
                if not still_local:
                    active = []
                    break
                keep_t = torch.tensor(still_local, dtype=torch.long, device=dev)
                active = [active[loc_i] for loc_i in still_local]
                Ws = [w.index_select(0, keep_t).contiguous() for w in Ws]
                bs = [b.index_select(0, keep_t).contiguous() for b in bs]
                best_Ws = [w.index_select(0, keep_t).contiguous() for w in best_Ws]
                best_bs = [b.index_select(0, keep_t).contiguous() for b in best_bs]
                ms_W = [w.index_select(0, keep_t).contiguous() for w in ms_W]
                vs_W = [w.index_select(0, keep_t).contiguous() for w in vs_W]
                ms_b = [b.index_select(0, keep_t).contiguous() for b in ms_b]
                vs_b = [b.index_select(0, keep_t).contiguous() for b in vs_b]
                alphas = alphas.index_select(0, keep_t).contiguous()
                lrs = lrs.index_select(0, keep_t).contiguous()

    elapsed = time.time() - t0
    out_list = []
    for orig_i, it_spec in enumerate(traj_items):
        vs = it_spec[2]
        out_list.append(([snaps[orig_i][v] for v in vs], elapsed / max(1, B_orig)))
    if return_best_weights:
        return out_list, best_weights_out
    return out_list


def _format_o1_mlp_result(fs, max_stage, stages_run, grids, rows, bp, pool, sc, ref_ep, ref_lim, stats, sec_cv, sec_refit):
    lists = grids[str(max_stage)][fs]
    edge_flags = {}
    for ax in G.AXES:
        pos = G.pos_of(ax, bp[ax])
        edge_flags[f"{ax}_lo"] = int(pos == lists[ax][0])
        edge_flags[f"{ax}_hi"] = int(pos == lists[ax][1])
    substage_checks = {}
    for sk in stages_run:
        sbp, spool = C.qcp.pick_of(rows, sk)
        substage_checks[f"s{sk}"] = {
            "alpha": float(sbp["alpha"]),
            "net": str(sbp["net"]),
            "lr": float(sbp["lr"]),
            "pat": int(sbp["pat"]),
            "cap": int(sbp["cap"]),
            "pick_stage": int(sbp["stage"]),
            "cv_acc": float(sbp["cv"]),
            "n_pool": int(len(spool)),
        }
    return {
        "hyperparams": {
            "alpha": float(bp["alpha"]),
            "net": str(bp["net"]),
            "lr": float(bp["lr"]),
            "pat": int(bp["pat"]),
            "cap": int(bp["cap"]),
        },
        "scores": {
            "cv_acc": float(bp["cv"]),
            "acc": float(sc["acc"]),
            "bacc": float(sc["bacc"]),
            "f1": float(sc["f1"]),
            "auc": float(sc["auc"]),
        },
        "diagnostics": {
            "n_pool_points": int(len(pool)),
            "n_trajectories": int(stats["n_trajectories"]),
            "pick_stage": int(bp["stage"]),
            "refit_epochs": int(ref_ep),
            "refit_at_limit": int(ref_lim),
            "cv_fits_at_limit": int(stats["cv_fits_at_limit"]),
            "max_cv_epochs": int(stats["max_cv_epochs"]),
            "n_cv_fits_failed": int(stats["n_cv_fits_failed"]),
            "edge_flags": edge_flags,
            "substage_checks": substage_checks,
        },
        "sec_cv": round(sec_cv, 3),
        "sec_refit": round(sec_refit, 3),
    }


def run_o1_mlp_gpu(stage_name, unit, device="cuda", use_triton=True):
    import torch
    assert torch.cuda.is_available(), "CUDA requested but no GPU available"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass

    meta = O1_STAGE_META[stage_name]
    fs, max_stage = meta["fs"], meta["max_stage"]
    X_tr, X_te = (unit["F_tr"], unit["F_te"]) if fs == "pca" else (unit["G_tr"], unit["G_te"])
    y_tr, y_te, folds, seed = unit["y_tr"], unit["y_te"], unit["folds"], unit["unit_index"]

    t_cv0 = time.time()
    traj_variants, point_meta, stages_run, grids = build_o1_mlp_plan(fs, max_stage)
    todo = sorted(traj_variants.keys(), key=lambda t: (-C.qcp.n_weights(t[1], X_tr.shape[1]), t))
    traj_index = {t: i for i, t in enumerate(todo)}

    by_net = {}
    for t in todo:
        by_net.setdefault(t[1], []).append(t)

    n_folds = len(folds)
    res = [None] * (len(todo) * n_folds)
    for net, net_trajs in sorted(by_net.items(), key=lambda kv: -C.qcp.n_weights(kv[0], X_tr.shape[1])):
        traj_items = [(t[0], t[2], traj_variants[t]) for t in net_trajs]
        for f, (tr, va) in enumerate(folds):
            grp_out = o1_gpu_fit_group_fold(
                X_tr[tr], y_tr[tr], X_tr[va], y_tr[va],
                net, traj_items, seed, device=device, return_best_weights=False, use_triton=use_triton,
            )
            for t, r_item in zip(net_trajs, grp_out):
                ti = traj_index[t]
                res[ti * n_folds + f] = r_item
    sec_cv = time.time() - t_cv0

    rows, stats = C._collect_mlp_rows(todo, traj_variants, point_meta, n_folds, res)

    t_ref0 = time.time()
    bp, pool = C.qcp.pick_of(rows, max_stage)
    ref_net = G.net_tuple(bp["net"])
    ref_items = [(float(bp["alpha"]), float(bp["lr"]), [(int(bp["pat"]), int(bp["cap"]))])]
    ref_out = o1_gpu_fit_group_fold(
        X_tr, y_tr, X_te, None, ref_net, ref_items, seed, device=device, return_best_weights=False, use_triton=use_triton,
    )
    probs_te, ref_ep, _ = ref_out[0][0][0]
    ref_lim = int(ref_ep >= int(bp["cap"]))
    preds_te = (probs_te > 0.5).astype(int)
    sc = C.wg2.test_scores(y_te, preds_te, probs_te)
    sec_refit = time.time() - t_ref0
    return _format_o1_mlp_result(fs, max_stage, stages_run, grids, rows, bp, pool, sc, ref_ep, ref_lim, stats, sec_cv, sec_refit)


def run_o1_mlp_cpu(stage_name, unit, n_jobs):
    from joblib import Parallel, delayed, parallel_backend

    meta = O1_STAGE_META[stage_name]
    fs, max_stage = meta["fs"], meta["max_stage"]
    X_tr, X_te = (unit["F_tr"], unit["F_te"]) if fs == "pca" else (unit["G_tr"], unit["G_te"])
    y_tr, y_te, folds, seed = unit["y_tr"], unit["y_te"], unit["folds"], unit["unit_index"]

    t_cv0 = time.time()
    traj_variants, point_meta, stages_run, grids = build_o1_mlp_plan(fs, max_stage)
    todo = sorted(traj_variants.keys(), key=lambda t: (-C.qcp.n_weights(t[1], X_tr.shape[1]), t))
    jobs = [(t, f, traj_variants[t]) for t in todo for f in range(len(folds))]
    with parallel_backend("loky", inner_max_num_threads=1):
        res = Parallel(n_jobs=n_jobs)(
            delayed(C.qcp.traj_fold)(X_tr, y_tr, folds[f][0], folds[f][1], t[0], t[1], t[2], vs, seed)
            for t, f, vs in jobs
        )
    sec_cv = time.time() - t_cv0

    rows, stats = C._collect_mlp_rows(todo, traj_variants, point_meta, len(folds), res)
    t_ref0 = time.time()
    bp, pool = C.qcp.pick_of(rows, max_stage)
    sc, ref_ep, ref_lim = C.qcp.refit(X_tr, y_tr, X_te, y_te, bp, seed)
    sec_refit = time.time() - t_ref0
    return _format_o1_mlp_result(fs, max_stage, stages_run, grids, rows, bp, pool, sc, ref_ep, ref_lim, stats, sec_cv, sec_refit)


def selftest(device=None):
    """Verify exact numerical agreement between Triton-fused FP64 GPU, ext_common eager GPU,
    and sklearn 1.6.1 SnapMLP CPU on synthetic data (exact ext_common benchmark + wide O1 net)."""
    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass

    rng = np.random.RandomState(42)
    X = rng.randn(700, 8)
    y = ((np.sin(2.0 * X[:, 0]) + X[:, 1] * X[:, 2] - 0.5 * X[:, 3] + 0.3 * rng.randn(700)) > 0.2).astype(int)
    tr, va = np.arange(0, 560), np.arange(560, 700)

    variants = [(5, 20000), (10, 2000), (50, 2000), (100, 20000)]
    max_w_diff_cpu = 0.0
    max_acc_diff_cpu = 0.0
    max_w_diff_eager = 0.0
    max_acc_diff_eager = 0.0
    n_checked = 0
    for net in [(64,), (128, 64), (256, 128, 64)]:
        traj_items = [
            (0.0, 1e-3, variants),
            (1e-4, 3e-3, variants),
            (1e-2, 1e-2, variants),
            (1.0, 3e-4, variants),
        ]
        triton_out, triton_w = o1_gpu_fit_group_fold(
            X[tr], y[tr], X[va], y[va], net, traj_items, seed=3,
            device=device, return_best_weights=True, use_triton=True,
        )
        eager_out, eager_w = C._gpu_fit_group_fold(
            X[tr], y[tr], X[va], y[va], net, traj_items, seed=3,
            device=device, return_best_weights=True,
        )
        for ti, (alpha, lr, vs) in enumerate(traj_items):
            cpu_out, _ = C.qcp.traj_fold(X, y, tr, va, alpha, net, lr, vs, 3)
            ref = C.cmp.OversampleMLP(
                hidden_layer_sizes=net, alpha=alpha, learning_rate_init=lr,
                n_iter_no_change=vs[-1][0], max_iter=vs[-1][1], random_state=3,
            ).fit(X[tr], y[tr])
            tw_c, tw_b = triton_w[ti]
            ew_c, ew_b = eager_w[ti]
            w_diff_cpu = max(
                max(float(np.max(np.abs(a - b))) for a, b in zip(tw_c, ref.mlp_.coefs_)),
                max(float(np.max(np.abs(a - b))) for a, b in zip(tw_b, ref.mlp_.intercepts_)),
            )
            w_diff_eager = max(
                max(float(np.max(np.abs(a - b))) for a, b in zip(tw_c, ew_c)),
                max(float(np.max(np.abs(a - b))) for a, b in zip(tw_b, ew_b)),
            )
            max_w_diff_cpu = max(max_w_diff_cpu, w_diff_cpu)
            max_w_diff_eager = max(max_w_diff_eager, w_diff_eager)
            for vi, (pat, cap) in enumerate(vs):
                t_acc, t_ep, t_cap = triton_out[ti][0][vi]
                e_acc, e_ep, e_cap = eager_out[ti][0][vi]
                c_acc, c_ep, c_cap = cpu_out[vi]
                d_cpu = abs(t_acc - c_acc)
                d_eager = abs(t_acc - e_acc)
                max_acc_diff_cpu = max(max_acc_diff_cpu, d_cpu)
                max_acc_diff_eager = max(max_acc_diff_eager, d_eager)
                assert t_ep == c_ep and t_cap == c_cap and d_cpu <= 1e-12, (
                    f"CPU mismatch on {device}: net={net} alpha={alpha} lr={lr} pat={pat} "
                    f"triton=({t_acc},{t_ep},{t_cap}) cpu=({c_acc},{c_ep},{c_cap}) w_diff={w_diff_cpu:.2e}"
                )
                assert t_ep == e_ep and t_cap == e_cap and d_eager <= 1e-12, (
                    f"Eager GPU mismatch on {device}: net={net} alpha={alpha} lr={lr} pat={pat} "
                    f"triton=({t_acc},{t_ep},{t_cap}) eager=({e_acc},{e_ep},{e_cap}) w_diff={w_diff_eager:.2e}"
                )
                n_checked += 1

    # Also verify exact continuous FP64 weight equivalence on O1 wide nets (768, 384) and (1536, 768)
    # over 5 full epochs (45 mini-batches, cap=5 before discrete val_acc step discontinuities)
    wide_max_w_cpu = 0.0
    wide_max_w_eager = 0.0
    variants_5ep = [(1000, 5)]
    traj_wide = [(0.0, 1e-3, variants_5ep), (1e-2, 1e-2, variants_5ep), (1.0, 3e-4, variants_5ep)]
    for wnet in [(768, 384), (1536, 768)]:
        tw_out, tw_w = o1_gpu_fit_group_fold(
            X[tr], y[tr], X[va], y[va], wnet, traj_wide, seed=3,
            device=device, return_best_weights=True, use_triton=True,
        )
        ew_out, ew_w = C._gpu_fit_group_fold(
            X[tr], y[tr], X[va], y[va], wnet, traj_wide, seed=3,
            device=device, return_best_weights=True,
        )
        for ti, (alpha, lr, vs) in enumerate(traj_wide):
            ref = C.cmp.OversampleMLP(
                hidden_layer_sizes=wnet, alpha=alpha, learning_rate_init=lr,
                n_iter_no_change=1000, max_iter=5, random_state=3,
            ).fit(X[tr], y[tr])
            wd_e = max(
                max(float(np.max(np.abs(a - b))) for a, b in zip(tw_w[ti][0], ew_w[ti][0])),
                max(float(np.max(np.abs(a - b))) for a, b in zip(tw_w[ti][1], ew_w[ti][1])),
            )
            wd_c = max(
                max(float(np.max(np.abs(a - b))) for a, b in zip(tw_w[ti][0], ref.mlp_.coefs_)),
                max(float(np.max(np.abs(a - b))) for a, b in zip(tw_w[ti][1], ref.mlp_.intercepts_)),
            )
            wide_max_w_eager = max(wide_max_w_eager, wd_e)
            wide_max_w_cpu = max(wide_max_w_cpu, wd_c)
            assert wd_e <= 1e-12 and wd_c <= 1e-12, (
                f"Wide 5-epoch FP64 mismatch on {wnet} alpha={alpha} lr={lr}: "
                f"wd_eager={wd_e:.2e}, wd_cpu={wd_c:.2e}"
            )
            n_checked += 1

    assert max_w_diff_cpu <= 1e-12, f"weight diff vs CPU too large: {max_w_diff_cpu:.2e}"
    assert max_w_diff_eager <= 1e-12, f"weight diff vs eager GPU too large: {max_w_diff_eager:.2e}"
    print(
        f"o1_common selftest PASSED on device={device} (triton={_TRITON_OK}): {n_checked} checks, "
        f"max_acc_diff_cpu={max_acc_diff_cpu:.2e}, max_weight_diff_cpu={max_w_diff_cpu:.2e}, "
        f"max_acc_diff_eager={max_acc_diff_eager:.2e}, max_weight_diff_eager={max_w_diff_eager:.2e}, "
        f"wide1536_5ep_w_diff_cpu={wide_max_w_cpu:.2e}, wide1536_5ep_w_diff_eager={wide_max_w_eager:.2e}",
        flush=True,
    )
    return {
        "device": device,
        "triton_enabled": bool(_TRITON_OK and str(device).startswith("cuda")),
        "n_checked": int(n_checked),
        "max_acc_diff_cpu": float(max_acc_diff_cpu),
        "max_weight_diff_cpu": float(max_w_diff_cpu),
        "max_acc_diff_eager": float(max_acc_diff_eager),
        "max_weight_diff_eager": float(max_w_diff_eager),
        "wide1536_5ep_max_weight_diff_cpu": float(wide_max_w_cpu),
        "wide1536_5ep_max_weight_diff_eager": float(wide_max_w_eager),
    }


if __name__ == "__main__":
    selftest()
