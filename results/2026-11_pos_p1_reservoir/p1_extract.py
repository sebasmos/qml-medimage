"""P1 frame-level extraction (RUNBOOK.md, representation R2): one vector per encoder time step instead of one vector per clip.

Each clip of PRIV/clips_r2.parquet is decoded (16 frames spread over the first 1.6 s, short side resized to 256, centre crop 256), passed through the
V-JEPA 2 ViT-L encoder of the stored vectors, and the tokens are averaged over space only, which leaves 8 time steps of 1024 numbers (tubelet of 2 frames).
Output (PRIV/r2/part_XXXX.npz, never committed): X [n, 8, 1024] float16, nfr (frames in the file), cos (cosine of the token mean with the stored clip vector).
Resumable per part. Aggregate check: extract_check.csv (written by `p1_extract.py check`).

    ~/.conda/envs/vjepa2-312/bin/python p1_extract.py run [max_parts]
    ~/.conda/envs/vjepa2-312/bin/python p1_extract.py check
"""
import glob, os, sys, time
import numpy as np, pandas as pd, torch
import p1_lib as L

OUT = f"{L.PRIV}/r2"; os.makedirs(OUT, exist_ok=True)
PART = 512
SHIM = f"{L.PRIV}/shim"


def shim():
    """The encoder code is installed as top-level folders but imports itself as `src.*`: a folder of links restores that name."""
    os.makedirs(f"{SHIM}/src", exist_ok=True)
    for d in ("hub", "models", "masks", "utils"):
        if not os.path.exists(f"{SHIM}/src/{d}"):
            try: os.symlink(f"{L.VJEPA_SP}/{d}", f"{SHIM}/src/{d}")
            except FileExistsError: pass
    sys.path.insert(0, SHIM)


class Clips(torch.utils.data.Dataset):
    def __init__(self, paths): self.p = list(paths)
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        import decord
        try:
            vr = decord.VideoReader(self.p[i], num_threads=1); n = len(vr); fps = float(vr.get_avg_fps() or 30.0)
            span = min(n, max(L.N_FRAMES, int(round(1.6 * fps))))
            ix = np.round(np.linspace(0, span - 1, L.N_FRAMES)).astype(int)
            x = torch.from_numpy(vr.get_batch(ix).asnumpy()).permute(0, 3, 1, 2).float() / 255.0          # T, C, H, W
            s = 256.0 / min(x.shape[2], x.shape[3]); h, w = max(256, int(round(x.shape[2] * s))), max(256, int(round(x.shape[3] * s)))
            x = torch.nn.functional.interpolate(x, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
            t, l = (h - 256) // 2, (w - 256) // 2; x = x[:, :, t:t + 256, l:l + 256]
            x = (x - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            return x.permute(1, 0, 2, 3).contiguous(), n                                                  # C, T, H, W
        except Exception:
            return torch.zeros(3, L.N_FRAMES, 256, 256), -1


def stored(shard, row, cache={}):
    fs = sorted(glob.glob(L.EMB + "/train-*.parquet")); out = np.zeros((len(shard), 1024), np.float32)
    for s in np.unique(shard):
        if s not in cache:
            cache.clear(); cache[s] = np.stack(pd.read_parquet(fs[s], columns=["embedding"]).embedding.values).astype(np.float32)
        m = shard == s; out[m] = cache[s][row[m]]
    return out


def run(max_parts=None):
    shim()
    from src.hub.backbones import _make_vjepa2_model
    enc, _ = _make_vjepa2_model(model_name="vit_large", img_size=256, pretrained=False)
    ck = torch.load(L.CKPT, map_location="cpu", weights_only=False)["encoder"]
    sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in ck.items()}
    r = enc.load_state_dict(sd, strict=False); print("missing", len(r.missing_keys), "unexpected", len(r.unexpected_keys), flush=True)
    assert len(r.missing_keys) == 0, r.missing_keys[:5]
    dev = "cuda"; enc = enc.to(dev).eval().half()
    C = pd.read_parquet(f"{L.PRIV}/clips_r2.parquet"); nparts = (len(C) + PART - 1) // PART; done = 0
    for p in range(nparts):
        fn = f"{OUT}/part_{p:04d}.npz"
        if os.path.exists(fn): continue
        if max_parts is not None and done >= max_parts: break
        c = C.iloc[p * PART:(p + 1) * PART]; t0 = time.time()
        dl = torch.utils.data.DataLoader(Clips(c.path.values), batch_size=16, num_workers=int(os.environ.get("P1_WORKERS", 12)), shuffle=False)
        X, N = [], []
        with torch.no_grad():
            for x, n in dl:
                y = enc(x.to(dev).half())                                    # B, 8 * 256, 1024 (time-major tokens)
                X.append(y.float().view(y.shape[0], L.T_R2, -1, y.shape[-1]).mean(2).cpu().numpy()); N.append(n.numpy())
        X = np.concatenate(X); N = np.concatenate(N); S = stored(c["shard"].values, c["row"].values); m = X.mean(1)
        cos = (m * S).sum(1) / (np.linalg.norm(m, axis=1) * np.linalg.norm(S, axis=1) + 1e-9)
        np.savez(fn + ".tmp.npz", X=X.astype(np.float16), nfr=N, cos=cos.astype(np.float32)); os.replace(fn + ".tmp.npz", fn); done += 1
        print(f"part {p + 1}/{nparts} clips {len(c)} failed {int((N < 0).sum())} short {int(((N >= 0) & (N < L.N_FRAMES)).sum())} "
              f"median cosine to stored {np.median(cos[N > 0]):.4f} sec {time.time() - t0:.0f}", flush=True)


def check():
    C = pd.read_parquet(f"{L.PRIV}/clips_r2.parquet"); nparts = (len(C) + PART - 1) // PART
    fs = sorted(glob.glob(f"{OUT}/part_*.npz")); N = np.concatenate([np.load(f)["nfr"] for f in fs]); cos = np.concatenate([np.load(f)["cos"] for f in fs])
    ok = N >= L.N_FRAMES
    T = pd.DataFrame([dict(parts_done=len(fs), parts_total=nparts, clips_listed=len(C), clips_extracted=len(N), decode_failed=int((N < 0).sum()),
                           fewer_than_16_frames=int(((N >= 0) & (N < L.N_FRAMES)).sum()), usable_clips=int(ok.sum()),
                           median_frames_per_file=float(np.median(N[N > 0])), cosine_to_stored_median=round(float(np.median(cos[ok])), 4),
                           cosine_to_stored_p05=round(float(np.quantile(cos[ok], 0.05)), 4), cosine_to_stored_p95=round(float(np.quantile(cos[ok], 0.95)), 4))])
    T.to_csv(os.path.join(L.HERE, "extract_check.csv"), index=False); print(T.T.to_string())
    return len(fs) == nparts


if __name__ == "__main__":
    if sys.argv[1] == "run": run(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    else: sys.exit(0 if check() else 3)
