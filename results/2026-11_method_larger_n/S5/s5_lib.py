"""S5 shared code: insurance pool, GPU exact statevector Gram of the BSP circuit, GPU/CPU RBF Gram, AUC bootstrap.
Nothing patient-level is printed or committed; pool/score files live in ~/orcd/pool/s5_scale/ (PhysioNet DUA)."""
import glob, os, sys, time
import numpy as np, pandas as pd

WORK = os.path.expanduser("~/orcd/pool/s5_scale")
BASE = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"
ENC_DIR = {"rad-dino": "rad-dino-embeddings", "medsiglip": "medsiglip-448-embeddings-v2"}
TEST_N, TEST_SEED = 6000, 2026


def build_pool():
    """Union over the 20 seeds x 3 coreset files of unique studies with the insurance label (first occurrence), both encoders on the
    intersection of dicom_id.  Writes WORK/pool_<enc>.npz (X float32, y, dicom_id) and WORK/split.npz (fixed test rows)."""
    os.makedirs(WORK, exist_ok=True)
    got = {}
    for enc, d in ENC_DIR.items():
        seen, X, Y, SID = {}, [], [], []
        for f in sorted(glob.glob(f"{BASE}/{d}/20-seeds/seed_*/data_type*.parquet")):
            df = pd.read_parquet(f, columns=["dicom_id", "study_id", "new_insurance_type", "embedding"]).dropna()
            for did, sid, lab, emb in zip(df.dicom_id.values, df.study_id.values, df.new_insurance_type.values, df.embedding.values):
                if did not in seen:
                    seen[did] = len(X); X.append(np.asarray(emb, np.float32)); Y.append(int(lab == "Private")); SID.append(int(sid))
        got[enc] = (seen, np.stack(X), np.array(Y), np.array(SID))
    common = sorted(set(got["rad-dino"][0]) & set(got["medsiglip"][0]))
    for enc in ENC_DIR:
        seen, X, Y, _ = got[enc]
        ix = np.array([seen[k] for k in common])
        np.savez(f"{WORK}/pool_{enc}.npz", X=X[ix], y=Y[ix], dicom_id=np.array(common))
    y = got["rad-dino"][2][[got["rad-dino"][0][k] for k in common]]
    assert (y == got["medsiglip"][2][[got["medsiglip"][0][k] for k in common]]).all()
    sid = got["rad-dino"][3][[got["rad-dino"][0][k] for k in common]]
    ch = pd.read_csv("/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-chexpert.csv.gz").drop_duplicates("study_id").set_index("study_id")
    lab = {}
    for key, col in (("pe", "Pleural Effusion"), ("sd", "Support Devices")):
        v = ch[col].reindex(sid).values            # 1 positive, 0 negative, -1 uncertain; blank = 0 (N5 convention)
        lab[key] = np.where(np.isnan(v), 0, v).astype(int)
        lab[key][~np.isin(sid, ch.index.values)] = -1    # study without a CheXpert row: dropped
    pcols = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum", "Fracture", "Lung Lesion", "Lung Opacity",
             "Pleural Effusion", "Pleural Other", "Pneumonia", "Pneumothorax"]      # has_pathology = any of these positive (1.0); Support Devices and No Finding excluded
    path = (ch[pcols].reindex(sid).fillna(0).values == 1).any(axis=1).astype(int)
    np.savez(f"{WORK}/labels.npz", ins=y, pe=lab["pe"], sd=lab["sd"], path=path, study_id=sid)
    rs = np.random.RandomState(TEST_SEED)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    nt_pos = int(round(TEST_N * y.mean()))
    te = np.concatenate([rs.choice(pos, nt_pos, replace=False), rs.choice(neg, TEST_N - nt_pos, replace=False)])
    te.sort()
    tr = np.setdiff1d(np.arange(len(y)), te)
    np.savez(f"{WORK}/split.npz", test=te, train_pool=tr)
    return dict(n_pool=len(y), n_test=len(te), n_train_pool=len(tr), prevalence=float(y.mean()))


def load(enc, label="ins"):
    """X, y, train-pool indices, fixed test indices for a label.  For the CheXpert labels, studies uncertain (-1) are dropped from
    both the training pool and the fixed test set (N5 convention); the 6,000-row test set is otherwise the same."""
    p = np.load(f"{WORK}/pool_{enc}.npz"); s = np.load(f"{WORK}/split.npz")
    tr, te = s["train_pool"], s["test"]
    if label == "ins":
        y = p["y"]
    else:
        y = np.load(f"{WORK}/labels.npz")[label]
        keep = y >= 0
        tr, te = tr[keep[tr]], te[keep[te]]
        y = np.where(y < 0, 0, y)
    return p["X"].astype(np.float64), y, tr, te


# ------------------------------------------------------------------ GPU exact statevectors (port of qml_exact.kernels.bsp_statevectors)
def _gpu_sv(Fc, torch, cdt):
    S, n = Fc.shape
    D = 2 ** n
    half = Fc / 2.0
    c, s = torch.cos(half), torch.sin(half)
    e_m, e_p = torch.exp(-1j * half), torch.exp(1j * half)
    phi0 = (c * e_m - s * e_p) / np.sqrt(2.0)
    phi1 = (s * e_m + c * e_p) / np.sqrt(2.0)
    psi = torch.ones((S, 1), dtype=torch.complex128, device=Fc.device)
    for qi in range(n):
        psi = (psi[:, :, None] * torch.stack([phi0[:, qi], phi1[:, qi]], dim=1)[:, None, :]).reshape(S, -1)
    idx = torch.arange(D, device=Fc.device)
    sh = (n - 1 - torch.arange(n, device=Fc.device))
    bits = ((idx[:, None] >> sh[None, :]) & 1)
    src_bits = bits.clone()
    src_bits[:, 1:] = bits[:, 1:] ^ bits[:, :-1]
    src = (src_bits * (1 << sh)[None, :]).sum(dim=1)
    psi = psi[:, src]
    phase = torch.exp(1j * (half @ bits.T.to(torch.float64) * 2.0 - half.sum(dim=1, keepdim=True)))
    return (psi * phase).to(cdt)


def gpu_statevectors(F, beta, device="cuda", chunk=1024, cdt=None):
    """(S, 2^n) complex statevectors resident on the GPU (complex128 by default)."""
    import torch
    cdt = cdt or torch.complex128
    S, n = F.shape
    out = torch.empty((S, 2 ** n), dtype=cdt, device=device)
    Ft = torch.as_tensor(beta * F, dtype=torch.float64, device=device)
    for a in range(0, S, chunk):
        out[a:a + chunk] = _gpu_sv(Ft[a:a + chunk], torch, cdt)
    return out


def gpu_gram(pa, pb, chunk=2048, unit_diag=False, round8=True):
    """|<a|b>|^2 as float64 numpy (A, B), optionally rounded to 8 dp (as qml_exact.kernels.fidelity_kernel) and unit diagonal."""
    import torch
    A, B = pa.shape[0], pb.shape[0]
    K = np.empty((A, B), dtype=np.float64)
    pbT = pb.T                                   # view, no copy; |<a|b>|^2 = |conj(a) @ b^T|^2 (the full-pool q = 16 state matrix is 38 GB)
    for a in range(0, A, chunk):
        blk = (pa[a:a + chunk].conj() @ pbT)
        v = (blk.real ** 2 + blk.imag ** 2).to(torch.float64)
        if round8:
            v = torch.round(v * 1e8) / 1e8
        K[a:a + chunk] = v.cpu().numpy()
    if unit_diag:
        np.fill_diagonal(K, 1.0)
    return K


def gpu_rbf(Fa, Fb, gamma, device="cuda"):
    import torch
    a = torch.as_tensor(Fa, device=device); b = torch.as_tensor(Fb, device=device)
    d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
    return torch.exp(-gamma * d2.clamp_min(0)).cpu().numpy()


# ------------------------------------------------------------------ AUC and test-row bootstrap
def auc_fast(y, s):
    from scipy.stats import rankdata
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot_gap(y, S_a, S_b, B=1000, seed=0):
    """S_a, S_b: (draws, n_test) decision scores of two methods on the SAME fixed test rows.  Resample test rows (= patients, one
    study per patient in this pool) with replacement; per replicate average the per-draw AUC difference over draws.
    Returns point estimate, 5 and 95 percent percentiles, and the per-replicate vector."""
    rs = np.random.RandomState(seed); n = len(y)
    pt = np.mean([auc_fast(y, a) - auc_fast(y, b) for a, b in zip(S_a, S_b)])
    reps = np.empty(B)
    for i in range(B):
        ix = rs.randint(0, n, n)
        if y[ix].sum() in (0, n):
            reps[i] = np.nan; continue
        reps[i] = np.mean([auc_fast(y[ix], a[ix]) - auc_fast(y[ix], b[ix]) for a, b in zip(S_a, S_b)])
    return pt, np.nanpercentile(reps, 5), np.nanpercentile(reps, 95), reps


# ------------------------------------------------------------------ public-dataset arm and coreset replications
PUB = ["mnist_parity", "fmnist_parity", "covtype_c2", "higgs", "adult"]


def load_pub(name):
    p = np.load(f"{WORK}/pub_{name}.npz")
    return p["X"].astype(np.float64), p["y"], p["train_pool"], p["test"]


def proxy_probs(X, pth, trp, d):
    """Proxy classifier for has_pathology: standardized embedding, logistic regression (C = 0.01) trained on a random 25 percent of the
    training pool (seed 2000 + d).  Returns the scaler, the probabilities of all training-pool rows and the standardized pool matrix."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rows = np.random.RandomState(2000 + d).permutation(trp)[: len(trp) // 4]
    sc = StandardScaler().fit(X[rows]); lr = LogisticRegression(C=0.01, max_iter=500).fit(sc.transform(X[rows]), pth[rows])
    Z = sc.transform(X[trp])
    return np.clip(lr.predict_proba(Z)[:, 1], 1e-9, 1 - 1e-9), Z


def select_uncertainty(p, trp, N):
    """Type 11 'Uncertainty' replication: the N pool rows with the highest proxy entropy."""
    ent = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    return trp[np.argsort(-ent, kind="stable")[:N]]


def select_gradmatch(p, Z, pth_tr, trp, N):
    """Type 9 'GradMatch' replication (greedy gradient matching, Killamsetty et al. 2021, without the weight refit): per-sample gradient of the
    logistic loss of the proxy, g_i = (p_i - y_i) [z_i, 1]; target = the full-pool gradient sum scaled to N/n; blocks of N/100 rows with the
    largest inner product with the residual are added (orthogonal matching pursuit with unit weights), the residual is updated after each block."""
    G = np.hstack([Z, np.ones((len(Z), 1))]) * (p - pth_tr)[:, None]
    n = len(G); r = G.sum(0) * (N / n); taken = np.zeros(n, bool); sel = []; m = max(1, N // 100)
    while len(sel) < N:
        sc = G @ r; sc[taken] = -np.inf
        k = min(m, N - len(sel)); top = np.argpartition(-sc, k - 1)[:k]
        taken[top] = True; sel.extend(top.tolist()); r = r - G[top].sum(0)
    return trp[np.array(sel)]
