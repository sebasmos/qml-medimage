#!/usr/bin/env python
"""crosscheck_mps.py -- cuTensorNet kernels (results/2026-11_scale_gpu) vs the exact MPS kernel (qml_exact).
For every finished GPU task (done.json): rebuild the identical rows/split/features via scale_gpu.prepare,
compute the MPS train (500x500) and test (n_test x 500) blocks, compare with the saved K_train/K_test, fit the
balanced SVC (C=1, raw kernels) on each, and time the MPS kernel (8 worker processes, one node).
Aggregates only (no kernels/embeddings are written).  Usage: python crosscheck_mps.py [--workers 8] [--tag _final]"""
import argparse, glob, os, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np, pandas as pd
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
GPU = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(GPU))
sys.path.insert(0, GPU); sys.path.insert(0, REPO)
import scale_gpu as sg
from qml_exact.kernels import mps_kernel
from qml_exact.svm import fit_balanced_precomputed


def gram_from_upper(K):
    """Same assembly as the GPU run: rounded upper triangle, K + K^T + I."""
    U = np.triu(K, 1)
    return U + U.T + np.eye(K.shape[0])


def gpu_timing(tdir):
    t = pd.read_csv(os.path.join(tdir, 'timing_blocks.csv'))
    return t.seconds.sum() / t.n_pairs.sum() * 1e3, ';'.join(sorted(t.gpu.unique())), int(t.n_pairs.sum())


PCA_FIX = '2026-10-31T06:58:11'   # mtime of qve/process.py: unseeded randomized PCA -> svd_solver=full, random_state=0


def job_start_map():
    m = pd.read_csv(os.path.join(HERE, 'job_starts.csv'), dtype=str).set_index('job').start.to_dict()
    return m


def block_flags(tdir, jobstart, nblk_tr, nblk_te):
    """True = block computed by a job that started after the PCA fix (features identical to the ones rebuilt here)."""
    t = pd.read_csv(os.path.join(tdir, 'timing_blocks.csv')).drop_duplicates(['kind', 'block'], keep='last')
    out = {}
    for _, r in t.iterrows():
        st = jobstart.get(str(int(r.job)), 'None')
        if not isinstance(st, str) or st == 'None':                                    # accounting lost: fall back to the block file time
            f = os.path.join(tdir, 'blocks', f"{r.kind}_{int(r.block):04d}.npy")
            st = time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(os.path.getmtime(f)))
            if st > PCA_FIX: st = '0000'                    # cannot tell which code it ran: count as old
        out[(r.kind, int(r.block))] = st > PCA_FIX
    return [out.get(('train', k), False) for k in range(nblk_tr)], [out.get(('test', k), False) for k in range(nblk_te)]


def randomized_prepare(model, seed, q, rs):
    """Features as the pre-fix code made them: PCA(svd_solver='auto') with no seed (one random draw)."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    orig = sg.data_prepare_cv
    def dpc(n, Xtr, Xte, fix_leakage=False, pi_angles=False):
        ss = StandardScaler().fit(Xtr); a, b = ss.transform(Xtr), ss.transform(Xte)
        p = PCA(n_components=n, svd_solver='randomized', random_state=rs).fit(a)
        a, b = p.transform(a), p.transform(b)
        mm = MinMaxScaler(feature_range=(-1, 1)).fit(np.append(a, b, axis=0))
        return mm.transform(a), mm.transform(b)
    sg.data_prepare_cv = dpc
    try:
        return sg.prepare(model, seed, q)
    finally:
        sg.data_prepare_cv = orig


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    done = sorted(glob.glob(os.path.join(GPU, 'kernels/*/seed*/q*_beta*/done.json')))
    print(f'{len(done)} finished tasks at start', flush=True)
    jobstart = job_start_map()
    feats, rows, trows = {}, [], []
    for dj in done:
        tdir = os.path.dirname(dj)
        model = tdir.split('/')[-3]; seed = int(tdir.split('/')[-2][4:])
        qb = tdir.split('/')[-1]; q = int(qb.split('_beta')[0][1:]); beta = qb.split('_beta')[1].replace('over', '/')
        if (model, seed, q) not in feats:
            feats.clear(); feats[(model, seed, q)] = sg.prepare(model, seed, q)
        F_tr, F_te, y_tr, y_te, sub, _ = feats[(model, seed, q)]
        b = sg.BETAS[beta]
        A_tr, A_te = F_tr * b, F_te * b
        Kg_tr, Kg_te = np.load(os.path.join(tdir, 'K_train.npy')), np.load(os.path.join(tdir, 'K_test.npy'))
        assert np.array_equal(np.load(os.path.join(tdir, 'y_train.npy')), y_tr)
        assert np.array_equal(np.load(os.path.join(tdir, 'y_test.npy')), y_te)
        t0 = time.time(); Km_tr = gram_from_upper(mps_kernel(A_tr, A_tr, row_chunk=32, workers=a.workers)); t_tr = time.time() - t0
        t0 = time.time(); Km_te = mps_kernel(A_te, A_tr, row_chunk=32, workers=a.workers); t_te = time.time() - t0
        n_mps = A_tr.shape[0] ** 2 + A_te.shape[0] * A_tr.shape[0]       # pairs actually computed
        n_gpu = A_tr.shape[0] * (A_tr.shape[0] - 1) // 2 + A_te.shape[0] * A_tr.shape[0]  # pairs the GPU run needs
        r = dict(encoder=model, seed=seed, q=q, beta=beta)
        for nm, G, M in [('train', Kg_tr, Km_tr), ('test', Kg_te, Km_te)]:
            d = np.abs(G - M)
            r[f'{nm}_maxabs'] = d.max(); r[f'{nm}_meanabs'] = d.mean()
            r[f'{nm}_relfro'] = np.linalg.norm(G - M) / np.linalg.norm(M)
        off = ~np.eye(Kg_tr.shape[0], dtype=bool)
        r['offdiag_mean_gpu'] = Kg_tr[off].mean(); r['offdiag_mean_mps'] = Km_tr[off].mean()
        r['offdiag_mean_diff'] = r['offdiag_mean_gpu'] - r['offdiag_mean_mps']
        r['effrank_gpu'] = float(sg.eff_rank(Kg_tr)); r['effrank_mps'] = float(sg.eff_rank(Km_tr))
        r['effrank_diff'] = r['effrank_gpu'] - r['effrank_mps']
        preds = {}
        for nm, Ktr, Kte in [('gpu', Kg_tr, Kg_te), ('mps', Km_tr, Km_te)]:
            m = fit_balanced_precomputed(Ktr, y_tr, Kte, y_te, seed)
            svc = SVC(kernel='precomputed', C=1.0, class_weight='balanced', random_state=seed).fit(Ktr, y_tr)
            preds[nm] = svc.predict(Kte)
            f1k = [k for k in m if 'f1' in k]
            r[f'f1_{nm}'] = float(m[f1k[0]]); r[f'n_pred_pos_{nm}'] = int(preds[nm].sum()); r[f'n_sv_{nm}'] = m['n_sv']
        r['f1_diff'] = r['f1_gpu'] - r['f1_mps']
        r['pred_identical_frac'] = float((preds['gpu'] == preds['mps']).mean())
        r['n_train'] = len(y_tr); r['n_test'] = len(y_te)
        # block-level split: blocks computed after the PCA fix share the features rebuilt here
        iu = np.triu_indices(len(y_tr), 1)
        dtr = np.abs(Kg_tr - Km_tr)[iu]; dte = np.abs(Kg_te - Km_te).ravel()
        ftr, fte = block_flags(tdir, jobstart, -(-len(dtr) // 2500), -(-len(dte) // 2500))
        newm_tr = np.repeat(ftr, 2500)[:len(dtr)]; newm_te = np.repeat(fte, 2500)[:len(dte)]
        dnew = np.concatenate([dtr[newm_tr], dte[newm_te]]); dold = np.concatenate([dtr[~newm_tr], dte[~newm_te]])
        r['blocks_total'] = len(ftr) + len(fte); r['blocks_newpca'] = int(sum(ftr) + sum(fte))
        r['newpca_maxabs'] = dnew.max() if len(dnew) else np.nan; r['newpca_meanabs'] = dnew.mean() if len(dnew) else np.nan
        r['oldpca_maxabs'] = dold.max() if len(dold) else np.nan; r['oldpca_meanabs'] = dold.mean() if len(dold) else np.nan
        # noise floor of the pre-fix PCA: two randomized draws, MPS kernels, same comparison
        if len(dold):
            D = []
            for rs in (101, 202):
                Ft, Fe, _, _, _, _ = randomized_prepare(model, seed, q, rs)
                D.append((gram_from_upper(mps_kernel(Ft * b, Ft * b, row_chunk=32, workers=a.workers)),
                          mps_kernel(Fe * b, Ft * b, row_chunk=32, workers=a.workers)))
            r['pcadraw_vs_pcadraw_maxabs_train'] = np.abs(D[0][0] - D[1][0]).max()
            r['pcadraw_vs_pcadraw_meanabs_train'] = np.abs(D[0][0] - D[1][0]).mean()
            r['pcadraw_vs_fixed_maxabs_train'] = max(np.abs(D[0][0] - Km_tr).max(), np.abs(D[1][0] - Km_tr).max())
            r['pcadraw_vs_gpu_maxabs_train'] = min(np.abs(D[0][0] - Kg_tr).max(), np.abs(D[1][0] - Kg_tr).max())
            pp = []
            for Ktr_, Kte_ in D:
                svc = SVC(kernel='precomputed', C=1.0, class_weight='balanced', random_state=seed).fit(Ktr_, y_tr)
                pp.append(svc.predict(Kte_))
            from sklearn.metrics import f1_score
            r['pcadraw_pred_identical_frac'] = float((pp[0] == pp[1]).mean())
            r['pcadraw_f1_diff'] = float(f1_score(y_te, pp[0], zero_division=0) - f1_score(y_te, pp[1], zero_division=0))
        if r['blocks_newpca']:
            # float32 sensitivity: same deterministic pipeline, embeddings promoted to float64 before scaler/PCA
            orig_lx = sg.load_xy
            def lx64(m_, s_):
                X, y, c, f = orig_lx(m_, s_); return X.astype(np.float64), y, c, f
            sg.load_xy = lx64
            try:
                Ft, _, _, _, _, _ = sg.prepare(model, seed, q)
            finally:
                sg.load_xy = orig_lx
            K64 = gram_from_upper(mps_kernel(Ft * b, Ft * b, row_chunk=32, workers=a.workers))
            r['f64_vs_f32_features_maxabs_feat'] = float(np.abs(Ft - F_tr).max())
            r['f64_vs_f32_maxabs_train'] = np.abs(K64 - Km_tr).max(); r['f64_vs_f32_meanabs_train'] = np.abs(K64 - Km_tr).mean()
        rows.append(r)
        ms_g, gpus, _ = gpu_timing(tdir)
        sec = t_tr + t_te
        trows.append(dict(encoder=model, seed=seed, q=q, beta=beta, gpu=gpus, cutn_ms_per_pair=ms_g,
                          mps_seconds=sec, mps_workers=a.workers,
                          mps_ms_per_pair_computed=1e3 * sec / n_mps, mps_ms_per_pair_needed=1e3 * sec / n_gpu,
                          speedup=ms_g / (1e3 * sec / n_gpu)))
        print(f"{model} s{seed} q{q} b{beta}: train max {r['train_maxabs']:.2e} test max {r['test_maxabs']:.2e} "
              f"dF1 {r['f1_diff']:+.4f} ident {r['pred_identical_frac']:.4f} mps {sec:.1f}s", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(HERE, f'crosscheck{a.tag}.csv'), index=False)
        pd.DataFrame(trows).to_csv(os.path.join(HERE, f'timing{a.tag}.csv'), index=False)
    print(f'{len(rows)} tasks compared', flush=True)


if __name__ == '__main__':
    main()
