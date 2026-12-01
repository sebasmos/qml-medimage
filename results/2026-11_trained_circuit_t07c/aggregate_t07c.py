#!/usr/bin/env python
"""aggregate_t07c.py -- aggregators of T07c (RUNBOOK.md of this folder; selection and readings applied mechanically).

  python aggregate_t07c.py stage1     # t07c_stage1_runs.csv, t07c_stage1_gain.csv, t07c_stage1_summary.md, selection.json (decided cells are never changed)
  python aggregate_t07c.py stage2     # t07c_cells.csv, t07c_clustered.csv, t07c_movement.csv, t07c_validity.csv, t07c_summary.md

Aggregates only. Stage 1 reads training-subsample alignment and parameter norms and nothing else (no test value exists at that point).
The per-row test scores of stage 2 are read from the private store on the cluster for the patient-clustered interval; none is written here."""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
HK = os.path.join(os.path.dirname(HERE), '2026-11_method_hybrid_kernels_pqk')
ROOT = os.environ.get('T07C_ROOT', HERE)
PRIV = os.environ.get('T07C_PRIV', '/orcd/pool/005/sebasmos/qml_t07c_private')
ENC = ['medsiglip-448-v2', 'rad-dino']
QS = [4, 8, 12, 64]
GAINS = [0.05, 0.2, 0.8]
KERNELS = ['fid', 'pqk']
S1_SEEDS = [int(x) for x in os.environ.get('T07C_S1_SEEDS', '0,1').split(',')]                       # the environment overrides are used by the smoke test only
S2_SEEDS = [int(x) for x in os.environ.get('T07C_S2_SEEDS', '0,1,2,3,4,5,6,7,8,9').split(',')]
NORM_MIN, KTA_MIN = 0.5, 0.01          # movement threshold, unchanged from T07b
LONG = {'fid': 'fidelity', 'pqk': 'projected'}


def out(name):
    return os.path.join(ROOT, name)


def write(name, lines):
    with open(out(name), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('wrote', out(name))


# ----------------------------------------------------------------------------- stage 1: gain selection by training-subsample alignment
def stage1():
    fs = sorted(glob.glob(out('parts_stage1/s1_*.csv')))
    R = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    if not len(R):
        print('no stage-1 parts'); return
    R = R[R.model.isin(ENC) & R.seed.isin(S1_SEEDS)].drop_duplicates(['model', 'q', 'seed', 'kernel', 'gain'])
    R['kta_gain'] = R.kta_end - R.kta_start
    R.sort_values(['kernel', 'q', 'gain', 'model', 'seed']).to_csv(out('t07c_stage1_runs.csv'), index=False)
    need = len(ENC) * len(S1_SEEDS)
    G = []
    for k in KERNELS:
        for q in QS:
            for g in GAINS:
                d = R[(R.kernel == k) & (R.q == q) & np.isclose(R.gain, g)]
                G.append(dict(kernel=k, q=q, gain=g, runs=len(d), complete=len(d) == need,
                              mean_kta_gain=float(d.kta_gain.mean()) if len(d) else np.nan, median_kta_gain=float(d.kta_gain.median()) if len(d) else np.nan,
                              median_norm=float(d.norm.median()) if len(d) else np.nan, median_norm_s=float(d.norm_s.median()) if len(d) else np.nan, median_norm_b=float(d.norm_b.median()) if len(d) else np.nan,
                              median_kept_iter=float(d.kept_iter.median()) if len(d) else np.nan, median_gbar=float(d.gbar.median()) if len(d) else np.nan,
                              mean_clipped_share=float((d.nclip / d.iters).mean()) if len(d) else np.nan, median_seconds=float(d.seconds.median()) if len(d) else np.nan))
    G = pd.DataFrame(G)
    G['moved'] = (G.median_norm >= NORM_MIN) & (G.median_kta_gain >= KTA_MIN)
    old = json.load(open(out('selection.json')))['cells'] if os.path.exists(out('selection.json')) else {}
    cells = {}
    for k in KERNELS:
        for q in QS:
            key = f'{k}_q{q}'
            if old.get(key, {}).get('status') in ('passed', 'not_moved'):
                cells[key] = old[key]                      # a decided cell is frozen
                continue
            d = G[(G.kernel == k) & (G.q == q)]
            if not d.complete.all():
                cells[key] = dict(status='incomplete', runs=int(d.runs.sum()), expected=need * len(GAINS))
                continue
            top = d.mean_kta_gain.max()
            best = d[d.mean_kta_gain >= top - 1e-9].sort_values('gain').iloc[0]       # tie: the smaller gain
            cells[key] = dict(status='passed' if bool(best.moved) else 'not_moved', gain=float(best.gain), mean_kta_gain=float(best.mean_kta_gain),
                              median_kta_gain=float(best.median_kta_gain), median_norm=float(best.median_norm))
    G['selected'] = [bool(cells[f'{r.kernel}_q{r.q}'].get('gain') == r.gain) for r in G.itertuples()]
    G.to_csv(out('t07c_stage1_gain.csv'), index=False)
    with open(out('selection.json'), 'w') as f:
        json.dump(dict(rule='per kernel type and q: the gain with the largest mean training-subsample alignment gain over 2 encoders x seeds 0 and 1 (tie: the smaller gain); passed if its median norm >= 0.5 and its median alignment gain >= 0.01',
                       cells=cells), f, indent=1, sort_keys=True)
    npass = sum(c['status'] == 'passed' for c in cells.values()); ninc = sum(c['status'] == 'incomplete' for c in cells.values())
    L = ['# T07c stage 1: gain sweep on seeds 0 and 1 (training-subsample alignment only; no test value is computed in this stage)', '',
         f'Runs: {len(R)} of {len(KERNELS) * len(QS) * len(GAINS) * need}{"" if ninc == 0 else " PARTIAL, not final (" + str(ninc) + " cells incomplete)"}. '
         f'Movement threshold (unchanged from T07b): median norm of trained minus initial parameters at least {NORM_MIN} and median alignment gain on the subsample at least {KTA_MIN}, over the 4 runs of the selected gain.', '',
         f'**Stage 1 result: {npass} of {len(cells)} cells (kernel type x q) pass and go to stage 2: {", ".join(k for k, c in cells.items() if c["status"] == "passed") or "none"}.** '
         f'Not moved (bounded wording kept, no stage 2): {", ".join(k for k, c in cells.items() if c["status"] == "not_moved") or "none"}.', '',
         '| kernel | q | gain | runs | mean alignment gain | median alignment gain | median norm | scale part | offset part | median kept iterate | clipped share | moved | selected |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in G.itertuples():
        L.append(f'| {LONG[r.kernel]} | {r.q} | {r.gain} | {r.runs} | {r.mean_kta_gain:+.4f} | {r.median_kta_gain:+.4f} | {r.median_norm:.3f} | {r.median_norm_s:.3f} | {r.median_norm_b:.3f} | {r.median_kept_iter:.0f} | {r.mean_clipped_share:.2f} | {"yes" if r.moved else "no"} | {"yes" if r.selected else ""} |')
    write('t07c_stage1_summary.md', L)


# ----------------------------------------------------------------------------- stage 2: reading
def load_store():
    S = {}
    for f in glob.glob(os.path.join(PRIV, 'scores', '*.npz')):
        b = os.path.basename(f)[:-4]
        m, rest = b.split('_q')
        q, s = rest.split('_s')
        if m in ENC and int(s) in S2_SEEDS:
            S[(m, int(q), int(s))] = dict(np.load(f, allow_pickle=True))
    return S


def cluster_diff(A, S, model, q, a, b, Rn=2000):
    """As aggregate_r4b.cluster_diff: test subjects resampled with replacement across the seeds of an encoder, 2000 resamples, generator seed 0, percentile 90 percent interval of the mean over seeds of the weighted AUC difference."""
    keys = sorted(k for k in S if k[0] == model and k[1] == q and ('dec_' + a) in S[k] and ('dec_' + b) in S[k])
    if not keys:
        return None
    subj = sorted({x for k in keys for x in S[k]['subject']})
    idx = {x: i for i, x in enumerate(subj)}
    rng = np.random.RandomState(0)
    C = rng.multinomial(len(subj), np.ones(len(subj)) / len(subj), size=Rn).astype(np.float64)
    per, pts = [], []
    for k in keys:
        d = S[k]
        Wt = C[:, np.array([idx[x] for x in d['subject']])]
        per.append(A.wauc(d['y'], d['dec_' + a], Wt) - A.wauc(d['y'], d['dec_' + b], Wt))
        pts.append(A.auc_safe(d['y'], d['dec_' + a]) - A.auc_safe(d['y'], d['dec_' + b]))
    dist = np.mean(per, axis=0)
    return dict(n_seeds=len(keys), n_subjects=len(subj), mean=float(np.mean(pts)), lo90=float(np.percentile(dist, 5)), hi90=float(np.percentile(dist, 95)))


def stage2():
    if not os.path.exists(out('selection.json')):
        print('no selection.json'); return
    sel = json.load(open(out('selection.json')))['cells']
    passed = {k: [q for q in QS if sel.get(f'{k}_q{q}', {}).get('status') == 'passed'] for k in KERNELS}
    notmoved = [key for key, c in sel.items() if c['status'] == 'not_moved']
    incomplete = [key for key, c in sel.items() if c['status'] == 'incomplete']
    qrun = sorted(set(passed['fid']) | set(passed['pqk']))
    total = len(qrun) * len(ENC) * len(S2_SEEDS)
    head = '# T07c summary: the trainable circuit with a calibrated SPSA schedule of 200 iterations (reading of RUNBOOK.md, fixed before any run)'
    if not qrun:
        L = [head, '', '**Reading: not trained enough to say.** No cell (kernel type x q) met the movement threshold in stage 1 with any of the three gains, so stage 2 was not run (RUNBOOK). '
             'The paper keeps the bounded wording: no effect of training is shown under the SPSA budgets tried (T07 and T07b: gain 0.2, 60 iterations; T07c: calibrated first step 0.05, 0.2 and 0.8, 200 iterations), and the trained-circuit negative result is not claimed.'
             + (f' INCOMPLETE stage-1 cells: {", ".join(incomplete)}.' if incomplete else ''), '', 'Stage-1 table: `t07c_stage1_summary.md`.']
        write('t07c_summary.md', L)
        return
    sys.path.insert(0, HK)
    cwd = os.getcwd()
    import aggregate_r4 as A        # loads parts_b (stored rbf_cv, fid_cv, pqk_cv) and changes into its folder
    os.chdir(cwd)
    N = A.load(out('parts_stage2'), 'T:', detail=True)
    if not len(N):
        print('no stage-2 parts'); return
    N = N[N.seed.isin(S2_SEEDS) & N.q.isin(qrun)]
    n = A.nruns(N)
    W = A.wide(A.B, N)
    con = {}
    for k in KERNELS:
        if passed[k]:
            con[f'{k}T minus {k}U'] = (k, A.diff(f'T:{k}T', f'T:{k}U'))
            con[f'{k}T minus rbf_cv'] = (k, A.diff(f'T:{k}T', 'rbf_cv'))
            con[f'{k}T minus {k}_cv'] = (k, A.diff(f'T:{k}T', f'{k}_cv'))
            con[f'{k}U minus rbf_cv'] = (k, A.diff(f'T:{k}U', 'rbf_cv'))
    tabs = []
    for cn, (k, f) in con.items():       # Holm over the cells of one contrast: 2 encoders x the q of that kernel type that reached stage 2
        tabs.append(A.contrast_tab(W, {cn: f}, {f'q{q}': [q] for q in passed[k]}))
    T = pd.concat(tabs, ignore_index=True)
    if 'contrast' not in T.columns:
        print('stage-2 parts hold no complete contrast yet'); return
    T.to_csv(out('t07c_cells.csv'), index=False)
    # patient-clustered interval of trained minus untrained
    S = load_store()
    CL = []
    for k in KERNELS:
        for q in passed[k]:
            for m in ENC:
                r = cluster_diff(A, S, m, q, k + 'T', k + 'U')
                if r:
                    CL.append(dict(kernel=k, model=m, cell=f'q{q}', **r, above0=bool(r['lo90'] > 0)))
    CL = pd.DataFrame(CL)
    CL.to_csv(out('t07c_clustered.csv'), index=False)
    # movement in stage 2 (all runs of a cell)
    MV = []
    for k in KERNELS:
        for q in passed[k]:
            g = N[(N.method == f'T:{k}T') & (N.q == q)]
            ds = [json.loads(x) for x in g.detail if isinstance(x, str) and x]
            if ds:
                norm = float(np.median([d['norm'] for d in ds])); gain = float(np.median([d['kta_end'] - d['kta_start'] for d in ds]))
                MV.append(dict(kernel=k, q=q, gain=sel[f'{k}_q{q}']['gain'], runs=len(ds), median_norm=norm, median_norm_s=float(np.median([d['norm_s'] for d in ds])), median_norm_b=float(np.median([d['norm_b'] for d in ds])),
                               median_max_abs=float(np.median([d['max_abs'] for d in ds])), median_kta_start=float(np.median([d['kta_start'] for d in ds])), median_kta_gain=gain,
                               median_kept_iter=float(np.median([d['kept_iter'] for d in ds])), moved=bool(norm >= NORM_MIN and gain >= KTA_MIN)))
    MV = pd.DataFrame(MV)
    MV.to_csv(out('t07c_movement.csv'), index=False)
    # validity: the untrained controls against T07b (same code path, seeds 0 to 4), amended rule of the hybrid-kernel RUNBOOK
    T7 = A.load(os.path.join(HK, 'parts_t07b'), 'T:')
    meth = ['T:fidU', 'T:pqkU']
    v = A.validity(N, T7, meth) if len(T7) else (float('nan'), float('nan'), 0)
    vok = bool(v[2] and v[0] <= 1e-4 and v[1] <= 0.003)
    pd.DataFrame([dict(check='untrained controls against parts_t07b', mean_abs_auc_diff=v[0], max_abs_auc_diff=v[1], entries=v[2], valid=vok)]).to_csv(out('t07c_validity.csv'), index=False)

    def cls(cn, c):
        return set(map(tuple, T[(T.contrast == cn) & (T.cls == c)][['model', 'cell']].values))
    moved2 = {(r.kernel, f'q{r.q}') for r in MV.itertuples() if r.moved}
    gains, helps, behind_rbf, hurts, tie_moved, tie_unmoved = [], [], [], [], [], []
    for k in KERNELS:
        if not passed[k]:
            continue
        tu, tr = cls(f'{k}T minus {k}U', 'ahead'), cls(f'{k}T minus rbf_cv', 'ahead')
        for (m, c) in sorted(tu & tr):
            ok = len(CL) and bool(CL[(CL.kernel == k) & (CL.model == m) & (CL.cell == c)].above0.all())
            gains.append(f'{LONG[k]} {m} {c}' + (' (patient-clustered interval above 0)' if ok else ' (NOT confirmed by the patient-clustered interval)'))
        helps += [f'{LONG[k]} {m} {c}' for (m, c) in sorted(tu - tr)]
        behind_rbf += [f'{LONG[k]} {m} {c}' for (m, c) in sorted(cls(f'{k}T minus rbf_cv', 'behind'))]
        hurts += [f'{LONG[k]} {m} {c}' for (m, c) in sorted(cls(f'{k}T minus {k}U', 'behind'))]
        for q in passed[k]:
            (tie_moved if (k, f'q{q}') in moved2 else tie_unmoved).append(f'{LONG[k]} q{q}')
    if gains:
        outcome = 'the trained circuit gains (ahead of its untrained control and ahead of the tuned RBF after Holm) in: ' + '; '.join(gains)
    elif helps:
        outcome = 'training helps the circuit but not past the tuned RBF (trained ahead of untrained, not ahead of rbf_cv) in: ' + '; '.join(helps)
    elif tie_moved:
        outcome = 'the trained circuit moves and still ties (no cell ahead of the untrained control or of the tuned RBF after Holm); the negative result is stated for: ' + ', '.join(tie_moved)
    else:
        outcome = 'not trained enough to say (no gain, and the movement threshold is not met over the stage-2 runs)'
    L = [head, '',
         f'Runs: {n} of {total}{"" if n == total else " PARTIAL, not final"} (q that reached stage 2: {", ".join(map(str, qrun))}; 2 encoders x seeds 0 to 9). Standard class per contrast: ahead if the mean over the seeds is at least +0.002 AUC, the paired-t 95 percent lower bound is above 0 and the Holm p (over the cells of that contrast) is below 0.05; behind is the mirror; tied otherwise. '
         'The seeds share test rows, so the seed-level interval is anti-conservative; the patient-clustered 90 percent interval is given for trained minus untrained. Aggregates only.', '',
         (f'**Reading: {outcome}.**' if vok else f'**No reading: the validity check fails (the untrained controls differ from T07b beyond the amended rule, or no overlapping run exists yet).** Mechanical outcome, for information only: {outcome}.'), '']
    if tie_unmoved:
        L += [f'Cells that passed stage 1 on seeds 0 and 1 but do not meet the movement threshold over the stage-2 runs (bounded wording kept there): {", ".join(tie_unmoved)}.', '']
    if notmoved:
        L += [f'Cells that failed the movement threshold in stage 1 and were not run in stage 2 (bounded wording kept there): {", ".join(notmoved)}.', '']
    if incomplete:
        L += [f'INCOMPLETE stage-1 cells (not decided): {", ".join(incomplete)}.', '']
    if hurts:
        L += [f'Training lowers the test AUC (trained behind untrained) in: {"; ".join(hurts)}.', '']
    if behind_rbf:
        L += [f'Trained kernel behind the tuned RBF in: {"; ".join(behind_rbf)}.', '']
    L += [f'Validity (untrained controls against T07b, seeds 0 to 4, amended rule): mean absolute AUC difference {v[0]:.1e}, largest {v[1]:.4f} over {v[2]} entries ({"valid" if vok else "INVALID or no overlap, see RUNBOOK"}).', '']
    L += A.fmt_tab(T)
    L += ['', '| kernel | encoder | cell | seeds | test subjects | mean trained minus untrained | patient-clustered 90% | above 0 |', '|---|---|---|---|---|---|---|---|']
    for r in CL.itertuples():
        L.append(f'| {LONG[r.kernel]} | {r.model} | {r.cell} | {r.n_seeds} | {r.n_subjects} | {r.mean:+.4f} | [{r.lo90:+.4f}, {r.hi90:+.4f}] | {"yes" if r.above0 else "no"} |')
    L += ['', '| kernel | q | gain | runs | median norm of trained minus initial | scale part | offset part | median largest entry | median start alignment | median alignment gain | median kept iterate | moved |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in MV.itertuples():
        L.append(f'| {LONG[r.kernel]} | {r.q} | {r.gain} | {r.runs} | {r.median_norm:.3f} | {r.median_norm_s:.3f} | {r.median_norm_b:.3f} | {r.median_max_abs:.3f} | {r.median_kta_start:+.4f} | {r.median_kta_gain:+.4f} | {r.median_kept_iter:.0f} | {"yes" if r.moved else "no"} |')
    write('t07c_summary.md', L)


if __name__ == '__main__':
    for w in sys.argv[1:] or ['stage1']:
        {'stage1': stage1, 'stage2': stage2}[w]()
