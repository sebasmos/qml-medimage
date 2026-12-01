#!/usr/bin/env python
"""build_readme.py -- writes README.md of T07d from the aggregate files of this folder (no result is computed here).

  python build_readme.py

Every number in the README is read from t07d_A_*.csv, t07d_B_*.csv, the two summaries and the `detail` column of the per-run rows.
The readings are the two lines written mechanically by aggregate_t07d.py."""
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ENC = {'medsiglip-448-v2': 'MedSigLIP v2', 'rad-dino': 'RAD-DINO'}
LONG = {'fid': 'fidelity', 'pqk': 'projected'}
QS = [4, 8, 12, 64]


def rd(name):
    return pd.read_csv(os.path.join(HERE, name))


def reading(name, key):
    for l in open(os.path.join(HERE, name), encoding='utf-8'):
        if l.startswith('**' + key) or l.startswith('**No reading'):
            return l.strip()
    raise SystemExit('no reading line in ' + name)


def counts(T, names):
    t = T[T.contrast.isin(names)]
    return {c: int((t.cls == c).sum()) for c in ('ahead', 'tied', 'behind')}, {c: int((t.cls16 == c).sum()) for c in ('ahead', 'tied', 'behind')}


def cell_txt(r):
    k = r.contrast[:3]
    return f'{LONG[k]} kernel, {ENC[r.model]}, q = {r.cell[1:]}: {r["mean"]:+.4f} AUC (95 percent interval {r.lo:+.4f} to {r.hi:+.4f}, Holm p {r.p_holm:.3f})'


def listing(T, names, cls):
    t = T[T.contrast.isin(names) & (T.cls == cls)]
    return '; '.join(cell_txt(r) for _, r in t.iterrows()) or 'none'


def tab(T, names):
    L = ['| contrast | encoder | q | mean | 95% interval | Holm p (8 cells) | class | Holm p (16 cells) | class (16 cells) |', '|---|---|---|---|---|---|---|---|---|']
    for _, r in T[T.contrast.isin(names)].iterrows():
        L.append(f'| {r.contrast} | {ENC[r.model]} | {r.cell[1:]} | {r["mean"]:+.4f} | [{r.lo:+.4f}, {r.hi:+.4f}] | {r.p_holm:.4f} | {r.cls} | {r.p_holm16:.4f} | {r.cls16} |')
    return L


def main():
    TA, TB = rd('t07d_A_cells.csv'), rd('t07d_B_cells.csv')
    CA, CB = rd('t07d_A_clustered.csv'), rd('t07d_B_clustered.csv')
    V, AR, TR = rd('t07d_A_validity.csv'), rd('t07d_A_artefact.csv'), rd('t07d_B_training.csv')
    PA, PB = rd('t07d_A_picks.csv'), rd('t07d_B_picks.csv')
    MB = rd('t07d_B_means.csv')
    nA = len(glob.glob(os.path.join(HERE, 'parts_stageA', 'res_*.csv')))
    fb = sorted(glob.glob(os.path.join(HERE, 'parts_stageB', 'res_*.csv')))
    D = []
    for f in fb:
        d = pd.read_csv(f)
        for _, r in d.iterrows():
            z = json.loads(r.detail)
            D.append(dict(kernel=r.method[:3], q=int(r.q), model=r.model, seed=int(r.seed), **{k: z[k] for k in ('stop_iter', 'iters_run', 'fired', 'kept_iter', 'resume_absdiff')}))
    D = pd.DataFrame(D)
    aU, aR = ['fidT200w minus fidUw', 'pqkT200w minus pqkUw'], ['fidT200w minus rbf_cv', 'pqkT200w minus rbf_cv']
    bU, bR = ['fidT800w minus fidUw', 'pqkT800w minus pqkUw'], ['fidT800w minus rbf_cv', 'pqkT800w minus rbf_cv']
    b2 = ['fidT800w minus fidT200w', 'pqkT800w minus pqkT200w']
    cAU, cAU16 = counts(TA, aU)
    cAR, cAR16 = counts(TA, aR)
    cBU, cBU16 = counts(TB, bU)
    cBR, cBR16 = counts(TB, bR)
    c2, _ = counts(TB, b2)
    rA, rB = reading('t07d_A_summary.md', 'Stage A reading'), reading('t07d_B_summary.md', 'Stage B reading')

    def one(T, cn, m, q):
        return T[(T.contrast == cn) & (T.model == m) & (T.cell == f'q{q}')].iloc[0]
    if cBU['ahead'] == 0 and cBR['ahead'] == 0:
        plain = (f'With both arms tuned on the wider grid and the training continued until the stop rule (at most 800 SPSA iterations), the quantum kernel does not gain from training. '
                 f'Against its untrained control the trained kernel ties in {cBU["tied"]} of 16 cells and loses in {cBU["behind"]}; against the CV-tuned RBF it ties in {cBR["tied"]} of 16 cells and loses in {cBR["behind"]}. No cell is ahead.')
    else:
        plain = (f'With both arms tuned on the wider grid and the training continued until the stop rule (at most 800 SPSA iterations), the trained kernel is ahead of its untrained control in {cBU["ahead"]} of 16 cells, '
                 f'tied in {cBU["tied"]} and behind in {cBU["behind"]}; against the CV-tuned RBF it is ahead in {cBR["ahead"]} of 16 cells, tied in {cBR["tied"]} and behind in {cBR["behind"]}. '
                 'This is a post hoc result on the seeds of T07c and is not a confirmed gain.')
    if AR.within_margin.all():
        plainA = 'The loss of T07c at 64 qubits (fidelity kernel) is an effect of its tuning grid: on the wider grid trained minus untrained is within plus or minus 0.005 AUC for both encoders.'
    elif not AR.within_margin.any():
        plainA = ('The loss of T07c at 64 qubits (fidelity kernel) is not an effect of its tuning grid: with both arms on the wider grid the 200-iteration kernel stays behind its untrained control, '
                  + ' and '.join(f'{r.mean_wide_grid:+.4f} AUC for {ENC[r.model]} (T07c grid: {r.mean_narrow_grid:+.4f})' for r in AR.itertuples()) + '.')
    else:
        plainA = 'The loss of T07c at 64 qubits (fidelity kernel) is within plus or minus 0.005 AUC on the wider grid for one encoder and outside it for the other (' + ', '.join(f'{ENC[r.model]} {r.mean_wide_grid:+.4f}' for r in AR.itertuples()) + ').'
    f64 = [one(TB, 'fidT800w minus fidUw', m, 64) for m in ENC]
    d64 = [one(TB, 'fidT800w minus fidT200w', m, 64) for m in ENC]
    plainB = ('After the longer training the fidelity kernel at 64 qubits is ' + ' and '.join(f'{r.cls} against its untrained control for {ENC[r.model]} ({r["mean"]:+.4f} AUC, 95 percent interval {r.lo:+.4f} to {r.hi:+.4f}, Holm p {r.p_holm:.3f})' for r in f64)
              + '; the longer training changes its test AUC by ' + ' and '.join(f'{r["mean"]:+.4f} for {ENC[r.model]} ({r.cls})' for r in d64) + ' against the 200-iteration kernel on the same grid.')
    diff16 = pd.concat([TA[TA.contrast.isin(aU + aR)], TB[TB.contrast.isin(bU + bR)]])
    diff16 = diff16[diff16.cls != diff16.cls16]
    trl = {(r.kernel, r.q): r for r in TR.itertuples()}
    at200 = D[D.stop_iter == 200].groupby(['kernel', 'q']).size().to_dict()
    conv = [f'{LONG[r.kernel]} q = {r.q}' for r in TR.itertuples() if r.converged]
    nconv = [f'{LONG[r.kernel]} q = {r.q} ({r.stop_rule_fired} of {r.runs})' for r in TR.itertuples() if not r.converged]

    def edge(P, me):
        t = P[P.method == me]
        return ', '.join(f'q = {r.q}: {r.share_any_edge:.2f}' for r in t.itertuples())

    def clus(C):
        ab, be = C[C.above0], C[C.below0]
        f = lambda t: '; '.join(f'{LONG[r.kernel]} {ENC[r.model]} {r.cell} ({r.lo90:+.4f} to {r.hi90:+.4f}{"" if (r.above0_95 or r.below0_95) else "; not at 95 percent"})' for r in t.itertuples()) or 'none'
        return len(ab), f(ab), len(be), f(be)
    ca, cb = clus(CA), clus(CB)
    mean64 = MB[(MB.q == 64) & MB.method.isin(['fidT800w', 'fidT200w', 'fidUw', 'rbf_cv'])].groupby('method').mean_auc.mean()
    L = ['# T07d: the trained circuit of T07c on a wider tuning grid (stage A) and trained longer with a stop rule (stage B)', '',
         f'**Status (14 Nov 2026): complete. Stage A: {nA} of 80 runs. Stage B: {len(fb)} of 160 trainings (80 runs, two kernel types). Validity check passed: {bool(V.valid.all())}. '
         'Independent recomputation agrees (`verify_t07d.py`, prints ALL AGREE).** A dated post hoc follow-up of `results/2026-11_trained_circuit_t07c`: designed after the T07c results were read, on the same seeds and test rows; '
         'the rules were fixed in `RUNBOOK.md` before any run of this folder. This README is written by `build_readme.py` from the aggregate files.', '',
         '## Result, read against the rules of `RUNBOOK.md`', '', rA, '', rB, '',
         f'**Stated plainly: {plain} {plainA} {plainB}**', '',
         '### Stage A: the 200-iteration parameters of T07c and the untrained control, both on the wider grid', '',
         f'- **Fidelity kernel at 64 qubits (the two cells that read behind in T07c):** ' + '; '.join(
             f'{ENC[r.model]}: trained minus untrained {r.mean_wide_grid:+.4f} AUC on the wider grid (95 percent interval {r.lo:+.4f} to {r.hi:+.4f}, Holm p {r.p_holm:.3f}, class {r.cls}), {r.mean_narrow_grid:+.4f} on the T07c grid' for r in AR.itertuples())
         + '. Angle scales picked on the wider grid at q = 64 (scale:runs): trained ' + PA[(PA.method == 'fidT200w') & (PA.q == 64)].scale_counts.iloc[0].replace(' ', ', ')
         + '; untrained ' + PA[(PA.method == 'fidUw') & (PA.q == 64)].scale_counts.iloc[0].replace(' ', ', ') + '. Where neither added scale (1/16, 1/32) is picked, the wider grid returns the kernel T07c already had; '
         'the mean CV-AUC on the training rows falls below 1/8 for both arms (`cv_grid` in the `detail` column of `parts_stageA/`).',
         f'- **Trained (200 iterations) minus untrained, 16 cells:** {cAU["ahead"]} ahead, {cAU["tied"]} tied, {cAU["behind"]} behind (Holm over the 8 cells of a kernel type, the family of T07c); with Holm over all 16 cells: {cAU16["ahead"]} ahead, {cAU16["tied"]} tied, {cAU16["behind"]} behind. Behind: {listing(TA, aU, "behind")}.',
         f'- **Trained (200 iterations) minus the CV-tuned RBF, 16 cells:** {cAR["ahead"]} ahead, {cAR["tied"]} tied, {cAR["behind"]} behind. Behind: {listing(TA, aR, "behind")}.',
         f'- **Patient-clustered 90 percent interval of trained minus untrained:** above 0 in {ca[0]} of 16 cells ({ca[1]}); below 0 in {ca[2]} ({ca[3]}). These are uncorrected statements over 16 cells.',
         '- **Validity:** ' + ' '.join(f'{r.check}: mean absolute AUC difference {r.mean_abs_auc_diff:.1e}, largest {r.max_abs_auc_diff:.4f} over {r.entries} entries (limits 1e-4 and 0.003; {"valid" if r.valid else "INVALID"}).' for r in V.itertuples()), '',
         '### Stage B: the T07c trainings continued to at most 800 iterations with the stop rule, tuned on the wider grid', '',
         f'- **Trained minus untrained, 16 cells:** {cBU["ahead"]} ahead, {cBU["tied"]} tied, {cBU["behind"]} behind (family of T07c); with Holm over all 16 cells: {cBU16["ahead"]} ahead, {cBU16["tied"]} tied, {cBU16["behind"]} behind. '
         f'Ahead: {listing(TB, bU, "ahead")}. Behind: {listing(TB, bU, "behind")}. The mean is negative in {int((TB[TB.contrast.isin(bU)]["mean"] < 0).sum())} of 16 cells (range {TB[TB.contrast.isin(bU)]["mean"].min():+.4f} to {TB[TB.contrast.isin(bU)]["mean"].max():+.4f}).',
         f'- **Trained minus the CV-tuned RBF, 16 cells:** {cBR["ahead"]} ahead, {cBR["tied"]} tied, {cBR["behind"]} behind; with Holm over all 16 cells: {cBR16["ahead"]} ahead, {cBR16["tied"]} tied, {cBR16["behind"]} behind. '
         f'Ahead: {listing(TB, bR, "ahead")}. Behind: {listing(TB, bR, "behind")}. Means range from {TB[TB.contrast.isin(bR)]["mean"].min():+.4f} to {TB[TB.contrast.isin(bR)]["mean"].max():+.4f}.',
         f'- **Longer training against the 200-iteration kernel (same grid; secondary, not read by the rule):** {c2["ahead"]} ahead, {c2["tied"]} tied, {c2["behind"]} behind over 16 cells; means from {TB[TB.contrast.isin(b2)]["mean"].min():+.4f} to {TB[TB.contrast.isin(b2)]["mean"].max():+.4f}. '
         f'Mean test AUC of the fidelity kernel at q = 64 over both encoders and the ten seeds: {mean64.get("fidT800w", float("nan")):.3f} after stage B, {mean64.get("fidT200w", float("nan")):.3f} at 200 iterations, {mean64.get("fidUw", float("nan")):.3f} untrained, {mean64.get("rbf_cv", float("nan")):.3f} for the CV-tuned RBF (`t07d_B_means.csv`).',
         f'- **Patient-clustered 90 percent interval of trained minus untrained:** above 0 in {cb[0]} of 16 cells ({cb[1]}); below 0 in {cb[2]} ({cb[3]}). Uncorrected statements over 16 cells; with no true effect about 0.8 cells are expected on each side.',
         f'- **Convergence by the rule (stop rule fired in at least 15 of 20 runs):** {", ".join(conv) or "no cell"}. Not converged: {", ".join(nconv) or "no cell"}. '
         'The rule was already met at iteration 200, so that the training was not continued, in ' + ', '.join(f'{at200.get((k, q), 0)} of 20 {LONG[k]} trainings at q = {q}' for k in ('fid', 'pqk') for q in QS)
         + '. Iterations run (median, smallest, largest): ' + '; '.join(f'{LONG[r.kernel]} q = {r.q}: {r.median_iterations:.0f}, {r.min_iterations}, {r.max_iterations}' for r in TR.itertuples()) + '.',
         '- **Held-out alignment (400 training rows the optimiser never saw):** ' + '; '.join(
             f'{LONG[r.kernel]} q = {r.q}: median gain {r.median_kta_gain:+.4f} on the training subsample, {r.median_hold_gain:+.4f} held out (ratio {r.transfer_ratio:.2f}, {r.transfer}; positive in {r.runs_hold_gain_positive} of {r.runs} runs)' for r in TR.itertuples())
         + '. By the rule of the RUNBOOK the gain transfers if the held-out median is at least half of the training-subsample median, partly if it is above 0 and below half, and does not transfer if it is 0 or below. '
         'The explanation T07c offered for its loss (the alignment gained on the 400-row subsample does not transfer) is tested here for the first time; the class per cell is given above and in `t07d_B_training.csv`.',
         '- **Movement:** ' + ('met in all 8 cells' if TR.moved.all() else 'not met in: ' + ', '.join(f'{LONG[r.kernel]} q = {r.q}' for r in TR.itertuples() if not r.moved))
         + f' (median norm of trained minus initial parameters {TR.median_norm.min():.1f} to {TR.median_norm.max():.1f}, median alignment gain {TR.median_kta_gain.min():+.3f} to {TR.median_kta_gain.max():+.3f}).',
         '- **Cells whose class differs between the two Holm families (both stages, read contrasts):** ' + ('; '.join(f'{r.contrast}, {ENC[r.model]}, {r.cell}: {r.cls} with 8 cells (Holm p {r.p_holm:.3f}), {r.cls16} with 16 (Holm p {r.p_holm16:.3f})' for r in diff16.itertuples()) or 'none') + '.', '',
         '### Tuning picks at an edge of the grid (share of 20 runs; baseline and quantum arms on the same folds)', '',
         f'- Fidelity kernel, wider grid (edges: scale 1 and 1/32): trained after stage B {edge(PB, "fidT800w")}; trained at 200 iterations {edge(PA, "fidT200w")}; untrained {edge(PA, "fidUw")}. The smallest scale 1/32 is picked in '
         f'{PB[PB.method == "fidT800w"].share_scale_smallest.max():.2f} of the runs at most (trained, stage B).',
         f'- Projected kernel, wider grid (edges: scale 1 or 1/32, multiplier 1/16 or 16): trained after stage B {edge(PB, "pqkT800w")}; trained at 200 iterations {edge(PA, "pqkT200w")}; untrained {edge(PA, "pqkUw")}. '
         f'The smallest angle scale 1/32 is still picked in {PA[PA.method == "pqkUw"].share_scale_smallest.min():.2f} to {PA[PA.method == "pqkUw"].share_scale_smallest.max():.2f} of the untrained runs and '
         f'{PB[PB.method == "pqkT800w"].share_scale_smallest.min():.2f} to {PB[PB.method == "pqkT800w"].share_scale_smallest.max():.2f} of the trained runs, so the projected kernel remains clipped at the lower edge of the angle scale even on the wider grid; this holds for both arms alike.',
         f'- CV-tuned RBF reference (nine widths, 1/256 to 16 times the default): {edge(PA, "rbf_cv (stored reference)")}.',
         '- Full counts: `t07d_A_picks.csv`, `t07d_B_picks.csv`.', '',
         '## Tables of the read contrasts', '', 'Stage A (200 iterations, wider grid):', ''] + tab(TA, aU + aR) + ['', 'Stage B (stop rule, at most 800 iterations, wider grid):', ''] + tab(TB, bU + bR) + [
         '', 'Secondary contrasts, the patient-clustered intervals and the picks are in `t07d_A_summary.md` and `t07d_B_summary.md`.', '',
         '## Limits that go with the result wherever it is cited', '',
         '- Post hoc: designed after T07c was read, same seeds 0 to 9, same test rows, and stage B continues the trainings of T07c. Seeds 0 and 1 took part in the gain selection of T07c (training alignment only). A gain found here would need fresh data; a tie or loss found here is a statement about this schedule and these grids.',
         '- One label (insurance), two encoders, about 1,896 training rows and 237 or 238 test rows per seed; about 3 percent of test rows repeat a patient across seeds, so seed-level intervals are mildly anti-conservative and the patient-clustered interval is given beside them. Noiseless simulation (statevector up to q = 12, exact bond-dimension-4 matrix product state at q = 64).',
         '- One optimiser family (SPSA with the calibrated first step 0.8), one objective (centred alignment on a 400-row training subsample), one circuit family (hardware-efficient, 2q trainable parameters). "Converged" means only that the stop rule of the RUNBOOK fired (the last 100 iterations added less than a tenth of the total alignment gain); with the decaying SPSA step this is a levelling-off of this schedule, not a proof of an optimum. Do not write "training cannot help".',
         f'- A continuation on another node follows the stored T07c training up to platform noise, not bit for bit: the objective recomputed at the stored iteration-200 parameters differs from the stored value by at most {D.resume_absdiff.max():.1e} (median {D.resume_absdiff.median():.1e}; guard limit 1e-5).',
         '- The RBF reference is the stored column of the hybrid-kernel run (nine widths, same folds, same test rows); it was not retuned here. The fidelity grid has six scales, the projected grid 54 points, the RBF grid nine; the picks at a grid edge are given above for all three.',
         '- The final feature scaling (MinMax) is fitted on training plus test features, without labels, as in T07c and identically for every arm. The cross-validated AUC that picks the scale of a trained arm is slightly optimistic, because the 400 rows used to train the parameters sit inside the validation folds; no test row is involved.', '',
         '## How the run went', '',
         '- `RUNBOOK.md` and the code were committed and pushed before any run; three dated infrastructure amendments (smoke test and timing; packed jobs because the account was at its job submit limit; a stall and its fix). No rule, threshold, grid or seed changed after an output existed.',
         '- Smoke test: job 29106815 (seeds 18 and 19 at q = 4, outside the design).',
         '- First production submission (jobs 29107429 to 29107497): 16 stage-A runs were written, then every process stalled in a Python import after a file of the shared working tree was edited by other work (amendment 3). The jobs were cancelled by id and resubmitted with the compiled Python files kept on the node (jobs 29111658 to 29111667).',
         '- Three further infrastructure events, none of which changed a result: job 29111666 (stage B, q = 64, RAD-DINO seeds 0 to 4) ran on node2603 without starting its script and was replaced by 29112951, which did the same on node2300 and was replaced by 29114263 (both nodes still held stalled processes of the first submission); 29114263 was preempted once and continued from its checkpoints; the aggregation job 29114264 stalled on node1301 and was replaced by 29125769, which wrote the tables and ran `verify_t07d.py` (ALL AGREE).',
         '- The stage-A tables were first written by job 29115000 when stage A was complete and stage B was still running; the final tables of both stages come from job 29125769.', '',
         '## Files', '',
         '- Design, rules, amendments: `RUNBOOK.md`. Commands, environment, seeds: `REPRODUCE.md`.',
         '- Stage A: `t07d_A_summary.md` (reading and all tables), `t07d_A_cells.csv` (contrast cells with mean, interval, p, Holm p for both families, class), `t07d_A_clustered.csv` (patient-clustered intervals, 90 and 95 percent), `t07d_A_validity.csv`, `t07d_A_artefact.csv` (the rule for the fidelity kernel at q = 64), `t07d_A_picks.csv`, `t07d_A_means.csv`, per-run rows in `parts_stageA/` (80 files).',
         '- Stage B: `t07d_B_summary.md`, `t07d_B_cells.csv`, `t07d_B_clustered.csv`, `t07d_B_training.csv` (stop rule, convergence, movement, held-out alignment per cell), `t07d_B_curve.csv` (mean alignment gain on the training subsample and on the held-out rows by iteration), `t07d_B_picks.csv`, `t07d_B_means.csv`, per-run rows and alignment curves in `parts_stageB/` (160 files each).',
         '- Code: `run_t07d.py`, `aggregate_t07d.py`, `verify_t07d.py`, `build_readme.py`, `t07d_job.sbatch`, `t07d_post.sbatch`, `t07d_smoke.sbatch`, `submit_all.sh`, `tasks_small.tsv`, `tasks_q64.tsv`.',
         '- `checksums.md5`: `md5sum -c checksums.md5` from this folder.', '',
         'Aggregates only; nothing per row is in this folder. Parameters, checkpoints, logs and per-row scores stay on the cluster outside the repository.', '',
         'Scope to attach wherever this result is cited: insurance label; MedSigLIP v2 and RAD-DINO; seeds 0 to 9 (those of T07c); noiseless simulation; SPSA with calibrated first step 0.8, at most 800 iterations with the stop rule of the RUNBOOK; alignment objective on 400 training rows; hardware-efficient circuit with 2q trainable parameters; wider tuning grid (angle scales 1 to 1/32, projected-kernel multipliers 1/16 to 16); post hoc.']
    t = '\n'.join(L) + '\n'
    assert chr(0x2014) not in t and 'nan' not in t.replace('nant', ''), 'a dash or a missing number in the README'
    with open(os.path.join(HERE, 'README.md'), 'w', encoding='utf-8') as f:
        f.write(t)
    print('wrote README.md', len(L), 'lines')


if __name__ == '__main__':
    main()
