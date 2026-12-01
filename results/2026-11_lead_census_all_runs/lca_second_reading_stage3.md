# Second reading of the seven stage 3a reader specifications (G8-01 to G8-07)

Reviewed: `lca_work/lca_readers_stage3.json` (md5 `1013628b87f60e0f03ba109693577a0e`, the one pinned in `lca_advantages.py` line 649 and in amendment 8),
its duplicate check G8-D01, its lists `covered` and `not_read`, and `lca_work/lca_reading_units_stage3.json` (30 units).
Read only, on the laptop, Python standard library, one table at a time. The `where` filters, templates and maps were applied with a
standard-library copy of the interpreter rules (`as_text`, `render`, `keep`, `new_parts` of `lca_advantages.py`): the row count after `where`
equals `rows_qualify` for all seven readers (2,160 and six times 1,440; 10,800 rows), every rendered arm and comparator has a `models` entry,
no map raises on a qualifying row, and the md5 of the seven tables equals the pinned one (7 of 7). The checksum files of the two folders
verify (35 of 35 and 110 of 110).
This review reports structure only: no difference, no p value and no reading of any contrast is copied here.
Not opened: `lca_audit/G8.md` and `lca_work/lca_deviations_3a.md` (the first auditor's own notes), and no folder named favourable_regime_large_q.

Scripts (all in `lca_review3a/`): `common.py`, `describe.py`, `headers.py`, `check_basic.py`, `check_keys.py`, `check_dups.py`, `check_dups_detail.py`,
`check_dups_count.py`, `check_dups_cases.py`, `check_misc.py`, `check_stage1_same_rule.py`, `check_recompute.py`, `check_recompute_pool.py`; their
outputs are `out_basic.txt`, `out_keys.txt`, `out_dups.txt`, `out_dups_detail.txt`, `out_misc.txt`, `out_recompute.txt`.

## Number of findings

| Check | Findings | Readers concerned |
|---|---|---|
| 1. Sign of the difference | 0 | none (10,800 of 10,800 rows verified on stored means and again from the per-seed tables) |
| 2. Sides | 0 | none |
| 3. p value, interval, stored Holm | 0 | none |
| 4. Number of seeds | 0 | none |
| 5. Row counts and double reads | 3 | G8-01 (rule joins 33 rows of other fits); G8-03 and G8-04 (1 row each); G8-02 to G8-07 against the stage 1 reader of the first run (two rules on one line) |
| 6. Keys | 0 | none (10,800 rows land where amendment 8, point 2, says) |
| 7. Class against evidence | 0 on side, role, class, weighting, tuning; 2 on the wording of notes | G8-02 to G8-07 (note); G8-01 and its 24 units (note) |
| 8. Reading kinds and data units | 0; 2 doubts | G8-03, G8-04, G8-06, G8-07 (kind of rows of other candidate sets and of first-run grids); G8-01 (rows of Grid(0, 0)) |
| 9. Tables not read | 2 | `not_read` and `covered` of the finding-label folder: six `tuning_summary` tables hold model means; four tables not listed |
| 10. Flags | 0 | none |

## Check 1. Sign of the difference

Findings: none. `delta_sign` is 1 in all seven readers and the stored difference is the model written as the arm minus the model written as the comparator.

- On the stored means: `delta_mean` equals `first_mean` minus `second_mean` (1e-9) in 2,160 of 2,160 qualifying rows of G8-01 and in 1,440 of 1,440
  of each of G8-02 to G8-07 (10,800 of 10,800); also in every row of the seven files (6,300 of 6,300 and six times 1,800 of 1,800).
- From the per-seed tables, without the stored means (`check_recompute.py`, `check_recompute_pool.py`): the stored difference equals the mean over
  seeds of (score of `first` minus score of `second`) in 10,800 of 10,800 rows. G8-01: quantum pick from `picks.csv` of the folder, RBF rows from
  `2026-11_bands_two_repetition_widegrid/all_results.csv` (1,440 of 1,440), best of ten from the candidates in `2026-11_bands_tuned_quantum/all_results.csv`
  and `holdout_all_results.csv` (720 of 720). G8-02 to G8-07: `{arm}_[holdout_|pooled20_]all_results.csv` (1,440 of 1,440 each), the best candidate
  recomputed per seed as the first maximum of the inner-CV F1.
- Scripts that write the tables. Edges table: `2026-11_bands_two_repetition_widegrid/analyze.py` line 179 (`d = pa_ - pb_`, `pa_` the first model) and
  lines 182 to 184 (`delta_mean=d.mean()`), called by `2026-11_bands_two_repetition_edges/analyze.py` line 314 with the families of lines 237 to 247
  (pick of the grid first). Finding-label tables: `2026-11_two_repetition_finding_labels/analyze.py` line 389 (`d = c['a'] - c['b']`) and line 394, with
  the contrasts of `2026-11_two_repetition_finding_labels_widegrid/analyze.py` lines 56 to 60 (first model, second model).

## Check 2. Sides

Findings: none.

- Every qualifying row has a two-repetition fidelity kernel SVM as `first` (`r2_k0j0` to `r2_k3j0`; `r2_tuned`, `r2_g1`, `r2_C1`) and a classical model
  as `second` (`rbf_wide`, `rbf_rep`, `best:pool`; `svm_rbf_cv`, `rbf_g1`, `best:pool`, `best:pca`, `best:full`): 0 of 10,800 rows otherwise; no model
  entry is unused.
- Rows left out by `where`. G8-01 (4,140 rows): DW-q 720 and DE-q 540 are quantum against quantum; DW-rbf 720 is classical against classical;
  R-rbf, U-rbfw and U025-rbfw (720 each, 2,160) are quantum against classical at cell level and are the declared copies of G8-D01 (verified, check 5).
  G8-02 to G8-07 (360 rows each): DG-q 180 (quantum against quantum), DG-rbf 180 (classical against classical).
- No other quantum against classical row at cell level is left out. The edges table is partitioned exactly: read 2,160, duplicate check 2,160,
  in both 0, in neither 1,980 (the three families named above).
- Both sides of a row are over the same seeds and the same test rows: the analysis asserts it per unit (`Boot.weights`,
  `2026-11_two_repetition_finding_labels/analyze.py` lines 297 to 306; `2026-11_bands_tuned_quantum_widegrid/analyze.py` lines 316 to 325;
  `2026-11_bands_two_repetition_edges/analyze.py` line 229).

## Check 3. p value, interval, stored Holm

Findings: none.

- p: column `p_signflip_two_sided`; the function is `signflip_two` of `2026-11_bands_holm/analyze.py` lines 56 to 65 (all 2^n sign assignments, two-sided
  on the mean), reached through `2026-11_bands_two_repetition_widegrid/analyze.py` line 184 and `2026-11_two_repetition_finding_labels/analyze.py`
  lines 82 and 396. Exact, not sampled, also for the pooled tables (2^20 assignments). On numbers: the stored p is a whole multiple of 1 / 2^n_seeds
  in 10,800 of 10,800 rows, and equals the p recomputed from the per-seed differences in 7,200 of 7,200 rows with 10 seeds (1,440 of G8-01, 1,440 of
  each of G8-02, G8-03, G8-05, G8-06). `p_kind` "two" is right.
- Interval: `two_lo90`, `two_hi90` are the two-level 90 percent bootstrap (seeds and patient clusters, 2,000 resamples, `RandomState(0)`):
  `Boot.intervals`, `2026-11_bands_tuned_quantum_widegrid/analyze.py` lines 346 to 348 and `2026-11_two_repetition_finding_labels/analyze.py` lines 338 to 342.
  The finding-label tables also store `clu_*` and `nb_*` intervals; the readers take the same pair as the stage 1 reader. Lower end not above upper end,
  and the stored difference inside the interval, in 10,800 of 10,800 rows.
- Stored Holm: `p_holm_family`. G8-01: over the 15 cells (3 encoders x 5 q) of one family and grid within one seed set, preprocessing arm and metric
  (`2026-11_bands_two_repetition_widegrid/analyze.py` line 187; the family name carries the grid, edges `analyze.py` lines 241 to 246); recomputed from
  the stored p over exactly these groups it equals the column in 2,160 of 2,160 rows (and not over a family without the grid). G8-02 to G8-07: over
  the 15 cells of one contrast and label within the table and metric (`2026-11_two_repetition_finding_labels/analyze.py` line 398); 1,440 of 1,440 each.
  The notes of the readers say this.

## Check 4. Number of seeds

Findings: none. Column `n_seeds` in all seven readers. G8-01: 10 for `s0_9` (720 rows) and `s10_19` (720), 20 for `pooled20` (720).
G8-02, G8-03, G8-05, G8-06: 10 (1,440 each). G8-04, G8-07: 20 (1,440 each). The seed lists are `range(10)`, `range(10, 20)`, `range(20)`
(`2026-11_bands_tuned_quantum_widegrid/analyze.py` line 35; `2026-11_two_repetition_finding_labels_widegrid/analyze.py` line 45).

## Check 5. Row counts and double reads

Row counts: `rows_in_file` and `rows_qualify` are right for all seven readers. No row is read by two readers (seven different files; no reader of
stage 2 or 2b reads any of them). G8-D01: 2,160 copy rows, 2,160 with a counterpart, 2,160 identical to 1e-9, and identical to 1e-12 in both means,
difference, p, interval and stored Holm; the 540 original rows are each met by 4 copies (one per grid). The copies are copies, all of them
(sources: edges `RUNBOOK.md` lines 93 to 96, edges `analyze.py` lines 242 to 243 with `q_rep`, `rbf_rep`, `qsvm_bal`, `rbf_wide` from the unit rows of the wide-grid run).
`same_fits_as` empty: right. No qualifying row has both sides stored in a first-run folder: the quantum side of every qualifying row is fitted in the
run (edges `run.py` lines 109 to 125, only the quantum arm; finding-label `run.py` line 217, both arms at every grid point). 162 rows of G8-01 and
252, 231 and 177 rows of G8-05, G8-06 and G8-07 equal a stage 1 row of the same key and number of seeds to 1e-9; they are refits whose numbers came
out the same, which amendment 3, point 4, counts as new readings.

### Finding 5a. G8-01: the within-file rule joins 33 rows that are other fits

- Reader, file: G8-01, `2026-11_bands_two_repetition_edges/cells.csv`; evidence in `picks.csv` of the same folder.
- What is wrong: `same_fits_within` is true and the note says "A grid that does not move the pick repeats the row of the grid before (same fits)".
  The rule the interpreter applies (same cell key without the line, same n, difference equal to 1e-9, `lca_advantages.py` lines 825 to 832) joins 333
  rows to an earlier row. For 300 of them an earlier row of the same family, cell and seed set has the same picked point (C, bandwidth) in every seed:
  true repeats. For 33 rows no earlier row has the same fits: the larger grid moved the pick in one seed (1 of 10, or 1 of 20 in the pooled rows) and
  the mean came out exactly equal. All 33 are F1 rows; the AUC row of the same fits is kept in all 33 cases, so one set of fits is a duplicate in one
  metric and a reading in the other. By amendment 3, point 4, a new fit whose numbers come out the same is a new reading, not a duplicate.
- Evidence: 42 rows are joined to a row with another picked point (14 cases x the three families W-rbf, Wq-rep, W-pool); in 9 of them (3 cases)
  another earlier grid has the same pick in every seed, so these 9 are repeats attributed to the wrong row; 33 rows (11 cases) remain. In 27 of the 42
  the stored bootstrap interval differs from that of the row they are joined to (the per-row predictions differ), in 15 every stored statistic is equal.
  Cases (keys only):

| seeds_set | prep | encoder | q | grid of the row | grid it is joined to | rows | earlier grid with the same pick in every seed | seed whose pick moved |
|---|---|---|---|---|---|---|---|---|
| s0_9 | train_only | medsiglip-v2 | 6 | k3j0 | k2j0 | 3 | none | 3 |
| s0_9 | transductive | rad-dino | 11 | k2j0 | k1j0 | 3 | none | 8 |
| s10_19 | train_only | rad-dino | 8 | k1j0 | k0j0 | 3 | none | 16 |
| s10_19 | train_only | medsiglip-v2 | 6 | k2j0 | k1j0 | 3 | none | 19 |
| s10_19 | train_only | rad-dino | 8 | k2j0 | k0j0 | 3 | k1j0 | 16 |
| s10_19 | train_only | medsiglip-v2 | 6 | k3j0 | k1j0 | 3 | k2j0 | 19 |
| s10_19 | transductive | rad-dino | 8 | k1j0 | k0j0 | 3 | none | 16 |
| s10_19 | transductive | rad-dino | 8 | k2j0 | k0j0 | 3 | k1j0 | 16 |
| s10_19 | transductive | medsiglip-v2 | 4 | k3j0 | k2j0 | 3 | none | 18 |
| s10_19 | transductive | medsiglip-v2 | 6 | k3j0 | k2j0 | 3 | none | 19 |
| pooled20 | train_only | medsiglip-v2 | 6 | k3j0 | k2j0 | 3 | none | 3 |
| pooled20 | transductive | rad-dino | 8 | k1j0 | k0j0 | 3 | none | 16 |
| pooled20 | transductive | rad-dino | 11 | k2j0 | k1j0 | 3 | none | 8 |
| pooled20 | transductive | medsiglip-v2 | 6 | k3j0 | k2j0 | 3 | none | 19 |

- Beside it, no effect in this table: the interpreter gives the rows of a JSON reader no fits group (`read_spec` passes none; the stage 1 rows of this
  line carry the seed set, `lca_advantages.py` line 432), so a row of `s10_19` could be joined to a row of `s0_9` (both n = 10). 0 of the 333 pairs
  are of that kind. W-rbf and Wq-rep share a cell key; 0 of 720 such pairs on one grid and seed set have an equal difference (the two RBF picks differ
  in some seed in all 720).
- How sure: certain (counts from `check_dups.py`, `check_dups_count.py`, `check_dups_cases.py`).

### Finding 5b. G8-03 and G8-04: one row each joined to a row of another classical fit

- Reader, file: G8-03 `train_only_holdout_cells.csv`, G8-04 `train_only_pooled20_cells.csv`; evidence in `train_only_holdout_all_results.csv` and
  `train_only_pooled20_all_results.csv`.
- What is wrong: the row T-best-full, AUC, No Finding, vit-b32-timm, q 16 is joined to the row T-best of the same cell (same key, same n, difference
  equal to 1e-9), but `best:pool` and `best:full` are different candidates in 1 seed (of 10, of 20): the `picks` columns of the two rows differ, the
  stored interval differs, the difference is equal only to the tolerance. Another fit with the same mean: a reading, not a duplicate.
- Everything else the rule joins in the six finding-label tables is the same fits on both sides in every seed (quantum pick from the unit rows,
  best candidate recomputed per seed): 776 of 778 pairs (G8-02: 140 of 140; G8-03: 138 of 139; G8-04: 114 of 115; G8-05: 138 of 138; G8-06: 134 of 134;
  G8-07: 112 of 112). They are T-best-full equal to T-best (the best of ten is a full-embedding candidate in every seed), and G1-best or G1-rbf equal to
  T-best or T-rbf (the final grids pick the point of the first-run grids on both sides).
- How sure: certain.

### Finding 5c. One line, two rules: the stage 1 reader of the first run keeps what G8-02 to G8-07 drop

- Reader, file: G8-02 to G8-07 against the stage 1 reader of `2026-11_two_repetition_finding_labels/{cells,holdout_cells,pooled20_cells}.csv`
  (`lca_advantages.py` lines 250 to 268).
- What does not match: the stage 1 declarations (`lca_readers_stage2.json`, key `stage1.declarations`) hold no `same_fits_within` for the three
  first-run tables, so rows that repeat fits inside them stay counted; the same kind of row is dropped in the six new tables. The rule of G8-02 to
  G8-07 applied to the stage 1 reading would join 122, 112 and 96 rows (330; T-best-full after T-best 246, Tb-rbf after T-rbf 42, Tb-best after T-best 42);
  in the new tables it joins 778. The two runs of the line "two-repetition finding labels" are therefore not read like for like in count 1.
- This is not an error inside the seven specifications (their declaration follows amendment 3, point 4); it is reported for the owner to decide.
- How sure: certain on the counts (`check_stage1_same_rule.py`); whether the stage 1 reader should change is a decision, not a fact.

## Check 6. Keys

Findings: none. Keys were built as `new_parts` builds them (line, label, encoder, cell, preprocessing arm, quantum role, comparator role, metric) and
compared with the 1,640 keys that exist before stage 3a on the two lines: the stage 1 readers of `2026-11_two_repetition_finding_labels` and of
`2026-11_bands_two_repetition_widegrid` (their Python rules copied), and the stage 2 and 2b readers on the same lines (G5-54, G5-60, G5-66 of the
parent band run, and the means-only readers of the feature-map screens).

| Reader | Rows on a key that exists | Rows on a key that does not exist | What amendment 8, point 2, asks |
|---|---|---|---|
| G8-01 | 2,160 (120 keys) | 0 | every row a further reading of an existing cell |
| G8-02, G8-03, G8-04 | 0 | 1,440 each | `train_only`: cells that did not exist |
| G8-05, G8-06, G8-07 | 960 each (medsiglip-v2, rad-dino) | 480 each (vit-b32-timm) | transductive: shared encoders existing, third encoder new |

- Line names are the existing ones. Labels: "insurance", and the six finding names exactly as the first run writes them. Encoders: `medsiglip-v2`,
  `rad-dino`, `vit-b32-timm` as written in the first runs. Cells: `q4`, `q6`, `q8`, `q11`, `q16` on both lines, the same five as the first runs.
  Metric: `f1`, `auc` as in the first runs.
- Variant. Band line: the first band runs write `train_only` and `transductive` (wide-grid run) and `transductive` (parent run, G5-54, G5-60, G5-66);
  G8-01 writes `{prep}` with the same two values. Finding-label line: the first run writes the empty variant; G8-05 to G8-07 write the empty variant,
  G8-02 to G8-04 write `train_only`.
- Roles. Band line: `r2_k0j0` to `r2_k3j0` have the role "r2 tuned" (the role of `r2_wide` and `r2_rep`), `rbf_wide` and `rbf_rep` "tuned RBF SVM",
  `best:pool` "best classical model". Finding-label line: `r2_tuned` and `r2_g1` "r2 tuned", `r2_C1` "r2_C1", `svm_rbf_cv` and `rbf_g1` "svm_rbf_cv"
  (the spelling of the stage 1 reader of this line), `best:*` "best classical model". Each matches section 4 (a grid width or a candidate set does not
  make a new cell).
- Protocol strings: 24 for G8-01 ("edges run, {seeds_set}/{prep}/grid {grid}", 90 rows each), one per finding-label reader; none equals a protocol of
  a first-run reader, and inside one protocol, arm, comparator and metric no cell occurs twice (15 cells per family of G8-01, 90 per family of the others).
- No row group lands on the wrong side.

## Check 7. Class against evidence

Findings on side, role, kind, weighting, tuning, comparator class: none. The class each comparator name gives by the name rule equals the class
stated (33 of 33 entries). What the cited lines show:

- Quantum arms, G8-01: `run.py` line 52 (nine bandwidths), lines 109 to 125 (the unit, fits through `edge_fits.py`), `edge_fits.py` line 48
  (`SVC(kernel='precomputed', class_weight='balanced', max_iter=max_iter)`, every fit started with `max_iter` -1 at line 93); pick by first maximum of the inner-CV F1
  on Grid(k, 0), edges `analyze.py` lines 110 to 123. Tuned, weighted, pure quantum, kernel not divided by its trace
  (`2026-11_bands_two_repetition/run.py` lines 91 to 100). No pick rests on a stopped or capped fit (`picks.csv`: 0 of 2,400).
- Quantum arms, G8-02 to G8-07: `run.py` line 217 through `edge_fits.py` line 48. `r2_tuned`: pick on the final 63-point grid (`grids.json`, 7 C x 9
  bandwidths). `r2_g1`: pick on the 30 points of the first-run grid (`analyze.py` lines 71 and 317), tuned. `r2_C1`: the single point C = 1, beta = 1
  (`analyze.py` line 318): untuned, as the entry says (`tuned` 0), class-weighted. No pick rests on a stopped or capped fit (0 of 1,800 units per
  classifier and arm).
- Is every comparator fitted with class weights: yes. RBF SVMs: `edge_fits.py` line 49 (G8-02 to G8-07) and
  `2026-11_bands_tuned_quantum_widegrid/run.py` line 100 (stored fits of G8-01), `class_weight='balanced'`. Candidates of the best classical model:
  `2026-11_method_best_classical/run.py` lines 80, 82, 83 (class weights), 104 (balanced sample weights, gradient boosting), 45 to 62 (minority class
  oversampled to parity, perceptron); amendment 3, point 7, counts these as class-weighted.
- Is `rbf_g1` a tuned model: yes. It is the first maximum of the inner-CV F1 over the 20 points C in {0.01 to 100} x gamma in {scale, 0.01, 0.1, 1}
  (`analyze.py` lines 71, 149 to 153, 317), a subset of the fits of the run. Class "tuned or matched classical" is right.
- Candidate sets. G8-01, `best:pool`: the ten stored candidates of `2026-11_bands_tuned_quantum` (five on the PCA features of the same preprocessing
  arm, the RBF member being the tuned RBF SVM on the 20-point grid, `run.py` lines 313 to 324; five on the full embedding, line 354), best by inner-CV F1,
  PCA before full (`2026-11_bands_two_repetition_widegrid/analyze.py` lines 132 to 146). Recomputed from those rows: difference and `picks` column in 720 of 720.
  G8-02 to G8-07: `best:pca` = logistic regression, random forest, gradient boosting, perceptron on the PCA features (fitted in the run, `run.py`
  line 244) plus `rbf_g1` as the RBF member (`analyze.py` lines 350 to 358; `pca:svm_rbf` equals `rbf_g1` in 1,800 of 1,800 units per arm, and is the
  same point as the wide-grid `svm_rbf_cv` in 1,099 and 1,069 of them); `best:full` = the five candidates on the full embedding (rows identical to
  the first-run rows for the two shared encoders in 1,200 of 1,200 per arm; fitted in the run for vit-b32-timm, `run.py` lines 285 to 286);
  `best:pool` = the ten. The wide-grid RBF SVM is not a candidate of any of the three sets. Class "best tuned classical set": right (every candidate
  is tuned by a grid search).
- `svm_rbf_cv (wide grid)` of G8-01 and `svm_rbf_cv (stored grid)`: stored rows of the wide-grid run, not refitted (edges `run.py` line 14, `analyze.py`
  lines 9 to 13); the per-seed rows of `2026-11_bands_two_repetition_widegrid/all_results.csv` reproduce the differences in 1,440 of 1,440 rows.

### Finding 7a. Note of G8-02 to G8-07: "every model is fitted in this run with no iteration cap"

- What is wrong: the sentence holds for the two SVM arms (through `edge_fits.py`). The four PCA candidates, and the full-embedding candidates of
  vit-b32-timm, are fitted by the unchanged script of the reported experiment (`2026-11_method_best_classical/run.py`): logistic regression with
  `max_iter=5000` (line 80), perceptron with `max_iter=500` and early stopping (lines 62 to 63). Wording only; no field of the readers depends on it.
- How sure: certain.

### Finding 7b. Note of G8-01 and its 24 units: the best classical model is not a fit of the wide-grid run

- What is wrong: the note ("the tuned RBF SVM and the best classical model are the stored fits of the wide-grid run") and the units
  (`what_differs_from_the_first_reading`) place the best classical model in the wide-grid run. Its ten candidates are the stored fits of
  `2026-11_bands_tuned_quantum` (edges `RUNBOOK.md` lines 95 to 96), which the wide-grid run read too. The `models` entry of `best:pool` says it
  correctly. Wording only.
- How sure: certain.

## Check 8. Reading kinds and data units

Findings: none. Two doubts.

- Reading kinds against amendment 8, point 2. G8-01: `s0_9` and `s10_19` "wider or other tuning grid, or refit, of the same units" (1,440 rows),
  `pooled20` "pooled seeds" (720). G8-02: first seed set 720, other candidate set 360, sensitivity selection 360. G8-03: other seeds 720, 360, 360.
  G8-04: pooled 720, 360, 360. G8-05: refit 480 and stored grids computed again 240 (shared encoders), first seed set 240 and sensitivity selection 120
  (third encoder), other candidate set 360. G8-06: the same with "other seeds or splits" 240 for the third encoder. G8-07: pooled 720, other
  candidate set 360, stored grids computed again 240, sensitivity selection 120. Each agrees with the amendment and with which keys exist (check 6).
- Data units: the 30 units are exactly the 30 reading groups (file and protocol) of the seven readers. Seeds: 0 to 9, 10 to 19, 0 to 19 as the
  scripts define them (check 4). Pooled: the pooled difference equals the mean of the differences of the two seed sets in 2,100 of 2,100 rows of the
  edges table and in 1,800 of 1,800 rows per preprocessing arm of the finding-label tables, as the units say; no new fit. Unit names are those of
  amendment 6 (all six exist in `lca_reading_units.json`; the finding-label units carry the names of the first-run units, so the same seeds are the
  same data). Overlap of the two seed sets: `2026-11_scale_v3_seeds10to19/RUNBOOK.md` lines 188 to 194, as cited. README quotes are at the cited lines.

### Doubt 8a. Rows of the pooled and hold-out tables that carry another kind

- G8-04 and G8-07 give "pooled seeds" to 720 of their 1,440 rows; the rows against another candidate set (360) and on the first-run grids (360)
  carry those kinds although they also pool 20 seeds. G8-03 and G8-06 do the same for seeds 10 to 19. A map holds one kind per row; the precedence
  is that of the stage 1 reader of the first run (`lca_advantages.py` line 266). The data units of these groups say pooled or seeds 10 to 19, so
  the related readings are not affected; `lca_census.py` line 330 (status "lead in a pooled reading only") reads the kind, not the unit.
- How sure: a doubt (consistent with stage 1, not stated in amendment 8).

### Doubt 8b. G8-01, rows of Grid(0, 0)

- Grid(0, 0) is the 42-point grid of the wide-grid run fitted again (edges `RUNBOOK.md` lines 79 to 80). Stage 1 calls the analogous rows of the
  wide-grid table "stored grids computed again" (family R-rbf) and G8-05 to G8-07 do so for the G1 rows; G8-01 gives the 360 non-pooled rows of
  Grid(0, 0) the general kind, and their units "sensitivity check" where `lca_reading_units.json` writes "same data computed again" for a stored
  grid fitted again (for example stage 0 of the scale wide-grid table). Amendment 8 fixes the general kind for every row, and no count separates
  the two kinds.
- How sure: a doubt.

## Check 9. Tables not read

Every CSV of the two folders was opened for its columns (18 and 87 files) and matched against the readers and the `not_read` list. Cell-level contrasts of a quantum model against a classical model are
stored only in the seven tables that are read. `recount_check.csv` of the finding-label folder repeats cell-level differences (a recount beside the
table value, 5,934 of 5,934 agree): a check, listed as such. The edges folder holds no table of means without a difference (`picks.csv`,
`picks_without_stopped.csv` and the F1 columns of `repro_check.csv` are quantum only). All 17 unread tables of the edges folder are listed.

### Finding 9a. Six `tuning_summary` tables hold the mean of both sides without a difference; `not_read` and `covered` say they do not

- Files: `2026-11_two_repetition_finding_labels_widegrid/{train_only,transductive}_[holdout_|pooled20_]tuning_summary.csv` (written by `analyze.py`
  lines 362 to 383).
- What is wrong: `not_read` describes them as "shares of picks, verdict counts and fold signatures; no model means", and `covered.check` states
  "no table of the two folders stores means without a difference". Each of the six tables holds, per label and for all labels, the mean test F1 of
  three quantum models (`r2_tuned`, `r2_g1`, `r2_C1`) and three classical models (`svm_rbf_cv`, `rbf_g1`, `svm_rbf_bal`): item `mean_test_f1_all_cells`
  (42 rows per table: 7 label groups x 6 classifiers) and item `mean_test_f1` (28 rows). No difference is stored. Both sides are over the same units
  (150 per label in a seed set and 300 in the pooled tables; 900 and 1,800 for all labels).
- Level and coverage: the rows pool the 15 cells of a label (or all 90). Of the nine pairings of a label, three are read at cell level by G8-02 to
  G8-07 (T-rbf, C1-rbf, G1-rbf); six exist only at this pooled level: the three with `svm_rbf_bal` (the RBF SVM at C = 1, which no cell table pairs)
  and three cross pairings (`r2_tuned` with `rbf_g1`, `r2_g1` with `svm_rbf_cv`, `r2_C1` with `rbf_g1`). Under rule L of `SPEC.md` a pairing stored
  only at a pooled level is the case that needs a decision; the precedent of stage 2b lists such a table as "not read (pooled level), open point" with
  its pairings counted (`model_means.csv` of the band wide-grid folders). The first-run table of the same kind
  (`2026-11_two_repetition_finding_labels/tuning_summary.csv`) is named in no reader file either.
- How sure: certain on what the tables hold; whether a means-only reader with `pooled_cell` 1 is due is the owner's decision.

### Finding 9b. Four tables of the finding-label folder are in no list

- `answer_counts.csv` (numbers of labels by word), `node_families.csv`, `task_nodes.csv`, `smoke_fit_times.csv`. None holds a model mean or a
  difference. Completeness of `not_read` only: of the 87 CSV files of the folder 6 are read, 77 are listed and these 4 are in no list.
- How sure: certain; no effect.

## Check 10. Flags

Findings: none.

- `label_kind` "real": the insurance label (administrative) and six CheXpert finding labels of MIMIC-CXR.
- `earlier_files` 0, `mixed_files` 0: encoders `medsiglip-v2` (`medsiglip-448-embeddings-v2`), `rad-dino`, `vit-b32-timm` as registered by
  `2026-11_rerun_v2/run.py` lines 58 to 60; no row on the mixed MedSigLIP folder.
- `full_size_mimic` 1: exact fidelity kernel, real labels, training rows per unit 1,895 to 1,897 (insurance) and 1,788 to 1,897 (finding labels,
  after the uncertain rows are dropped; the same sizes as the first run, which stage 1 flags 1).
- `run_status` "post hoc": edges `README.md` line 3 and `RUNBOOK.md` line 10 ("post hoc sensitivity analysis, not confirmatory"); finding-label
  `README.md` line 3 and `RUNBOOK.md` line 10 ("Status: post hoc").
- `runbook_before_run` "yes": both `RUNBOOK.md` line 3 ("committed and pushed before the first production job") and both `README.md` lines 3 to 4.
- `first_commit_unix` equals `lca_work/stage3_files.txt` for the seven files.

## What I could not check

1. The bootstrap intervals themselves: they need the per-row predictions on the cluster. Checked only that the columns are the two-level interval
   in the scripts and that every stored difference lies inside its interval.
2. The exact p of the 3,600 rows with 20 seeds (2^20 assignments per row is too slow here): checked only that each is a whole multiple of 1 / 2^20
   and that the stored Holm column follows from the stored p.
3. Commit order and times (runbook pushed before the first job, tables of seeds 0 to 9 frozen before seeds 10 to 19, `first_commit_unix`): no
   git history here; the flags rest on what the README and RUNBOOK files say.
4. `lca_advantages.py` itself was not run (it needs pandas and the whole tree in memory); the rules of its interpreter were copied. The duplicate
   counts of check 5 are what those rules give for each reader alone, before any other step of the census.
5. Whether the 15 joined rows of finding 5a whose stored statistics are all equal have identical per-row predictions: the picked point differs,
   the predictions are on the cluster.
6. The private stores named in the scripts (that the stored comparator fits are read from the stores of the wide-grid run and of
   `2026-11_bands_tuned_quantum`): confirmed only through the tracked per-unit tables, which reproduce every difference.


---

# Second reading of the stage 3b readers (G9-M01 to G9-M20)

Independent second reader, 21 Nov 2026. Structure only: no direction, no count of pairings ahead or behind, no list of
differences. A number appears only as evidence of a structural point (rows, cells, units, gaps between two ways of
computing one quantity).

Reviewed: `lca_work/final_prep/lca_readers_stage3b.json`, md5 `43becfe02aba2e2b484692589def90ac` (20 readers, lists
`covered` and `not_read`). Interpreter: `lca_work/lca_advantages.py`, functions `as_text`, `render`, `keep`, `read_spec`
(identical to the committed `lca_advantages_stage3a.py` in that section, checked with diff). All checks ran with the
Python standard library (`python3 -I`), with a copy of the interpreter logic in `rs.py`; pandas was not used.
The auditor's notes `lca_audit/G9.md` were not opened before sections 1 to 3 were written (see section 5).

Files changed while I was reading (times of this laptop): `lca_work/lca_readers_stage3.json` and
`lca_work/lca_reading_units_stage3.json` were overwritten by the corrected copies at 14:09:28;
`lca_work/lca_advantages.py` changed at 14:09:58 and 14:20:24; `lca_work/lca_repeat_facts.csv` at 14:13:57 and
14:20:13. Each finding says which version it refers to where that matters.

## 1. Table: check, findings, readers concerned

| Check | Findings | Readers concerned |
|---|---|---|
| 1. Items, units, seeds | Items, units and n are right in all 20 readers; no item read twice inside a table. One overlap between two pooled readings of different readers (F1). | F1: M04, M05, M06 against M07, M09, M11 |
| 2. Sides, roles, weights, tuning, classes | No finding. Every cited script line checked; every comparator class equals the class its written name gives. | none |
| 3. Pairings formed, sign | No finding. 63, 84, 96 or 48 pairings as written; difference is quantum mean minus classical mean. | none |
| 4. Pooled copies | Set aside: 498 of 498 confirmed on numbers, none on the wrong side. Counted: none is held by a cell table of its own folder; three groups have a cell-level counterpart in another run that the later run refits (F2). | F2a: M17 to M20; F2b: M04, M05, M06; F2c: M07 (partly M11) |
| 5. Cell text | Numbers of cells right (15, 90; 10, 60; 15). Text names neither the encoders nor the q values (F3). Self-reference of the all-labels rows gives an inexact reason text (F4). | F3: all; F4: M01 to M12 |
| 6. Line, label, variant, protocol, metric, kinds, flags | Line, label, variant, protocol, metric, label_kind and flags agree with the cell-level readers. Reading kinds of the transductive finding-label readers follow the other arm (F5); two smaller kind points (F6, F7). | F5: M04, M05, M06; F6: M14, M16, M18, M20; F7: M13 to M20 |
| 7. Same key, equal numbers | Role merges listed in section 2. 16 pairs of pairings share a key and an equal difference; all 16 are other fits; 9 of the later rows are counted pairings. Counted only because the facts file now says so (F8). | F8: M01, M03, M04, M06, M11 |
| 8. covered and not_read | `tuning_summary.csv` of the band wide-grid folder is in no list (F9). 27 other tables of two folders are in no list of any stage (F10). Two smaller points (F11, F12). | F9: M13, M14, M17, M18; F10 to F12: lists |
| Corrected copies of stage 3 | Confirmed by script: text fields only. New texts true, three small imprecisions (F13). | G8-01 to G8-07, 24 reading units |

## 2. Findings

### F1. Two pooled readings overlap across readers (check 1, medium)
- Readers: G9-M04, G9-M05, G9-M06 (wide-grid run, transductive arm) against G9-M07, G9-M09, G9-M11 (first run).
- What: the transductive arm of the wide-grid run refits the units of the first run for the two shared encoders
  (MedSigLIP v2, RAD-DINO). A pooled row of M04 (15 cells per label) therefore contains the 10 cells that the pooled
  row of M07 pools, as a refit. The pairing `r2_C1` against `svm_rbf_bal` is counted in both readers (same line, same
  empty variant, same roles, same metric; the keys differ only in the cell and encoder text, so the census never
  compares them). Same for seeds 10 to 19 (M05 and M09) and the 20 pooled seeds (M06 and M11).
- Evidence: `2026-11_two_repetition_finding_labels_widegrid/repro_check.csv` and `holdout_repro_check.csv` (600 unit
  rows compared per model; rows differing in F1: `r2_C1` 2 and 1, `svm_rbf_bal` 0 and 1). Script `s37_ts_mentions.py`:
  the difference of the two models on the shared encoders, from `transductive_[holdout_|pooled20_]all_results.csv`,
  equals the pooled row of the first-run table within its rounding in 6 of 6, 5 of 6 and 5 of 6 labels.
- How sure: facts certain. Whether a refit of the same units at pooled level is a reading of its own is the owner's
  rule (the cell-level readers G8-05 to G8-07 read such refits as readings of their own, with their own kind: see F5).

### F2. Counted pairings with a cell-level counterpart in another run (check 4, main point, for the owner)
The rule counts a pairing that exists ONLY at the pooled level. Inside each folder that is true for every counted
pairing (script `s21_counted_within.py`: no counted pair of model names is in a cell table of its folder). Across
runs it is not true for three groups, because the later run fits the same units again under another model name:

- **F2a. G9-M17, M18, M19, M20: `r2_base` against `rbf_rep`, transductive arm (6 rows).** All 15 cells exist at cell
  level in the parent band run, family S-B6-base (`r2_tuned_base` against `svm_rbf_cv`), in
  `2026-11_bands_two_repetition/cells.csv`, `holdout_cells.csv`, `pooled20_cells.csv`, read by G5-54, G5-60, G5-66:
  same 15 cells (3 encoders x 5 q), same seeds, same arm (variant transductive), same line, same roles (`r2 tuned`,
  `tuned RBF SVM`), F1 and AUC. Evidence: `2026-11_bands_two_repetition_widegrid/analyze.py:101-110` and
  `repro_check.csv` (`r2_base` against `r2_tuned_base`: 5 of 300 unit rows differ in F1; `rbf_rep` against
  `svm_rbf_cv`: 9 of 300). Script `s22_cross_run.py`: the pooled difference and the mean of the 15 parent cell
  differences agree to between 8e-05 and 4e-04 (not identical: a refit).
- **F2b. G9-M04, M05, M06: `r2_C1` against `rbf_g1`, and `r2_g1` against `svm_rbf_bal` (12 rows per reader).** For
  the 10 cells of the two shared encoders of each label these are the first-run contrasts C1-rbf and T-rbf1, read at
  cell level by the stage 1 readers of `2026-11_two_repetition_finding_labels/{cells,holdout_cells,pooled20_cells}.csv`
  (`r2_g1` and `rbf_g1` are the picks on the first-run grids: `analyze.py:386-392` of the wide-grid folder). The 5
  ViT-B/32 cells of each label exist only pooled. Evidence (`s22_cross_run.py`, per-fit tables against the first-run
  cells): 60 of the 90 cells matched; cell differences identical to 1e-9 in 54, 54 and 49 of 60 (C1-rbf) and 52, 54
  and 47 of 60 (T-rbf1) for the three seed sets. The pairing `r2_g1` against `rbf_g1` shows the same degree of
  agreement with first-run T-rbf (48, 51, 43 of 60) and is set aside (as a copy of G8-05 to G8-07).
- **F2c. G9-M07: `r1_C1` against `svm_linear_bal` and against `svm_rbf_bal` (12 rows; M11 for half of its seeds).**
  `r1_C1` is the stored one-repetition model `qsvm_bal` fitted again (`2026-11_bands_two_repetition/run.py:171-176`;
  `repro_check.csv` of the first run: 5 of 360 unit rows differ in F1). The stored census table
  `2026-11_method_chexpert_labels/comparison.csv` (stored reader, `fv_advantages.py:109-115`) holds `qsvm_bal` against
  both comparators at cell level for 6 of the 10 cells of each label (q 4, 8, 16; both encoders; seeds 0 to 9; F1
  only). Evidence (`s22_cross_run.py`): 36 stored cells of the 60 first-run cells; cell differences identical to 1e-9
  in 20 and 29 of 36. The note of M07 ("the six that no cell table holds") is true for the folder, not for the census.
  M08, M10 (AUC) and M09 (seeds 10 to 19) have no stored counterpart.
- How sure: the facts are certain (scripts above). The classification is not mine to make: the rule as written names
  the same pairing in a table that another reader reads; here the other table holds the pairing from an earlier fit
  of the same units. If refits stay counted (the precedent of the cell-level readers), nothing moves, but the kind
  of these rows should say so (F5). If they are copies, F2a is a full pooled copy (15 of 15 cells) and F2b, F2c are
  partial ones (10 of 15, 6 of 10), which no field of the format can express.

### F3. Cell text does not name encoders or q (check 5, low)
- Readers: all 20. `cell` is "pooled over the 15 cells of the label", "pooled over the 90 cells of the six labels",
  "pooled over the 10 cells of the label", "pooled over the 60 cells of the six labels", "pooled over the 15 cells
  (3 encoders x 5 q)"; `encoder` is "all three encoders pooled" or "both encoders pooled".
- The counts are right (units column 150, 900, 300, 1800 and 100, 600, 200, 1200 over 10 or 20 seeds; analyze.py:41-43
  of the wide-grid folder, :38-39 of the first run, :30-31 of the band folder). The encoders (medsiglip-v2, rad-dino,
  and vit-b32-timm where three) and the q (4, 6, 8, 11, 16) are named nowhere in the cell key; the stored pooled
  cells of the census name their range ("mean over q 4 to 16"). How sure: certain; a matter of wording.

### F4. All-labels rows name their own reader as the holder of their cells (check 5, low)
- Readers: M01 to M12, `pooled_copy_rows` first entry (`of` = the reader's own id). The census then writes "pooled
  copy: its cells and seeds are read from G9-M0x" (lca_advantages.py:975-976). For the six pairings counted per label
  no reader reads cells: the reader named holds the label rows. The rows are rightly set aside; only the reason
  text is inexact. For the pairings that are copies of a cell reader the last match names that reader (correct).

### F5. Reading kinds of the transductive finding-label readers follow the train_only arm (check 6, medium)
- Readers: G9-M04, M05, M06. Their `reading_kind` maps equal those of M01, M02, M03: "first seed set of the run" (M04)
  or "other seeds or splits" (M05) for the pairings of `r2_tuned` and `r2_C1` with `svm_rbf_cv` and `svm_rbf_bal`,
  "sensitivity selection of the same fits" for every pairing with `r2_g1` or `rbf_g1`.
- The cell-level readers of the same tables differ by encoder (final_prep/lca_readers_stage3.json, G8-05 and G8-06):
  cells of the two shared encoders are "wider or other tuning grid, or refit, of the same units" (T and C1) and
  "stored grids computed again" (G1); only the ViT-B/32 cells are "first seed set of the run", "other seeds or
  splits" and "sensitivity selection of the same fits". So 10 of the 15 cells that a row of M04 or M05 pools carry
  another kind at cell level, and the note of G8-05 says why ("later readings of first-run cells").
- How sure: certain that the kinds differ; which single kind a row pooled over both sorts of cells should carry is
  the owner's call. M06 (20 seeds) agrees with G8-07 for T and C1 ("pooled seeds") and differs for G1 only.

### F6. Kind of the 20-seed rows of wide-grid pairings (check 6, low)
- Readers: G9-M14, M16, M18, M20 write "pooled seeds (overlaps a reading already counted)" for all 48 pairings. The
  stage 1 reader of `2026-11_bands_two_repetition_widegrid/cells.csv` writes "wider or other tuning grid, or refit,
  of the same units" for its wide-grid families in every seed set, pooled20 included (lca_advantages.py:300), and
  G9-M13 itself keeps that kind for the wide-grid pairings at s10_19 (not "other seeds or splits"). Inconsistent
  between the seed sets of one table; no effect on what is counted.

### F7. Two kinds for the base-grid pick on one line (check 6, low)
- Readers: G9-M13 to M20 write "wider or other tuning grid, or refit, of the same units" for every pairing of
  `r2_base`. On the same line ("two-repetition bands") G5-54, G5-60, G5-66 read the base-grid pick (S-B6-base) as
  "sensitivity selection of the same fits". The finding-label line uses the first convention (stage 1 reader,
  lca_advantages.py:270; G9-M07 to M12 agree with it). Owner's call which holds on the band line.

### F8. Equal rounded differences on shared keys: 16 pairs, all other fits (check 7, high)
Role merges (several models written with one role, so several pairings of one reader get one cell key):

| Readers | Role | Models merged | Keys shared per label or seed set |
|---|---|---|---|
| M01 to M06 | `r2 tuned` | `r2_tuned`, `r2_g1` | (`r2 tuned`, `svm_rbf_cv`): 4 pairings (2 copies, 2 counted); (`r2 tuned`, `svm_rbf_bal`): 2 (both counted); (`r2_C1`, `svm_rbf_cv`): 2 (1 copy, 1 counted). 56 of 63 pairings are on a shared key |
| M01 to M06 | `svm_rbf_cv` | `svm_rbf_cv (wide grid)`, `svm_rbf_cv (first-run grid)` | as above |
| M07 to M12 | `r2 tuned` | `r2_tuned`, `r2_tuned_base` | with `svm_rbf_cv`: 2 (both copies); with `svm_linear_bal`: 2 (1 copy, 1 counted); with `svm_rbf_bal`: 2 (1 copy, 1 counted). 42 of 84 |
| M13 to M20 | `r2 tuned` | `r2_rep`, `r2_wide`, `r2_base` | (`r2 tuned`, `tuned RBF SVM`): 9 pairings (3 copies, 6 counted); `r2 tuned` with each of the five other comparators: 3 each; each of `r2_C1`, `r2_C1_b0.25`, `r2_C1_unbal` with `tuned RBF SVM`: 3 each. 33 of 48 per seed set |
| M13 to M20 | `tuned RBF SVM` | `svm_rbf_cv (stored grid)`, `(wide grid)`, `(extended grid)` | as above |

- What: the interpreter (lca_advantages.py:928-941) takes a later row of a reader for a repeat of an earlier row with
  the same key, number of seeds, seed set and difference (to 1e-9), unless `lca_repeat_facts.csv` says "other fits".
  The finding-label tables store 4 decimals, so equal differences occur between different models.
- Evidence (`s25_role_merges.py`): 16 such pairs: M01 3, M03 4, M04 3, M06 3, M11 3; none in M02, M05, M07 to M10,
  M12, and none in M13 to M20 (full precision). List (label; earlier pairing; later pairing):
  - M01, Support Devices: `r2_tuned`|wide RBF (copy), then `r2_tuned`|`rbf_g1` (counted); `r2_C1`|wide RBF (copy),
    then `r2_C1`|`rbf_g1` (counted); `r2_g1`|wide RBF (counted), then `r2_g1`|`rbf_g1` (copy).
  - M03, all labels: `r2_tuned` then `r2_g1` against each of the three RBF models (all six set aside anyway).
    M03, Cardiomegaly: `r2_tuned`|`rbf_g1` (counted), then `r2_g1`|wide RBF (counted): both means differ, the
    differences coincide.
  - M04, Support Devices: `r2_tuned`|wide RBF (copy), then `r2_g1`|wide RBF (counted); `r2_tuned`|`svm_rbf_bal`
    (counted), then `r2_g1`|`svm_rbf_bal` (counted); `r2_tuned`|`rbf_g1` (counted), then `r2_g1`|`rbf_g1` (copy).
  - M06, Lung Opacity: the three pairs of M01.
  - M11, No Finding: `r2_tuned` then `r2_tuned_base` against `svm_rbf_cv` (both copies), `svm_linear_bal` and
    `svm_rbf_bal` (copy, then counted).
  In 9 pairs the later row is a counted pairing (in 7 the earlier row is a pooled copy, in 2 a counted row).
- All 16 are other fits (`s26_collisions.py`, per-fit tables `*_all_results.csv`): the two models of the differing
  side have another pick in 53 of 150 (M01), 798 of 1800 and 140 and 115 of 300 (M03), 55 of 150 (M04), 130 of 300
  (M06) and 79 of 200 units (M11).
- State of the facts file: read at 14:14 (file of 14:13:57) it held the 16 pairs with "not examined: equal numbers
  decide", with which the 9 counted rows would be dropped as repeats (and never counted, since 7 of the earlier rows
  are pooled copies). Read at 14:25 (file of 14:20:13, md5 `5b97f303bf33e491d4973af4f7b3d785`, the one now pinned in
  lca_advantages.py:48) it holds all 16 as "other fits", with the same numbers of units as my count; the check log
  `lca_repeat/_check2.log` of 14:18 shows 0 duplicates and 36 counted in each of the five readers.
- How sure: high. The present state is right; it rests on the facts file alone. A reader of a 4-decimal table
  without an entry in the facts falls back to "equal numbers decide".

### F9. `tuning_summary.csv` of the band wide-grid folder is in no list (check 8, medium)
- File: `2026-11_bands_two_repetition_widegrid/tuning_summary.csv` (524 rows; written by analyze.py:370 of the folder
  through `2026-11_bands_tuned_quantum_widegrid/analyze.py`). Its item `mean_test_f1` holds the mean test F1 of six
  models (`r2_wide`, `r2_rep`, `r2_base`, `rbf_wide`, `rbf_ext`, `rbf_rep`) per seed set and arm over 150 or 300
  units: means of both sides without a difference, at the pooled level.
- Evidence (`s35_misc.py`): 36 rows, equal to `model_means.csv` rounded to 4 decimals in 36 of 36. So it is covered
  by G9-M13, M14, M17, M18 and needs a `covered` entry like the two written for the finding-label summaries, and a
  `not_read` entry for its other items. It is named in no list of stages 2, 2b, 3 or 3b (`s13_lists.py`,
  `s37_ts_mentions.py`), and the `about` text of the file ("the six ..., the three ... and model_means.csv") omits it.
- How sure: certain. No pairing is lost (the same means are read from model_means.csv).

### F10. Tables of two of the three folders that no list of any stage names (check 8, low)
- Lists searched: `covered` and `not_read` of the reader files of stages 2, 2b, 3 (corrected) and 3b, and the
  `file` of every reader (`s13_lists.py`).
- `2026-11_two_repetition_finding_labels`: answer_counts.csv, counts.csv, holdout_counts.csv, pooled20_counts.csv,
  edge_shares.csv, holdout_edge_shares.csv, pooled20_edge_shares.csv, fold_check.csv, holdout_fold_check.csv,
  pooled20_fold_check.csv, join_check.csv, label_counts.csv, label_counts_summary.csv, recount_check.csv,
  replay_check.csv, repro_check.csv, smoke_check.csv (17 files; counts_check.json and freeze.json besides).
- `2026-11_bands_two_repetition_widegrid`: all_results.csv, cap_summary.csv, counts.csv, edge_shares.csv,
  fold_check.csv, plateau.csv, reading.csv, recount_check.csv, repro_check.csv, smoke_check.csv (10 files, plus F9).
- Headers read (`s14_heads.py`): counts, shares, checks and one per-fit table; none holds two model means of a
  pairing that the readers miss. The two `repro_check.csv` hold the mean of one model in this run and in the earlier
  run (a check). The `counts.csv` tables hold a pooled mean difference (`mean_delta`), level of rule L.
- The third folder (finding labels, wide grids) is complete in the lists of stage 3 after the correction.
- How sure: certain for the names; the stage 2b lists for these two folders are partial, which predates this stage.

### F11. Name of the reader file in the texts (check 8, low)
- `final_prep/lca_readers_stage3.json`, `covered[0].check` and the `not_read` entry of the tuning summaries say
  "(amendment 9, G9_specs.json)". The readers are in `lca_readers_stage3b.json`; `G9_specs.json` is the auditor's
  working file (`lca_audit/`), not a file of the census.

### F12. Outside the three folders: the parent band run has the same kind of table (low, for completeness)
- `2026-11_bands_two_repetition/tuning_summary.csv` and `holdout_tuning_summary.csv`: item `mean_test_f1` of
  `r2_tuned`, `r2_tuned_base`, `svm_rbf_cv` over 150 units. Both pairings are pooled copies of cells that G5-54 and
  G5-60 read (families B6, S-B6-base), so nothing is countable; no list of any stage names the two files.

### F13. Corrected copies of the stage 3 files (confirmed; three small imprecisions)
- The originals in `lca_work/` no longer exist (overwritten at 14:09:28; the `lca_work` copies now equal the
  `final_prep` copies). I rebuilt them with the steps of `lca_work/merge_stage3.py` from its four inputs
  (`lca_audit/G8_specs.json`, `lca_audit/G8_means.json`, `lca_work/stage3_files.txt`, `lca_relate/units_G8.json`, all
  of 11:42 to 11:47) into `lca_review3b/orig/` (`s32_rebuild_orig.py`). The rebuilt reader file has md5
  `1013628b87f60e0f03ba109693577a0e`, the md5 pinned by amendment 8 and by `lca_advantages_stage3a.py:649`, and 53129
  bytes. The rebuilt units file has 46995 bytes, the size of the original in the listing I took before 14:09; its
  md5 is pinned nowhere, so its identity rests on the rebuild and the size. (The auditor's notes, read afterwards,
  give the md5 of the original units file; it equals the md5 of the rebuild: section 5.)
- Diff by JSON path (`s33_diff_orig.py`):
  - `lca_readers_stage3.json`: the 7 `note` texts of the readers; `covered[0].check`; `not_read` (one entry split
    into two, two entries added: 11 entries become 14). The readers are identical apart from `note`;
    `duplicate_checks`, `file_md5`, `first_commit_unix`, `overrides`, `about` are identical.
  - `lca_reading_units_stage3.json`: `what_differs_from_the_first_reading` and `evidence` of 24 of the 30 units (the
    units of the edges run); every other field of the 30 units is identical.
  So the two files differ from the originals in text fields only.
- Truth of the new texts (`s34_text_changes.py` lists the changed passages; lines read in the scripts):
  - True: SVM arms fitted with no iteration cap (`edge_fits.py:1-12, 45-49`; stopped_summary.csv: 0 fits stopped, 0
    replacement fits at the cap); four PCA candidates and the five full-embedding candidates of vit-b32-timm fitted
    in the run (`run.py:244`, `:286` of the wide-grid finding-label folder) by `2026-11_method_best_classical/run.py`
    (logistic regression max_iter 5000 at line 80, perceptron max_iter 500 with early stopping at lines 62-63);
    tuned RBF SVM of the edges run taken from the wide-grid run (`analyze.py:282` of the edges folder) and best
    classical model from the tracked rows of `2026-11_bands_tuned_quantum` (`load_reported`, called at
    `analyze.py:311`); means without a difference only in the six tuning summaries (six models, 15 cells per label);
    answer_counts.csv, node_families.csv, task_nodes.csv, smoke_fit_times.csv as described (headers read).
  - Imprecise: (a) `load_reported` is cited as `2026-11_bands_tuned_quantum_widegrid/analyze.py:94-98`; it is at
    lines 96 to 100 (94 and 95 are blank). In the note of G8-01 and in the 24 units. (b) "counts.csv ...: verdict
    counts and fold signatures; no model means": the counts tables also store a pooled mean difference
    (`mean_delta`). (c) F11.

## 3. What was verified without a finding
- Check 1. Finding-label summaries (`analyze.py:362-383` wide grids, `:169-200` first run): item
  `mean_test_f1_all_cells` (and `mean_test_auc_all_cells` in the first run) is `test_f1.mean()` over every unit row
  of the label and model; both sides over the same units (every unit carries all six, or all seven, model rows:
  `analyze.py:317-318, 339` and `:126`); units 150 and 900 (300 and 1800 pooled) and 100 and 600 (200 and 1200); n 10
  or 20. Item `mean_test_f1` has the same value text and units as the item read in 28 of 28 rows of each of the six
  tables and 21 of 21 of each of the three (`s16_units.py`): read once. Band table: `model_means` at
  `2026-11_bands_tuned_quantum_widegrid/analyze.py:210-223`, called at `:371` of the band folder; 14 models per unit
  (`:96`); 15 cells x 10 seeds per arm; the four mean columns go to four pairs of readers (F1 and AUC, two arms).
- Check 2. All quantum values are SVMs on a precomputed quantum kernel (one or two repetitions); all comparators are
  classical. Lines read: `edge_fits.py:45-49`; `2026-11_bands_two_repetition/run.py:175, 209, 210-211, 217, 219,
  223-224`; `2026-11_bands_tuned_quantum/run.py:119, 126`; `2026-11_bands_tuned_quantum_widegrid/run.py:96-100,
  148-153, 243-249, 260-262`; grids.json (63 and 56 points). Weights, tuning and classes as written; `svm_rbf_bal`,
  `svm_linear_bal`, `logreg_bal` untuned with class weights; `svm_linear_unbal`, `svm_rbf_unbal` untuned and
  unweighted; `r2_C1_unweighted` without class weights, role `r2_C1_unbal` as the feature-map screen readers write
  it. No kernel of these runs is divided by its trace (grep), so `mis_scaled` 0 is consistent.
- Check 3. `rs.py` reproduces `rows_qualify`, `pairings_formed`, `pooled_copies_expected`, `counted_expected` of all
  20 readers and the 10 pinned md5 (`s15_run_all.py`). The difference is `__mq - __mc` (lca_advantages.py:576).
- Check 4, pooled copies (`s17_pooled_copies.py`): for each of the 498 pairings set aside to a cell reader, the named
  table holds the two models, the metric, the seed set and the arm for all the cells the row pools (15, 90, 10, 60,
  15) with the same n, in one contrast or family (T-rbf, C1-rbf, G1-rbf; T-rbf, C1-rbf, T-lin, T-rbf1, Tb-rbf, O-rbf;
  B1 to B6, W-rbf, Wq-rep, U-rbfw, U025-rbfw). The difference of the pooled means equals the mean of the cell
  differences: gap at most 9.5e-05 in the 4-decimal tables (bound 1e-4) and at most 2e-16 in the band table; each
  pooled mean equals the mean of the cell means (at most 5.0e-05, and 1.1e-16). The 72 all-labels rows of counted
  pairings (6 per reader, M01 to M12) pool the label rows of their own table.
- Check 6. Line, label, label_kind, metric, variant (train_only; empty for the transductive finding-label arm as
  G8-05 writes it; transductive on the band line as the stage 1 reader and G5-54 write it), protocol strings, written
  comparator names and roles, earlier_files 0, mixed_files 0, full_size_mimic 1, run_status "post hoc" (README line 3
  of each of the three folders), runbook_before_run "yes": equal to G8-02 to G8-07 and to the stage 1 readers
  (lca_advantages.py:249-308, 416-438).
- Check 8. The two `covered` entries and the three `not_read` entries of the file are true (item lists and column
  lists compared with the tables).

## 4. What I could not check
- The six `first_commit_unix` of the wide-grid tuning summaries: no local list holds these files. They equal the
  times of the cells tables of the same analysis step in `lca_work/stage3_files.txt`; the four other times equal
  `lca_tree/first_add_unix.json`.
- That the units of the two sides are the same test rows beyond what the scripts assert (the per-row stores are on
  the cluster).
- The census itself was not run (pandas interpreter); counts after the repeat rule are taken from
  `lca_repeat/_check2.log` of 14:18, not from a run of mine.
- The identity of the rebuilt original `lca_reading_units_stage3.json` from a pinned md5 (there is none): it rests
  on the rebuild, the byte size and the md5 written in the auditor's notes (section 5).
- Other folders of the census were searched for counterparts of counted pairings only where a reader of the same
  label, encoders and two-repetition (or the refitted one-repetition) model exists; `2026-11_hybrid_selection_picks`
  and every folder with favourable_regime_large_q in its name were not opened.
- The files named at the top changed during the reading; later versions than those cited were not read.

## 5. After reading the auditor's notes (`lca_audit/G9.md`, opened after sections 1 to 4 were written)
Sections 1 to 4 were not changed after the notes were read, except the last sentence of the first bullet of F13 and
the bullet of section 4 on the units file (both say so).
- Agreement: tables, items, units, n, sides, roles, classes, numbers of pairings (1,458 formed, 888 counted, 570 set
  aside), the 498 pooled copies and the 72 all-labels rows; the text-only nature of the corrected copies (their list
  of changed keys is the set I found: 7 notes, the check text of `covered`, one `not_read` entry changed and three
  added; two text fields in 24 units).
- The notes give the md5 of the original units file as `8288586403f5c841c66139245edb9a0f`: the md5 of my rebuild.
  They say "the originals are unchanged"; that was true when they were written (14:04) and is no longer true of the
  files in `lca_work/` (overwritten at 14:09:28, see F13).
- F5 is the auditor's doubt 7 (stated there as a doubt, kinds left as they are).
- F8 against doubt 4 of the notes: the notes count two pairs of counted rows with equal rounded values (M03, M04)
  and say that both stay counted because `same_fits_within` is false. Under the one rule of amendment 9 that field
  is not consulted (lca_advantages.py:928, `one_rule or ...`), and the test also runs against earlier rows that are
  pooled copies: 16 pairs in five readers, 9 with a counted later row, not 2. They stay counted only through the
  16 "other fits" entries now in `lca_repeat_facts.csv`.
- Doubt 9 of the notes says `first_commit_unix` is null for the six wide-grid summaries. The file I reviewed holds
  six times (the times of the cells tables of the same step). They were filled after the notes; I found no local
  list that holds these six files (section 4).
- Doubt 11 of the notes (lists of stage 2b), which I confirm from the file: `lca_readers_stage2b.json` still lists
  `2026-11_bands_two_repetition_widegrid/model_means.csv` under `not_read` ("pooled over the 15 cells ... rule L"),
  while G9-M13 to M20 now read it; the three first-run tuning summaries are in no list of stage 2b. The file is
  pinned, so the statement belongs in the amendment.
- Not in the notes: F1 and F2 (counterparts in another run; the notes call `r2_base` a model "that no cell table
  holds", which is true of the folder only: the parent run holds it as `r2_tuned_base`), F3, F4, F6, F7, F9, F10,
  F11, F12, and the line numbers of F13 (the notes cite `analyze.py:94-98` as well).
- Doubts 1, 2 and 3 of the notes (pairings that mix two grids, the volume of the band table, several counted rows
  on one key) are questions of the counting rule for the owner; the role merges of F8 are the same structure.

## Scripts (all in this folder, standard library, read only)
`rs.py` (interpreter logic), `s15_run_all.py`, `s16_units.py`, `s17_pooled_copies.py`, `s21_counted_within.py`,
`s22_cross_run.py`, `s25_role_merges.py`, `s26_collisions.py`, `s13_lists.py`, `s14_heads.py`, `s35_misc.py`,
`s37_ts_mentions.py`, `s32_rebuild_orig.py`, `s33_diff_orig.py`, `s34_text_changes.py`, and the small listing scripts
`s01` to `s12`, `s18` to `s20`, `s23`, `s24`, `s27` to `s31`, `s36`. Rebuilt originals: `orig/`.
