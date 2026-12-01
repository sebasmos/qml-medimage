#!/usr/bin/env python3
"""lca_recount.py: independent recount of the census of stored contrasts (stage 3a, complete census).

Written from RUNBOOK.md of results/2026-11_lead_census_all_runs (sections 1, 3, 4, 5, Amendments 1
to 8), from the runbook of the stored census (its flags and versions) and from the files of the
specification alone: lca_readers_stage2.json, lca_readers_stage2b.json, lca_folder_classes.json,
lca_pair_facts.json, lca_reading_units.json and, for Amendment 7, lca_selection_facts.csv,
lca_selection_sources.json and lca_comparator_classes.json. It shares no code with
lca_advantages.py or lca_census.py: own file parsing with the csv module, own interpreter of the
reader lists, own Holm function, Python 3 standard library only.

Usage:
    python3 lca_recount.py --results RES_DIR --out OUT_DIR [--spec DIR] [--compare DIR]
    python3 lca_recount.py --results RES_DIR --check-only [--spec DIR]

RES_DIR holds the result folders. --spec DIR holds the files of the specification (default: the
folder of this script); they are read at run time, so a correction of a reader needs no change of
the code. Reader lists: every lca_readers_stage*.json of that folder is read, stage2 first, then
stage2b, then any later file by name (the layout of the stage 2b file: readers, overrides,
file_md5, first_commit_unix; its readers can be paired readers or means-only readers; its
overrides can change a reader of any earlier list). Every lca_reading_units*.json is read and the
lists of units are concatenated. Without the three files of Amendment 7 its rules are not applied.

Amendment 7 (stage 2d):
  Arms that select or weight kernels. The fits of a row are the fact rows of the sets of fits that
  lca_selection_sources.json names for its source file, the start of its protocol and, where the
  entry has one, the start of its cell text, with the same arm. No such fact row: no status. A
  plain average: quantum member in every fit. No fact row of the arm stores a pick or weight, or
  none fits the cell (same label, same encoder, same size, q inside the q of the cell): pick or
  weight not stored. Otherwise the fits of the cell are summed: classical in every fit (a new row
  is set aside, a stored row is left out of the complete version), classical member in some fits,
  or quantum member in every fit. The blanket set-aside of Amendment 5 no longer holds for the
  readers G4-17 and G4-M51. The totals are also given without the flagged rows.
  Comparator class by what the comparator is: the class of the entry of
  lca_comparator_classes.json marked changed for the source file and comparator of the row (and
  the end of its protocol, where the entry names one); otherwise the class of the rule of the
  names. The complete version uses it everywhere; the scopes of the stored rows alone keep the
  rule of the names.

Amendment 9 (stage 3b), active when lca_repeat_facts.csv is in the specification folder:
  Point 1. A row with the flag "pick or weight not stored" is resolved from
  2026-11_hybrid_selection_picks/picks_by_row_all.csv of the results tree by its identity (source
  file, protocol, label, encoder, cell, quantum arm, comparator, metric, block). Only its
  identity columns and its columns of picks and weights are read. A selecting arm: classical in
  every fit (set aside), classical member in some fits (flag with k of n), quantum member in
  every fit. A weighting arm: no quantum member with a stored weight in any fit (set aside), in
  some fits (flag with k of n), or a stored quantum member in every fit. A row that the table
  does not resolve takes the flag of its kind of arm: "pick not stored" or "weight on the quantum
  member not stored".
  Point 4. An arm whose pool holds no classical member (members_classical 0 in every fact row of
  the arm): "selection among quantum kernels only", checked before any other status.
  Point 3. The class file of the amendment; lca_class_other_reading.csv gives the rows against
  the better of two tunings with their class under the other reading.
  Point 6. One rule for repeats (--repeat-rule). Inside a reader a row is a duplicate of an
  earlier row with the same cell key, the same seed set named by the protocol, the same number of
  seeds, the same group of fits and an equal difference, unless lca_repeat_facts.csv says "other
  fits" for the pair. Across readers a row is a duplicate of a row of a declared source as
  before, unless the two protocols name different seed sets. lca_repeat_changes.csv lists per
  reader what this moves against the rule of amendments 3 to 8.
  Point 7. The pooled readers of lca_readers_stage3b.json are means-only readers with pooled_cell
  1; a pairing that a cell-level reader also holds is marked by pooled_copy_rows (the last match
  wins; the match can name the pair columns __q and __c) and is a pooled copy.
  lca_recount_pooled_readers.csv gives the three kinds of table apart.

--check-only gives the structure alone: row counts of every file and of every reader, md5 of the
files, maps, models, columns, declared sources, and per stage the rows read, duplicates, pooled
copies, rows set aside and rows counted. It writes no file and computes no p value, no Holm value
and no row ahead or behind.

Rows:
  stored rows   advantages_cells.csv, unchanged (10,049 rows in 422 families).
  stage 1 rows  the 23 files of section 3 (20,256 rows).
  stage 2 rows  the readers of lca_readers_stage2.json, with the overrides of Amendment 5.
  stage 2b rows the means-only readers of lca_readers_stage2b.json: rows without a test.
Cell key: line|label|encoder key|cell|preprocessing arm|quantum role|comparator role|metric.
A row that is not counted is a duplicate, a pooled copy or set aside, in this order of reasons.
Holm is computed inside each family over the counted rows. Amendment 6: the headline is the block
of paired contrasts (rows that are not means only); the pairings stored as means only are a block
of their own and enter no total of the headline. Count 1 = stored rows and every counted row of
the paired block. Count 2 = stored rows and first readings of the paired block; count 2 of the
means-only block = its pairings on cells that no paired row reads. Versions V1, V2, V3, V3r from
the flags of the rows, as in the stored census. For the cells of the status table of the leads the
related readings under the looser key, their data units and the replication status are derived
(Amendment 6 point 4).

Outputs in OUT_DIR: lca_recount_totals.csv (scope, version), lca_recount_by_file.csv,
lca_recount_folders.csv, lca_recount_left_out.csv, lca_recount_leads.csv,
lca_recount_leads_by_cell.csv, lca_recount_new_leads.csv, lca_recount_new_interval_above_0.csv,
lca_recount_alternatives.csv, the tables of Amendments 5 and 6 under the names of the census
(lca_lead_status.csv, lca_lead_related.csv, lca_lead_candidates.csv, lca_lead_settings.csv,
lca_real_strong_balance.csv, lca_paragraph.csv, census_versions_means_only.csv,
census_by_class_means_only.csv), the two tables of Amendment 7 (lca_selection_by_arm.csv,
lca_class_changes.csv) and, with --compare, lca_recount_check.csv and lca_recount_check_2b.csv.

Exit code: 0 when every structural check holds, 1 otherwise (in a full run the outputs are still
written and every mismatch is printed). Disagreements found by --compare never change the exit code.

Switches (defaults are the settings of the amendments):
  --one-sided exact|stored|letter   Where the stored one-sided p tests the direction against the
                                    observed difference and the table has no p of the other
                                    direction, the two-sided p is
                                    exact (default, Amendment 5 point 1): min(1, 2 x (1 - p + s)),
                                      s = 2^-n, or 1 / 200001 for the stored b01b_cells.csv; 1 where
                                      the mean difference is exactly zero; also on the stored rows of
                                      b02_contrasts.csv and b01b_cells.csv;
                                    stored: min(1, 2 x (1 - p)) if p < 1, and 1 if p equals 1; the
                                      stored rows keep the p of the stored table;
                                    letter: min(1, 2 x (1 - p)), on the stored rows of the two files
                                      as well.
                                    The scope "stored rows (11 Nov 2026)" always uses the stored
                                    expression.
  --overlap duplicate-first|pooled-first     which reason wins for a row that is both (Amendment 4).
  --noise-model level-mode-proj|level-mode   stage 1 file 12 (Amendment 2 point 2, Amendment 3 point 8).
  --best-sets one-role|separate              stage 1 files 5 to 7 (Amendment 2 point 1).
  --version-readings fixed|per-version       count 2 inside V2, V3 and V3r: the first readings of the
                                             full order that are in the version (default), or the
                                             order applied again to the rows of the version alone.
  --test-rule tested-row-kept|p|means-only   identical fits stored once with a test and once without.
                                             Default tested-row-kept (Amendment 6 point 2): the row
                                             without the p is the duplicate, whichever reader made the
                                             declaration. p: a row with a p is never a duplicate of a
                                             row without one and both stay counted (letter of
                                             Amendment 5). means-only: the same for means-only rows
                                             alone.
  --float exact|stored-reader                the two means of a means-only row: the stored strings
                                             parsed exactly (default), or as the default converter of
                                             pandas reads them, which is how the stored reader and the
                                             census read them (one row differs: its two means differ
                                             in the 17th digit only and that converter reads them as
                                             one number).
  --pair-order file|list                     pairs inside a cell of a long table (pair_rows): the rows
                                             of both sides in the order of the file, first the quantum
                                             row, then the classical row (default, Amendment 6 point
                                             3), or the values in the order of the two lists of the
                                             reader. It decides which pairing is the first reading
                                             where several comparators of a cell share a role.
  --untested-standing no-test|tie            a related reading that stores no p: standing "no test",
                                             counted apart from the ties (default; the census records
                                             this fourth value as a deviation from the amendment), or
                                             a tie, by the three standings of Amendment 6 point 4. The
                                             replication status is the same under both.
  --status-rows paired|all                   rows behind the status table of the leads and its
                                             readings: the paired block (default), or also the
                                             pairings stored as means only (as in stage 2b).
  --selection-arm same|named                 arm of a row against the arms of the facts table: the
                                             same text (default, Amendment 7 point 1), or also an
                                             arm of the facts that the arm text of the row names
                                             ("selected kernel (rule_A)" for rule_A; the rows of the
                                             geometry-guided selection have no status by default).
  --stored-rows-classes name-rule|what-it-is comparator classes in the paragraph numbers of the
                                             stored rows read with the setting of --one-sided: the
                                             rule of the names (default: a scope of the stored rows
                                             alone belongs to the stored version), or what the
                                             comparator is. The amendment does not name this scope.
  --class-change-rows pair|changed           rows behind a line of lca_class_changes.csv: every row
                                             of a source file and comparator with a changed entry
                                             (default), or only the rows whose class changes (they
                                             differ for the MNIST files, where the entry names the
                                             rows of band A alone).
  --finding-rbf-role own-name|band-line      comparator role of svm_rbf_cv in the stage 1 rows of the
                                             finding-label line. own-name (default): "svm_rbf_cv";
                                             section 4 names no role for it and the readers of the
                                             line (stage 3a) write this string, so their rows on the
                                             two shared encoders with scaling on training and test
                                             rows meet the stage 1 cells, as Amendment 8 point 2
                                             says. band-line: "tuned RBF SVM", the role text of the
                                             band and scale lines, which this script wrote up to
                                             stage 2d; under it 240 rows of the stage 3a list are
                                             taken for first readings (kept to show the effect; it
                                             fails a structural check when a reader writes the line).
  --repeat-rule auto|one-rule|declared       repeats: the one rule of Amendment 9 point 6, or the
                                             rule of amendments 3 to 8 (only where a reader declares
                                             repeats, without seeds and picks). auto (default): the
                                             one rule when lca_repeat_facts.csv is in the
                                             specification folder.
  --leave-out-later-rows FILE                a sensitivity table only; nothing else changes. FILE
                                             lists pairs of equal rows inside a reader (first twelve
                                             columns: the identity of a pair as in
                                             lca_repeat_facts.csv). lca_recount_leave_out.csv gives
                                             count 1 and count 2 of V1 with and without the counted
                                             later rows of the pairs, Holm taken again inside what
                                             remains of each family.
  --weighting-flag by-kind|as-amendment-7    a weighting arm whose weights a tracked table stored
                                             already under Amendment 7 and that has no quantum
                                             weight in some fits: the flag of a weighting arm, "no
                                             quantum member with a stored weight in k of n fits"
                                             (default), or the flag it had under Amendment 7,
                                             "selection picked a classical member in k of n fits".
                                             Amendment 9 words the flag for the rows of the picks
                                             table only.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, OrderedDict, defaultdict

# --------------------------------------------------------------------------------------------
# constants taken from the runbook
# --------------------------------------------------------------------------------------------

COUNT_COLS = [
    "contrasts",
    "families",
    "contrasts_with_p",
    "ahead_on_mean",
    "behind_on_mean",
    "equal_on_mean",
    "no_mean_stored",
    "ahead_raw_p_lt_0_05",
    "behind_raw_p_lt_0_05",
    "ahead_after_holm",
    "behind_after_holm",
    "ahead_after_holm_and_stored_holm",
    "interval_above_0_no_p",
    "interval_below_0_no_p",
]

S_STORED = "stored rows (11 Nov 2026), stored expression for the one-sided p (as stored)"
S_COUNT1 = "count 1: stored rows and every new row"
S_COUNT2 = "count 2: stored rows and first readings of new cells"
S_NEW_ALL = "new rows alone, every reading"
S_NEW_FIRST = "new rows alone, first readings"
SCOPES = [S_STORED, S_COUNT1, S_COUNT2, S_NEW_ALL, S_NEW_FIRST]

FIRST = "first reading"
REPEAT = "repeat reading"
STORED_CLASS = "stored"
COUNTED = "counted"
DUPLICATE = "duplicate"
POOLED_COPY = "pooled copy"
SET_ASIDE = "set aside"
ASIDE_UNEQUAL_N = "unequal n of the two sides"
ASIDE_NOT_PAIRED = "seeds or test rows differ between the sides"

SPEC_FILES = ["lca_readers_stage2.json", "lca_folder_classes.json", "lca_readers_stage2b.json",
              "lca_pair_facts.json", "lca_reading_units.json"]
# reader lists: stage 2, stage 2b, then every further lca_readers_stage*.json by name
READER_FILES_FIRST = ["lca_readers_stage2.json", "lca_readers_stage2b.json"]
READER_FILE_PATTERN = r"^lca_readers_stage.*\.json$"
UNIT_FILE_PATTERN = r"^lca_reading_units.*\.json$"
LATER_STAGE_LABELS = {}  # stage number of the rows of a later reader list -> "stage 3", "stage 3b", ...

# Amendment 7 (stage 2d): arms that select or weight kernels, comparator classes by what they are
SELECTION_FACTS = "lca_selection_facts.csv"
SELECTION_FACTS_MD5 = "1597016c11e6dd6bd3424c578bf88657"
SELECTION_FACTS_ROWS = 1666
SELECTION_SOURCES = "lca_selection_sources.json"
COMPARATOR_CLASSES = "lca_comparator_classes.json"
COMPARATOR_CLASSES_MD5 = "798ab40faa61dc4ae87378b8a700f828"
AMENDMENT7_FILES = [SELECTION_FACTS, SELECTION_SOURCES, COMPARATOR_CLASSES]
SEL_EVERY = "quantum member in every fit"
SEL_SOME = "classical member in some fits"
SEL_NOT_STORED = "pick or weight not stored"
SEL_NONE = "classical in every fit"
# Amendment 9 (stage 3b): picks and weights from the part files, pools of quantum kernels only
SEL_QUANTUM_ONLY = "selection among quantum kernels only"
SEL_NO_WEIGHT_SOME = "no quantum member with a stored weight in some fits"
SEL_NO_WEIGHT_ANY = "no quantum member with a stored weight in any fit"
SEL_PICK_UNSTORED = "pick not stored"
SEL_WEIGHT_UNSTORED = "weight on the quantum member not stored"
SEL_STATUSES = [SEL_QUANTUM_ONLY, SEL_EVERY, SEL_SOME, SEL_NO_WEIGHT_SOME, SEL_NOT_STORED, SEL_PICK_UNSTORED,
                SEL_WEIGHT_UNSTORED, SEL_NONE, SEL_NO_WEIGHT_ANY]
SEL_UNSTORED = (SEL_NOT_STORED, SEL_PICK_UNSTORED, SEL_WEIGHT_UNSTORED)  # nothing stored
SEL_FLAGGED = (SEL_SOME, SEL_NO_WEIGHT_SOME) + SEL_UNSTORED
SEL_SET_ASIDE = (SEL_NONE, SEL_NO_WEIGHT_ANY)
RULE_WEIGHTS = "weights the kernels"
ASIDE_NO_WEIGHT = "no quantum member has a stored weight in any fit"
REPEAT_FACTS = "lca_repeat_facts.csv"
PICKS_TABLE = "2026-11_hybrid_selection_picks/picks_by_row_all.csv"
PICKS_TABLE_MD5 = "088492fe62e7996dad745cdfd927e2a8"
# the resolved rows of the picks table by class, as Amendment 9 point 1 states them
PICKS_CLASSES = OrderedDict([
    ("selecting arm: classical in every fit", (SEL_NONE, 99)),
    ("selecting arm: classical member in some fits", (SEL_SOME, 1543)),
    ("selecting arm: quantum member in every fit", (SEL_EVERY, 436)),
    ("weighting arm: every fit has a stored quantum member", (SEL_EVERY, 1075)),
    ("weighting arm: some fits without a stored quantum member", (SEL_NO_WEIGHT_SOME, 586)),
    ("weighting arm: no fit has a stored quantum member", (SEL_NO_WEIGHT_ANY, 3)),
])
PICKS_ROWS = 3902
PICKS_UNRESOLVED = 160
COMPARATOR_CLASSES_MD5_A9 = "439a56076918a7d9d5d45600d697e4cd"
# entries of the class file marked changed, by the md5 that an amendment states for the file
CLASS_FILE_CHANGED = {"798ab40faa61dc4ae87378b8a700f828": 39, COMPARATOR_CLASSES_MD5_A9: 24}
OUT_CLASS_OTHER = "lca_class_other_reading.csv"
OUT_REPEAT_MOVES = "lca_repeat_changes.csv"
OUT_POOLED = "lca_recount_pooled_readers.csv"
# the pooled readers of Amendment 9 point 7, by the folder of their table
POOLED_KINDS = OrderedDict([
    ("2026-11_two_repetition_finding_labels_widegrid", "(a) tuning summaries of the wide-grid finding-label run"),
    ("2026-11_two_repetition_finding_labels", "(b) tuning summaries of the first finding-label run"),
    ("2026-11_bands_two_repetition_widegrid", "(c) model_means.csv of the wide-grid band run"),
])
RULE_AVERAGE = "plain average"
ASIDE_CLASSICAL = "the selected kernel is classical in every fit"
ASIDE_PICK_UNKNOWN = "the picked kernel is classical or cannot be told"  # Amendment 5, decision 3
LIFTED_BLANKET = ("G4-17", "G4-M51")  # Amendment 7 point 1: their rows follow the rule of the fits
Q2SAR_FOLDER = "2026-11_method_q2sar_replication"
# the table of the amendment: fact rows by folder group, rule and fits with a quantum member
# (every fit, some fits, no fit, pick or weight not stored)
SELECTION_FACT_TABLE = OrderedDict([
    (("G2", "selects one kernel"), (31, 79, 10, 640)),
    (("G2", "weights the kernels"), (29, 1, 0, 390)),
    (("G2", "plain average"), (220, 0, 0, 0)),
    (("G4", "selects one kernel"), (84, 9, 3, 40)),
    (("G4", "weights the kernels"), (12, 0, 0, 56)),
    (("G4", "plain average"), (62, 0, 0, 0)),
])
OUT_SELECTION = "lca_selection_by_arm.csv"
OUT_CLASS_CHANGES = "lca_class_changes.csv"
BLOCK_PAIRED = "paired contrasts"
BLOCK_MEANS = "pairings stored as means only"
CHANGE_COMPLETE = "complete version, every counted row (both blocks)"
CHANGE_STORED = "stored rows, with the stored expression and the stored Holm values"
SELECTION_HEADER = ["block", "source_folder", "quantum_arm", "rule_kind", "selection_status", "rows",
                    "cells", "fits_behind_the_rows", "of_these_with_a_quantum_member",
                    "share_with_a_quantum_member", "ahead_on_mean", "behind_on_mean", "ahead_after_holm",
                    "behind_after_holm"]

# Amendment 6 point 4: relation of a related reading to the main row, replication status
REL_SAME = "same data"
REL_PART = "part of the same data"
REL_CONTAINS = "contains the same data"
REL_SHARES = "new data, shares rows"
REL_NEW = "new data"
REL_UNKNOWN = "not established (counted as the same data)"
NEW_DATA = (REL_NEW, REL_SHARES)
REPLICATION_STATUSES = ["contradicted", "replicated on new data", "repeated on the same data only",
                        "not repeated"]
FILES_WITH_LABEL_CELLS = ("c3_contrasts.csv", "c12_contrasts.csv", "h2_contrasts.csv")  # q 4 to 12
OUT_RELATED = "lca_lead_related.csv"
OUT_CANDIDATES = "lca_lead_candidates.csv"
OUT_MEANS_VERSIONS = "census_versions_means_only.csv"
OUT_MEANS_CLASSES = "census_by_class_means_only.csv"

# versions of the stored census (its runbook, section 1), names as in its census_versions.csv
VERSIONS = ["V1", "V2", "V3", "V3r"]
VERSION_NAMES = {
    "V1": "V1 all stored contrasts",
    "V2": "V2 without the mis-scaled kernel arms and the mixed-weight contrasts",
    "V3": "V3 additionally without the experiments on the earlier embedding files",
    "V3r": "V3r sensitivity: V2 without only the rows on the mixed MedSigLIP files",
}
# scope names as the census writes them in lca_census_versions.csv
S_STORED_NOW = {"exact": "stored rows (11 Nov 2026), exact relation for the one-sided p",
                "stored": "stored rows (11 Nov 2026), again with the stored expression",
                "letter": "stored rows (11 Nov 2026), letter of amendment 3 for the one-sided p"}
# Amendment 6 point 1: every scope above and the count scopes below are over the paired block
S_COUNT1_PLAIN = "count 1 without the readers whose quantum side is not a plain kernel SVM"
S_COUNT2_PLAIN = "count 2 without the readers whose quantum side is not a plain kernel SVM"
S_COUNT1_GATES = "count 1 without the arms that have no two-qubit gate (new rows)"
S_COUNT2_GATES = "count 2 without the arms that have no two-qubit gate (new rows)"
S_COUNT1_STRICT = "count 1 without the flagged readers and the arms without a two-qubit gate"
S_COUNT2_STRICT = "count 2 without the flagged readers and the arms without a two-qubit gate"
S_MEANS_ALL = "pairings stored as means only, every pairing"
S_MEANS_FIRST = "pairings stored as means only, on cells that no paired row reads"
S_MEANS_STRICT = ("pairings stored as means only, every pairing, without the flagged readers and the "
                  "arms without a two-qubit gate")
# Amendment 7 point 1: the totals with and without the flagged rows of selecting or weighting arms
SEL_SCOPE_MIXED = " without the rows whose selection picked a classical member in some fits"
SEL_SCOPE_UNSTORED = " without the rows of selecting or weighting arms whose pick or weight is not stored"
SEL_SCOPE_BOTH = " without both kinds of flagged selection rows"
S_COUNT1_SEL_MIXED = "count 1" + SEL_SCOPE_MIXED
S_COUNT1_SEL_UNSTORED = "count 1" + SEL_SCOPE_UNSTORED
S_COUNT1_SEL_BOTH = "count 1" + SEL_SCOPE_BOTH
S_COUNT2_SEL_MIXED = "count 2" + SEL_SCOPE_MIXED
S_COUNT2_SEL_UNSTORED = "count 2" + SEL_SCOPE_UNSTORED
S_COUNT2_SEL_BOTH = "count 2" + SEL_SCOPE_BOTH
S_MEANS_SEL_BOTH = "pairings stored as means only, every pairing," + SEL_SCOPE_BOTH
# Amendment 9 point 1: one more flag (a weighting arm with no stored quantum weight in some
# fits); "not stored" means the two not-stored flags; "both kinds" becomes "every flagged row"
SEL_SCOPE_NO_WEIGHT = (" without the rows of weighting arms with no quantum member with a stored weight "
                       "in some fits")
SEL_SCOPE_EVERY = " without every flagged selection row"
S_COUNT1_SEL_NO_WEIGHT = "count 1" + SEL_SCOPE_NO_WEIGHT
S_COUNT2_SEL_NO_WEIGHT = "count 2" + SEL_SCOPE_NO_WEIGHT
S_COUNT1_SEL_EVERY = "count 1" + SEL_SCOPE_EVERY
S_COUNT2_SEL_EVERY = "count 2" + SEL_SCOPE_EVERY
S_MEANS_SEL_EVERY = "pairings stored as means only, every pairing," + SEL_SCOPE_EVERY
MEANS_SCOPES = (S_MEANS_ALL, S_MEANS_FIRST, S_MEANS_STRICT, S_MEANS_SEL_BOTH, S_MEANS_SEL_EVERY)
P_STORED = "stored rows (11 Nov 2026), stored expression for the one-sided p"  # in lca_paragraph.csv

KIND_PURE = "pure quantum"
KIND_HYBRID = "hybrid"
CLASS_UNWEIGHTED = "untuned, unweighted"
CLASS_UNTUNED = "untuned"
CLASS_TUNED = "tuned or matched classical"
CLASS_BEST = "best tuned classical set"
STRONG_CLASSES = (CLASS_TUNED, CLASS_BEST)
ALL_CLASSES = (CLASS_UNWEIGHTED, CLASS_UNTUNED, CLASS_TUNED, CLASS_BEST)

# Amendment 5 point 5
LABEL_CLASSES = ["real", "public", "engineered", "planted", "permuted", "synthetic"]
LABEL_CLASS_OF_KIND = {"benchmark": "public"}
LABEL_STORED_REAL = "stored definition of real labels: all but the planted-signal controls"
STORED_PUBLIC_FILES = (
    "2026-11_method_mnist_fmnist/comparison.csv",
    "2026-11_method_mnist_fmnist/big_comparison.csv",
    "2026-11_method_uci_datasets/comparison.csv",
    "2026-11_method_larger_n/S9/A_covertype.csv",
    "2026-11_method_hybrid_kernels_pqk/b01b_cells.csv",
)
STORED_PLANTED_FILES = ("2026-11_method_hybrid_kernels_pqk/c1_contrasts.csv",)
# flags of the stored census
STORED_MIS_SCALED_ARMS = ("qsvm_paper_unbal", "qsvm_paper_bal")
STORED_WEIGHT_NAME_FILES = ("2026-11_rerun_v2/comparison.csv",
                            "2026-11_method_chexpert_insurance/comparison.csv")
# Amendment 5 point 1
STORED_B02 = "2026-11_method_hybrid_kernels_pqk/b02_contrasts.csv"
STORED_B01B = "2026-11_method_hybrid_kernels_pqk/b01b_cells.csv"
MONTE_CARLO_DRAWS = 200000
STORED_CENSUS_VERSIONS = "2026-11_lead_census/census_versions.csv"
# 462, 351, 343, 43, 119, 40, 0 of 74, 3 of 2,538, 171, 37 of 744, 26, largest lead 0.019
STORED_PARAGRAPH = [462, 351, 343, 43, 119, 40, 0, 74, 3, 2538, 171, 37, 744, 26, "0.019"]

# reading kinds (Amendment 1 point 4, Amendment 2 point 1; the readers write the same strings)
RK_FIRST_SEEDS = "first seed set of the run"
RK_OTHER_SEEDS = "other seeds or splits"
RK_POOLED = "pooled seeds (overlaps a reading already counted)"
RK_WIDER_GRID = "wider or other tuning grid, or refit, of the same units"
RK_STORED_GRIDS = "stored grids computed again"
RK_HARDWARE = "other hardware"
RK_SENSITIVITY_ADDED = "sensitivity added after the results were seen"
RK_SENSITIVITY_SELECTION = "sensitivity selection of the same fits"
RK_REFERENCE = "reference or restated rows of an earlier run"
RK_LARGER_CANDIDATES = "larger candidate set of the best classical model"
RK_OTHER_CANDIDATES = "other candidate set of the best classical model"
KIND_STORED_ROW = "stored row"
INDEPENDENT_KINDS = (KIND_STORED_ROW, RK_FIRST_SEEDS, RK_OTHER_SEEDS)

# tables of Amendment 5
LEVEL_SINGLE = "single cell"
LEVEL_POOLED = "pooled"
NOT_ESTABLISHED = "not established"
FACT_SAME_KEYS = ("same_features", "same_training_rows", "same_preprocessing", "same_class_weighting")
READING_STATUSES = ["single reading", "reversed", "confirmed by a second reading",
                    "lead in a pooled reading only", "ahead again on the same data", "not repeated"]
SETTING_KEYS = ("label_class", "line", "data_or_label", "kernel_kind", "regime")
ALL = "all"
# names of the groups and columns as in the tables of the census
GROUP_ALL = "all comparators"
GROUP_UNTUNED = "untuned comparators"
GROUP_TUNED = "tuned or matched classical"
GROUP_BEST = "best of a tuned classical set"
GROUP_STRONG = "tuned, matched or best"
LINE_CLASS_PREFIX = "all, comparator class: "
LINE_PLAIN = ("all, without the readers whose quantum side is not a plain kernel SVM and the arms "
              "without a two-qubit gate")
MEANS_COLUMNS = ["means_only_pairings", "means_only_ahead_on_mean", "means_only_behind_on_mean"]
BALANCE_V1 = "V1 without the mis-scaled arms"
GROUP_COUNTS = ["contrasts", "contrasts_with_p", "families", "cells", "ahead_on_mean", "behind_on_mean",
                "ahead_after_holm", "cells_ahead_after_holm", "behind_after_holm",
                "cells_behind_after_holm", "ahead_after_holm_of_a_mis_scaled_arm",
                "ahead_after_holm_of_a_mixed_weight_contrast", "ahead_after_holm_means_pooled_cells"]
GROUP_LEADS = ["smallest_lead", "largest_lead", "largest_lead_metric", "largest_lead_in_f1_or_auc"]
BALANCE_HEADER = ["version", "label_class", "kernel_kind", "line"] + GROUP_COUNTS + GROUP_LEADS \
    + MEANS_COLUMNS
PARAGRAPH_HEADER = ["scope", "version", "comparator_group", "label_class", "kernel_kind"] \
    + GROUP_COUNTS + GROUP_LEADS
OUT_STATUS = "lca_lead_status.csv"
OUT_SETTINGS = "lca_lead_settings.csv"
OUT_BALANCE = "lca_real_strong_balance.csv"
OUT_PARAGRAPH = "lca_paragraph.csv"

ALPHA = 0.05
SAME_FIT_TOLERANCE = 1e-9

STORED_TABLE = "2026-11_favourable_regime/advantages_cells.csv"
STORED_TABLE_MD5 = "8f7e3657b4139067cee6ef90819b7cc4"  # runbook section 2
STORED_ROWS_EXPECTED = 10049
STORED_FAMILIES_EXPECTED = 422
STAGE1_ROWS_EXPECTED = 20256
STORED_ECHO_FILE = "2026-11_method_larger_n/S9/B_echo.csv"
STORED_MIXED_PREFIX = "2026-11_tier3_labels/"  # stored rule of the mixed MedSigLIP files
STORED_MIXED_ENCODER = "medsiglip-448"
MIXED_SUFFIX = " (earlier mixed files)"  # Amendment 3 point 6 gives the words, not the form
KEY_SEPARATOR = "|"  # Amendment 4: the eight parts joined by "|" with no spaces

# Amendment 3 point 10, cluster time EST (UTC-5): 11 Nov 2026 16:35 and 17:35 as unix seconds.
# 2026-11-11 00:00 UTC is day 20768 after 1970-01-01, 20768 * 86400 = 1794355200.
T_GROUP_A_END = 1794355200 + 21 * 3600 + 35 * 60  # 16:35 EST = 21:35 UTC = 1794432900
T_GROUP_B_END = T_GROUP_A_END + 3600  # 17:35 EST = 1794436500
GROUP_TEXT = OrderedDict([
    ("A", "A: first commit of the file before 11 Nov 2026 16:35"),
    ("B", "B: first commit of the file from 11 Nov 2026 16:35 to 17:35"),
    ("C", "C: first commit of the file after 11 Nov 2026 17:35"),
])

# stage 1 files (runbook section 3)
F1_SCALE_NEW = "2026-11_scale_v3_seeds10to19/paired_tests_s10to19.csv"
F2_SCALE_POOLED = "2026-11_scale_v3_seeds10to19/paired_tests_s0to19.csv"
F3_SCALE_WIDE = "2026-11_scale_v3_widegrid/paired_tests_wide.csv"
F4_SIDES = ["haswell", "cooperlake", "skylakex"]
F4_READINGS = ["A", "B", "C"]
F5_FILES = [
    ("2026-11_two_repetition_finding_labels/cells.csv", "disc", "seeds 0 to 9"),
    ("2026-11_two_repetition_finding_labels/holdout_cells.csv", "holdout", "seeds 10 to 19"),
    ("2026-11_two_repetition_finding_labels/pooled20_cells.csv", "pooled20", "20 seeds pooled"),
]
F6_BAND_STORED = "2026-11_bands_two_repetition_widegrid/stored_families_cells.csv"
F7_BAND_WIDE = "2026-11_bands_two_repetition_widegrid/cells.csv"
F8_ENG = "2026-11_favourable_regime_svm_converged/contrasts.csv"
F9_ENG_COMBINED = "2026-11_favourable_regime_svm_converged/combined_contrasts.csv"
F10_ENG_WIDEST = "2026-11_favourable_regime_comparators_mlp_ext/lead_widest_stage.csv"
F11_SHOTS = "2026-11_finite_shot_large_q/contrasts.csv"
F12_NOISE = "2026-11_noise_v3_all_rows/contrasts.csv"
F13_ECHO = "2026-11_echo_new_splits/tasks_by_split.csv"

# lines of the stage 1 rows. Where a stage 2 reader holds the parent run, the strings are the ones
# that reader writes, so that the rows meet (Amendment 3 point 6).
LINE_SCALE = "scale v3"
LINE_FINDING = "two-repetition finding labels"  # the readers of stage 3a write this line (Amendment 8)
LINE_BANDS = "two-repetition bands"
LINE_FAVOURABLE = "favourable regime"  # Amendment 3 point 16
LINE_SHOTS = "finite-shot sweep"
LINE_NOISE = "noise model"
LINE_ECHO = "stored:" + STORED_ECHO_FILE  # Amendment 3 point 16

SCALE_CONTRASTS = {
    "C2": ("qsvm_cv_rule", "svm_rbf_cv"),
    "C3": ("qsvm_cv_beta1", "svm_rbf_cv"),
    "S1": ("qsvm_C1_rule", "svm_rbf_cv"),
    "S2": ("qsvm_C1_rule", "svm_rbf_C1"),
    "S3": ("qsvm_sel", "svm_rbf_cv_widebw"),
    "S4": ("qsvm_cv_rule", "svm_linear_cv"),
    "S5": ("qsvm_C1_beta1", "svm_rbf_cv"),
    "C2w": ("qsvm_cv_rule", "svm_rbf_cv"),
    "S3w": ("qsvm_sel", "svm_rbf_cv_widebw"),
}
SCALE_COMPARATOR_ROLE = {
    "svm_rbf_cv": "tuned RBF SVM",
    "svm_rbf_cv_widebw": "tuned RBF SVM",
    "svm_rbf_C1": "RBF SVM at C = 1",
    "svm_linear_cv": "tuned linear SVM",
}
SCALE_WIDE_PREP = "train_only"  # Amendment 2 point 3

ROLE_R2_TUNED = "r2 tuned"
FINDING_CONTRAST_ORDER = [
    "T-rbf", "T-best", "C1-rbf", "C1-best", "T-lin", "T-rbf1",
    "T-best-pca", "T-best-full", "Tb-rbf", "Tb-best", "O-rbf", "O-best",
]
FINDING_NOT_QUALIFYING = ("R-C1",)
FINDING_QUANTUM_ROLE = {
    "r2_tuned": ROLE_R2_TUNED,
    "r2_tuned_base": ROLE_R2_TUNED,
    "r2_C1": "r2_C1",
    "r1_C1": "r1_C1",
}
BAND_SEED_ORDER = {"s0_9": 0, "s10_19": 1, "pooled20": 2}
BAND_NOT_QUALIFYING = ("DW-q", "DW-rbf")
BAND_QUANTUM_ROLE = {
    "r2_rep": ROLE_R2_TUNED,
    "r2_wide": ROLE_R2_TUNED,
    "r2_C1": "r2_C1",
    "r2_C1_b0.25": "r2_C1_b0.25",
}
BAND_COMPARATOR_NAME = {
    "rbf_rep": "svm_rbf_cv (stored grid)",
    "rbf_wide": "svm_rbf_cv (wide grid)",
}

ENG_LABEL = "engineered label (quantum kernel geometry)"  # Amendment 1 point 7 (row value)
ENG_CELL = "bsp_r2, mean over q 4 to 16"  # section 3 (row value)
ENG_KEY_LABEL = "engineered huang label, map bsp_r2"  # Amendment 3 point 16 (cell key)
ENG_KEY_CELL = "mean over q 4 to 16"  # Amendment 3 point 16 (cell key)
ENG_QUANTUM_ROLE = "quantum SVM, tuned"  # role of the favourable regime line in the reader list
ENG_METRIC = "accuracy"  # Amendment 2 point 3
ENG_SELECTION_ORDER_PREFIX = ["A", "B"]
ENG_SEED_ORDER = {"s0-9": 0, "s10-19": 1, "s0-19": 2}
ENG_F10_ARM = "quantum SVM, stored"

ECHO_ARM = "quantum (tuned)"
ECHO_COMPARATORS = ("rbf_tuned", "logreg_tuned")
METRIC_RENAME = {"test_f1": "f1", "test_auc": "auc"}

LEAD_COLUMNS = [
    "source_file", "protocol", "data_or_label", "encoder", "cell", "quantum_arm", "comparator",
    "metric", "n_seeds", "delta", "p", "family_size_with_p", "p_holm", "reading_class", "cell_key",
]
NEW_LEAD_COLUMNS = [
    "source_file", "protocol", "data_or_label", "encoder", "cell", "quantum_arm", "comparator",
    "metric", "n_seeds", "delta", "p", "family_size_with_p", "p_holm", "holm_stored_in_source",
    "reading_class",
]
FILE_COLUMNS = ["rows_read", "counted", "duplicates", "pooled_copies", "first_readings",
                "repeat_readings", "set_aside"]
FOLDER_COLUMNS = ["rows_read_now", "rows_added", "duplicates", "pooled_copies", "set_aside"]

# text that pandas reads as a missing value (its default list); such text in a column that a
# template or a condition uses is reported, because the two implementations could write it apart
PANDAS_NA_TEXT = set(["#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND",
                      "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null"])

csv.field_size_limit(1 << 30)

# --------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------

NUMBER_TEXT = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
PLACEHOLDER = re.compile(r"\{([^{}]+)\}")


def to_float(text):
    """Number of a CSV field, or None where the field is empty or not a number."""
    if text is None:
        return None
    t = text.strip()
    if t == "" or t.lower() in ("nan", "na", "none", "null", "<na>", "n/a"):
        return None
    try:
        v = float(t)
    except ValueError:
        return None
    if math.isnan(v):
        return None
    return v


def cell_text(raw):
    """Text of a field inside a template: a whole number is written without a decimal point."""
    if raw is None:
        return ""
    t = raw.strip()
    if NUMBER_TEXT.match(t):
        v = float(t)
        if not math.isinf(v) and v == int(v) and abs(v) < 1e15:
            return str(int(v))
    return raw


def holm_adjust(pvalues):
    """Holm step-down adjusted p values, returned in the order of the input.

    Over the m values sorted ascending, the adjusted value of the i-th (0-based) is the running
    maximum of min(1, (m - i) * p).
    """
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [None] * m
    running = 0.0
    for rank, idx in enumerate(order):
        value = (m - rank) * pvalues[idx]
        if value > 1.0:
            value = 1.0
        if value > running:
            running = value
        adjusted[idx] = running
    return adjusted


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def num_text(v):
    return "" if v is None else repr(v)


def commit_group(t):
    """Group of Amendment 3 point 10 from the first commit of the file (unix seconds)."""
    if t is None:
        return "?"
    if t < T_GROUP_A_END:
        return "A"
    if t <= T_GROUP_B_END:
        return "B"
    return "C"


class Row(object):
    """One contrast. key is the tuple of the eight parts of the cell key."""

    __slots__ = ("uid", "stage", "source_file", "unit", "group", "protocol", "label", "encoder",
                 "cell", "arm", "comparator", "metric", "n_text", "n", "delta", "p", "lo", "hi",
                 "holm_stored", "key", "main_key", "alt_key", "p_against", "p_base", "p_table", "step",
                 "zero_one_sided", "pooled_of", "aside", "status", "also_duplicate", "dup_match",
                 "reading_class", "commit", "stored_holm_family", "stored_flags", "means_only",
                 "label_class", "comp_class", "kernel_kind", "mis_scaled", "mixed_weight",
                 "earlier_files", "mixed_files", "not_plain", "product_circuit", "pooled_cell",
                 "reading_kind", "tolerance", "class_name_rule", "class_what_it_is", "sel_status",
                 "sel_rule", "sel_fits", "sel_with_q", "sel_classical", "sel_unstored", "sel_picks",
                 "sel_out", "class_other", "dup_declared", "seed_set")

    def __init__(self, stage, source_file, unit, group, protocol, label, encoder, cell, arm,
                 comparator, metric, n_text, delta, p, lo, hi, holm_stored, key):
        self.uid = -1
        self.stage = stage  # 0 stored, 1 stage 1, 2 stage 2, 3 stage 2b
        self.source_file = source_file
        self.unit = unit
        self.group = group
        self.protocol = protocol
        self.label = label
        self.encoder = encoder
        self.cell = cell
        self.arm = arm
        self.comparator = comparator
        self.metric = metric
        self.n_text = n_text
        self.n = to_float(n_text)
        self.delta = delta
        self.p = p
        self.lo = lo
        self.hi = hi
        self.holm_stored = holm_stored
        self.key = key
        self.main_key = key
        self.alt_key = None
        self.p_against = None  # stored one-sided p that tests against the observed difference
        self.p_base = p  # p as read, before the switch --one-sided
        self.p_table = None  # stored rows: the p of the stored table (stored expression)
        self.step = None  # smallest step of the test where it is not 2^-n
        self.zero_one_sided = False  # one-sided p and a mean difference of exactly zero
        self.pooled_of = None
        self.aside = None  # reason why the row is set aside
        self.status = COUNTED
        self.also_duplicate = False
        self.dup_match = False  # equals a row of a declared source, whatever the status
        self.reading_class = ""
        self.commit = None
        self.stored_holm_family = None
        self.stored_flags = None
        self.means_only = False
        self.label_class = "real"
        self.comp_class = ""
        self.kernel_kind = KIND_PURE
        self.mis_scaled = False
        self.mixed_weight = False
        self.earlier_files = False
        self.mixed_files = False
        self.not_plain = False
        self.product_circuit = False
        self.pooled_cell = False
        self.reading_kind = ""
        self.tolerance = SAME_FIT_TOLERANCE
        self.class_name_rule = None  # comparator class by the rule of the names (stored version)
        self.class_what_it_is = None  # comparator class by what the comparator is (Amendment 7)
        self.sel_status = ""  # Amendment 7 point 1: status of a selecting or weighting arm
        self.sel_rule = ""
        self.sel_fits = 0  # fits behind the row (fact rows of its cell)
        self.sel_with_q = 0  # of these with a quantum or hybrid member
        self.sel_classical = 0
        self.sel_unstored = 0
        self.sel_picks = ""
        self.sel_out = False  # stored row left out of the complete version (classical in every fit)
        self.class_other = None  # Amendment 9 point 3: the class under the other reading
        self.dup_declared = False  # a duplicate under the rule of amendments 3 to 8
        self.seed_set = ""  # Amendment 9 point 6: the seed set that the protocol names

    def family(self):
        return (self.source_file, self.protocol, self.arm, self.comparator, self.metric)

    def cell_key(self):
        return KEY_SEPARATOR.join(self.key)

    def folder(self):
        return self.source_file.split("/", 1)[0]

    def in_version(self, version):
        """Versions of the stored census, formed from the flags of the row."""
        if version == "V1":
            return True
        if self.mis_scaled or self.mixed_weight:
            return False
        if version == "V2":
            return True
        if version == "V3":
            return not self.earlier_files
        return not self.mixed_files  # V3r

    def strong_comparator(self):
        return self.comp_class in STRONG_CLASSES


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


class Spec(object):
    """The JSON files of the specification, read at run time."""

    def __init__(self, folder):
        self.folder = folder
        reader_files = spec_file_names(folder, READER_FILE_PATTERN, READER_FILES_FIRST)
        unit_files = spec_file_names(folder, UNIT_FILE_PATTERN, ["lca_reading_units.json"])
        names = list(SPEC_FILES)
        for name in reader_files + unit_files + AMENDMENT7_FILES:
            if name not in names:
                names.append(name)
        self.paths = OrderedDict((name, os.path.join(folder, name)) for name in names)
        j = load_json(self.paths["lca_readers_stage2.json"])
        c = load_json(self.paths["lca_folder_classes.json"])
        b = load_json(self.paths["lca_readers_stage2b.json"]) \
            if os.path.isfile(self.paths["lca_readers_stage2b.json"]) else {}
        f = load_json(self.paths["lca_pair_facts.json"]) \
            if os.path.isfile(self.paths["lca_pair_facts.json"]) else {}
        self.readers = j.get("readers", [])
        self.readers_2b = b.get("readers", [])
        # reader lists after stage 2b (lca_readers_stage3.json and the like): the layout of the
        # stage 2b file; their readers can be paired readers or means-only readers
        self.later_files = [name for name in reader_files if name not in READER_FILES_FIRST]
        later = [load_json(self.paths[name]) for name in self.later_files]
        self.readers_later = []
        self.list_of_reader = {}
        self.later_lists = []  # (file name, stage number of its rows, label, readers)
        for position, (name, data) in enumerate(zip(self.later_files, later)):
            m = re.match(r"^lca_readers_stage(.*)\.json$", name)
            label = "stage " + (m.group(1) if m else name)
            LATER_STAGE_LABELS[4 + position] = label
            self.later_lists.append((name, 4 + position, label, data.get("readers", [])))
            for reader in data.get("readers", []):
                self.readers_later.append(reader)
                self.list_of_reader[reader.get("id")] = name
        self.stage1 = j.get("stage1", {})
        self.declarations = self.stage1.get("declarations", {})
        self.stage1_pooled = self.stage1.get("pooled_copies", [])
        self.file_md5 = dict(j.get("file_md5", {}))
        self.first_commit = dict(j.get("first_commit_unix", {}))
        self.problems = []
        for data in [b] + later:
            for name, value in data.get("file_md5", {}).items():
                if name in self.file_md5 and self.file_md5[name] != value:
                    self.problems.append("two md5 values for " + name)
                self.file_md5[name] = value
            for name, value in data.get("first_commit_unix", {}).items():
                if name in self.first_commit and self.first_commit[name] != value:
                    self.problems.append("two first commit times for " + name)
                self.first_commit[name] = value
        self.folders = c.get("folders", {})
        # fields of earlier readers that a decision of an amendment changes (stage 2b file and
        # every later file, in this order; a later file can change a reader of any list before it)
        self.overrides = OrderedDict()
        by_id = dict((r.get("id"), r) for r in self.readers + self.readers_2b + self.readers_later)
        for data in [b] + later:
            for rid, patch in data.get("overrides", {}).items():
                self.overrides[rid] = patch
                reader = by_id.get(rid)
                if reader is None:
                    self.problems.append("override names an unknown reader: " + str(rid))
                    continue
                for field, value in patch.items():
                    if field == "models":
                        for model, fields in value.items():
                            if model not in reader.get("models", {}):
                                self.problems.append("override names an unknown model of " + rid + ": "
                                                     + model)
                                continue
                            reader["models"][model].update(fields)
                    else:
                        reader[field] = value
        self.units = defaultdict(list)  # (source file, protocol) -> entries, longest cell prefix first
        self.n_units = 0
        for name in unit_files:  # the lists of units of every file are concatenated
            for unit in load_json(self.paths[name]).get("units", []):
                self.units[(unit.get("source_file"), unit.get("protocol") or "")].append(unit)
                self.n_units += 1
        for entries in self.units.values():
            entries.sort(key=lambda u: -len(u.get("cell_prefix") or ""))
        self.facts = {}
        for fact in f.get("facts", []):
            ident = (fact.get("source_file"), fact.get("quantum_arm"), fact.get("comparator"))
            if ident in self.facts:
                self.problems.append("two pair facts for " + " / ".join(str(x) for x in ident))
            self.facts[ident] = fact
        self.reader_ids = [r.get("id") for r in self.readers + self.readers_2b + self.readers_later]
        self.load_amendment7()
        self.load_amendment9()
        self.md5 = OrderedDict((name, md5_of(path) if os.path.isfile(path) else "absent")
                               for name, path in self.paths.items())

    def all_readers(self):
        return self.readers + self.readers_2b + self.readers_later

    def load_amendment9(self):
        """lca_repeat_facts.csv (Amendment 9 point 6): for a pair of rows of one reader with the
        same cell key, seed set, number of seeds and difference, what the tracked per-fit tables
        show. The file also marks the specification as that of Amendment 9: with it the one rule
        for repeats and the status of the pools of quantum kernels are the defaults."""
        self.paths[REPEAT_FACTS] = os.path.join(self.folder, REPEAT_FACTS)
        self.repeat_facts = {}  # identity of the later row and of the earlier row -> kind of evidence
        self.repeat_fact_rows = []
        self.repeat_fact_clashes = 0
        self.amendment9 = os.path.isfile(self.paths[REPEAT_FACTS])
        if not self.amendment9:
            del self.paths[REPEAT_FACTS]
            return
        with open(self.paths[REPEAT_FACTS], newline="", encoding="utf-8-sig") as fh:
            for raw in csv.DictReader(fh):
                later = (raw.get("reader", ""), raw.get("source_file", ""), raw.get("protocol", ""),
                         raw.get("data_or_label", ""), raw.get("encoder", ""), raw.get("cell", ""),
                         raw.get("quantum_arm", ""), raw.get("comparator", ""), raw.get("metric", ""))
                earlier = (raw.get("protocol_of_the_earlier_row", ""),
                           raw.get("quantum_arm_of_the_earlier_row", ""),
                           raw.get("comparator_of_the_earlier_row", ""))
                kind = (raw.get("evidence") or "").split(":", 1)[0].strip()
                if (later, earlier) in self.repeat_facts and self.repeat_facts[(later, earlier)] != kind:
                    self.repeat_fact_clashes += 1
                self.repeat_facts[(later, earlier)] = kind
                self.repeat_fact_rows.append((later, earlier, kind, raw.get("seed_set", ""),
                                              raw.get("n_seeds", "")))

    def load_amendment7(self):
        """Fit-level facts of the selecting and weighting arms, the sets of fits behind each source
        file, and the comparator classes by what the comparator is. Without the files the rules
        of Amendment 7 are not applied (the census of stage 2c)."""
        self.sel_facts = defaultdict(list)  # (set of fits, arm) -> fact rows
        self.sel_arms = defaultdict(list)  # set of fits -> arms
        self.sel_fact_rows = []
        self.sel_sources = defaultdict(list)  # source file -> entries of the sources file
        self.sel_fit_sets = []
        self.sel_unknown_sets = []
        self.class_entries = defaultdict(list)  # (source file, comparator) -> entries
        self.n_class_entries = self.n_class_changed = 0
        self.lifted = []
        self.amendment7 = all(os.path.isfile(self.paths[name]) for name in AMENDMENT7_FILES)
        if not self.amendment7:
            return
        with open(self.paths[SELECTION_FACTS], newline="", encoding="utf-8-sig") as fh:
            for raw in csv.DictReader(fh):
                fact = SelectionFact(raw)
                self.sel_fact_rows.append(fact)
                self.sel_facts[(fact.fit_set, fact.arm)].append(fact)
        self.sel_fit_sets = sorted(set(fact.fit_set for fact in self.sel_fact_rows))
        for fit_set, arm in self.sel_facts:
            self.sel_arms[fit_set].append(arm)
        for entry in load_json(self.paths[SELECTION_SOURCES]).get("sources", []):
            # the text of an entry can name several sets of fits: every set whose name occurs in it
            text = entry.get("fit_set") or ""
            entry["__sets"] = [name for name in self.sel_fit_sets if name in text]
            if not entry["__sets"]:
                self.sel_unknown_sets.append(str(entry.get("source_file")) + ": " + text)
            self.sel_sources[entry.get("source_file")].append(entry)
        for entry in load_json(self.paths[COMPARATOR_CLASSES]).get("classes", []):
            self.n_class_entries += 1
            if entry.get("changed") == "yes":
                self.n_class_changed += 1
            self.class_entries[(entry.get("source_file"), entry.get("comparator"))].append(entry)
        # the blanket set-aside of Amendment 5 no longer holds for the q2sar readers named by
        # Amendment 7: their rows follow the rule of the fits
        for reader in self.all_readers():
            if reader.get("id") in LIFTED_BLANKET and reader.get("set_aside_rows"):
                kept = [e for e in reader["set_aside_rows"] if e.get("reason") != ASIDE_PICK_UNKNOWN]
                if len(kept) != len(reader["set_aside_rows"]):
                    reader["set_aside_rows"] = kept
                    self.lifted.append(reader.get("id"))


def spec_file_names(folder, pattern, first):
    """Files of the specification folder whose name fits the pattern: the names of `first` in
    their order, then the others by name."""
    try:
        names = sorted(n for n in os.listdir(folder) if re.match(pattern, n))
    except OSError:
        names = []
    head = [n for n in first if n in names]
    return head + [n for n in names if n not in head]


def whole_number(text):
    t = (text or "").strip()
    return int(float(t)) if t else None


class SelectionFact(object):
    """One row of lca_selection_facts.csv: a set of fits, label, encoder, q, size and arm."""

    __slots__ = ("group", "fit_set", "label", "encoder", "q", "size", "arm", "rule_kind", "fits",
                 "with_q", "classical", "unstored", "picks", "members_classical")

    def __init__(self, raw):
        self.members_classical = whole_number(raw.get("members_classical"))
        self.group = raw.get("group", "")
        self.fit_set = raw.get("fit_set", "")
        self.label = raw.get("label", "")
        self.encoder = raw.get("encoder", "")
        self.q = to_float(raw.get("q"))
        self.size = raw.get("size", "")
        self.arm = raw.get("arm", "")
        self.rule_kind = raw.get("rule_kind", "")
        self.fits = whole_number(raw.get("fits")) or 0
        self.with_q = whole_number(raw.get("fits_with_a_quantum_member")) or 0
        self.classical = whole_number(raw.get("fits_classical_only")) or 0
        self.unstored = whole_number(raw.get("fits_not_stored")) or 0
        self.picks = raw.get("picks", "")

    def not_stored(self):
        """No pick or weight of any fit of the row is stored in a tracked file."""
        return self.fits > 0 and self.unstored == self.fits

    def column(self):
        """Column of the table of the amendment: every fit, some fits, no fit, not stored."""
        if self.not_stored():
            return 3
        if self.with_q == self.fits:
            return 0
        return 2 if self.with_q == 0 and self.unstored == 0 else 1


class Inputs(object):
    """Reads the tables and keeps the list of structural checks."""

    def __init__(self, res, spec):
        self.res = res
        self.spec = spec
        self.checks = []  # (name, expected, found, ok)
        self.notes = []
        self.float_mode = "exact"  # --float
        self.pair_order = "file"  # --pair-order
        self.best_sets = "one-role"  # --best-sets
        self.turned = OrderedDict()  # rows without a p that are duplicates of a row with the test
        self.stored_untested_partners = 0
        self.class_stats = (0, 0, [])  # Amendment 7: checks of the comparator classes
        self.selection_notes = Counter()  # Amendment 7: cases met while the fits were matched
        self.picks = None  # Amendment 9 point 1: the picks table, by the identity of the row
        self.picks_used = set()
        self.picks_problems = Counter()
        self.repeat_moves = OrderedDict()  # Amendment 9 point 6: what the one rule moves, per reader
        self.repeat_units = {}  # reader -> [source file, means only, declared repeats inside its table]
        self.repeat_stats = Counter()

    def load_picks(self):
        """picks_by_row_all.csv of the folder of the selection picks (Amendment 9 point 1). Only
        the identity of the row and the columns of picks and weights are read: the columns that
        repeat a difference of the census are never touched."""
        path = self.path(PICKS_TABLE)
        if not os.path.isfile(path):
            return
        self.check("md5 of " + PICKS_TABLE + " as Amendment 9 states it", PICKS_TABLE_MD5, md5_of(path))
        self.picks = {}
        wanted = ("source_file", "protocol", "data_or_label", "encoder", "cell", "quantum_arm", "comparator",
                  "metric", "means_only", "status_class", "resolution", "fits", "fits_with_a_quantum_member",
                  "fits_classical_only", "fits_without_a_stored_quantum_member", "quantum_weight_mean", "picks")
        with open(path, newline="", encoding="utf-8-sig") as fh:
            reader = csv.reader(fh)
            header = next(reader, [])
            position = dict((name, i) for i, name in enumerate(header))
            for name in wanted:
                if name not in position:
                    self.picks_problems["column missing: " + name] += 1
            if self.picks_problems:
                return
            for fields in reader:
                raw = dict((name, fields[position[name]] if position[name] < len(fields) else "")
                           for name in wanted)
                ident = (raw["source_file"], raw["protocol"], raw["data_or_label"], raw["encoder"], raw["cell"],
                         raw["quantum_arm"], raw["comparator"], raw["metric"], raw["means_only"].strip() == "1")
                if ident in self.picks:
                    self.picks_problems["identity held more than once"] += 1
                self.picks[ident] = raw

    def path(self, rel):
        return os.path.join(self.res, *rel.split("/"))

    def check(self, name, expected, found):
        self.checks.append((name, expected, found, expected == found))

    def note(self, text):
        if text not in self.notes:
            self.notes.append(text)

    def table(self, rel, md5_from="folder"):
        path = self.path(rel)
        if not os.path.isfile(path):
            self.check("file present: " + rel, "yes", "no")
            return [], []
        with open(path, newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
            header = list(reader.fieldnames or [])
        if md5_from == "spec":
            pinned = self.spec.file_md5.get(rel)
            if pinned is None:
                self.check("file_md5 of the reader lists has an entry: " + rel, "yes", "no")
            else:
                self.check("md5 as in the reader lists: " + rel, pinned.lower(), md5_of(path))
        elif md5_from == "folder":
            self.md5_check(rel)
        return header, rows

    def md5_check(self, rel):
        """Compare the md5 of a file with the checksums.md5 of its folder, where it is listed."""
        folder, name = rel.split("/", 1)
        listing = os.path.join(self.res, folder, "checksums.md5")
        if not os.path.isfile(listing):
            self.note("md5 not checked (no checksums.md5 in the folder): " + rel)
            return
        pinned = None
        with open(listing, encoding="utf-8") as fh:
            for line in fh:
                parts = line.strip().split(None, 1)
                if len(parts) == 2 and parts[1].lstrip("*").lstrip("./") == name:
                    pinned = parts[0].lower()
        if pinned is None:
            self.note("md5 not checked (file not listed in the checksums.md5 of its folder): " + rel)
            return
        self.check("md5 as in checksums.md5: " + rel, pinned, md5_of(self.path(rel)))


# --------------------------------------------------------------------------------------------
# stored rows
# --------------------------------------------------------------------------------------------


def name_comparator_class(name):
    """Comparator class from the comparator name, for the rows of stage 1. The stored function
    comparator_class is not in the runbook; this follows the pattern of the 43 stored names (rule
    R5: stage 1 names are written so that the stored function gives the class of the README)."""
    lowered = name.lower()
    if "unbal" in lowered:
        return CLASS_UNWEIGHTED
    if lowered.startswith("best"):
        return CLASS_BEST
    if "cv" in lowered or "tuned" in lowered or lowered.startswith("bar_") \
            or re.match(r"^c\d+[a-z]*_", lowered):
        return CLASS_TUNED
    return CLASS_UNTUNED


def one_qubit_count(cell):
    """The one qubit count of a cell text, or None where it holds none, several or a range."""
    tokens = re.findall(r"q\s*\d+(?:\s*(?:-|to)\s*\d+)?", cell)
    if len(tokens) != 1 or re.search(r"\d\s*(?:-|to)\s*\d", tokens[0]):
        return None
    return int(re.search(r"\d+", tokens[0]).group(0))


def read_stored(inp):
    header, raw = inp.table(STORED_TABLE)
    path = inp.path(STORED_TABLE)
    if os.path.isfile(path):
        inp.check("md5 of the stored table (runbook section 2)", STORED_TABLE_MD5, md5_of(path))
    rows = []
    n_class_differs = 0
    for r in raw:
        source_file = r["source_file"]
        protocol = r["protocol"] or ""
        encoder_key = r["encoder"]
        mixed = source_file.startswith(STORED_MIXED_PREFIX) and r["encoder"] == STORED_MIXED_ENCODER
        if mixed:
            encoder_key = encoder_key + MIXED_SUFFIX
        # Amendment 3 point 6: line "stored:" + file, stored protocol as the preprocessing arm,
        # stored arm and comparator names as the roles
        key = ("stored:" + source_file, r["data_or_label"], encoder_key, r["cell"], protocol,
               r["quantum_arm"], r["comparator"], r["metric"])
        row = Row(0, source_file, source_file, None, protocol, r["data_or_label"], r["encoder"],
                  r["cell"], r["quantum_arm"], r["comparator"], r["metric"], r.get("n_seeds", ""),
                  to_float(r["delta_quantum_minus_comparator"]), to_float(r["p_two_sided"]),
                  to_float(r["interval_lo"]), to_float(r["interval_hi"]),
                  to_float(r["holm_stored_in_source"]), key)
        row.p_table = row.p
        row.reading_class = STORED_CLASS
        row.stored_holm_family = to_float(r.get("p_holm_family"))
        row.stored_flags = (r.get("ahead_after_holm", ""), r.get("behind_after_holm", ""),
                            r.get("ahead_after_both_holm", ""))
        # Amendment 5 point 5 (label class) and the flags of the stored census (its runbook, section 1)
        if source_file in STORED_PUBLIC_FILES:
            row.label_class = "public"
        elif source_file in STORED_PLANTED_FILES:
            row.label_class = "planted"
        else:
            row.label_class = "real"
        row.comp_class = r.get("comparator_class", "")
        if name_comparator_class(r["comparator"]) != row.comp_class:
            n_class_differs += 1
        row.kernel_kind = KIND_HYBRID if r["quantum_arm"].startswith("H") else KIND_PURE
        row.mis_scaled = r["quantum_arm"] in STORED_MIS_SCALED_ARMS
        if source_file in STORED_WEIGHT_NAME_FILES:
            row.mixed_weight = ("unbal" in r["quantum_arm"]) != ("unbal" in r["comparator"])
        row.earlier_files = source_file.startswith(STORED_MIXED_PREFIX)
        row.mixed_files = mixed
        row.pooled_cell = one_qubit_count(r["cell"]) is None
        row.reading_kind = KIND_STORED_ROW
        rows.append(row)
    inp.check("stored table: rows", STORED_ROWS_EXPECTED, len(rows))
    inp.check("stored table: families", STORED_FAMILIES_EXPECTED, len(set(r.family() for r in rows)))
    inp.check("stored comparator names whose class the name pattern used for stage 1 gets wrong", 0,
              n_class_differs)
    read_stored_one_sided(inp, rows)
    return rows


def read_stored_one_sided(inp, stored):
    """Amendment 5 point 1: the stored one-sided p of b02_contrasts.csv and b01b_cells.csv is read
    again for the stored rows whose mean difference is not above zero."""
    for rel, key_of_file, key_of_row, step in (
            (STORED_B02, lambda r: (r["label"], r["model"], r["a"], r["b"]),
             lambda s: (s.label, s.encoder, s.arm, s.comparator), None),
            (STORED_B01B, lambda r: (r["family"], r["a"], r["b"]),
             lambda s: (s.protocol, s.arm, s.comparator), 1.0 / (MONTE_CARLO_DRAWS + 1.0))):
        header, raw = inp.table(rel, md5_from="none")
        index = defaultdict(list)
        for r in raw:
            index[key_of_file(r)].append(r)
        rows = [s for s in stored if s.source_file == rel]
        n_found = 0
        n_expression_differs = 0
        n_concerned = 0
        for s in rows:
            partners = index.get(key_of_row(s), [])
            partners = [r for r in partners if s.delta is not None and to_float(r["mean"]) is not None
                        and abs(to_float(r["mean"]) - s.delta) <= 1e-12]
            if len(partners) != 1:
                continue
            n_found += 1
            one_sided = to_float(partners[0]["p_better"])
            s.step = step
            if one_sided is None:
                continue
            if s.delta > 0:
                expected = min(1.0, 2.0 * one_sided)
            elif rel == STORED_B01B or one_sided >= 1.0:
                expected = 1.0
            else:
                expected = min(1.0, 2.0 * (1.0 - one_sided))
            if s.p_table is None or abs(expected - s.p_table) > 1e-12:
                n_expression_differs += 1
            if s.delta <= 0:
                s.p_against = one_sided
                s.zero_one_sided = s.delta == 0
                n_concerned += 1
        inp.check("stored rows found again with their mean in " + rel, len(rows), n_found)
        inp.check("stored rows of " + rel + " whose stored p the stored expression does not give", 0,
                  n_expression_differs)
        inp.note("stored rows of " + rel + " with a mean difference not above zero (one-sided p read "
                 "again): " + str(n_concerned))


# --------------------------------------------------------------------------------------------
# stage 1 readers (runbook section 3, Amendments 1 and 2; keys by Amendment 3 points 6 and 16)
# --------------------------------------------------------------------------------------------


def read_scale(inp, rel, protocol_of, prep_of, group_of, rows_expected, qualify_expected):
    """Files 1 to 4: every row is a quantum arm minus a classical comparator."""
    header, raw = inp.table(rel)
    out = []
    for r in raw:
        code = r["contrast"].split("_")[0]
        if code not in SCALE_CONTRASTS:
            inp.note("unknown contrast name in " + rel + ": " + r["contrast"])
            continue
        arm, comparator = SCALE_CONTRASTS[code]
        cell = "q" + r["q_label"]
        key = (LINE_SCALE, "insurance", r["model"], cell, prep_of(r), arm,
               SCALE_COMPARATOR_ROLE[comparator], r["metric"])
        out.append(Row(1, rel, "S1:" + rel, group_of(r), protocol_of(r), "insurance", r["model"], cell,
                       arm, comparator, r["metric"], r["n_seeds"], to_float(r["mean_diff"]),
                       to_float(r["p_signflip"]), to_float(r["ci90_lo"]), to_float(r["ci90_hi"]),
                       to_float(r["p_ttest_holm"]), key))
    inp.check("rows in file: " + rel, rows_expected, len(raw))
    inp.check("rows that qualify: " + rel, qualify_expected, len(out))
    return out


def classical_role(name, best_sets):
    if name in ("svm_rbf_cv", "rbf_rep", "rbf_wide"):
        return "tuned RBF SVM"
    if name.startswith("best:"):
        return "best classical model" if best_sets == "one-role" else name
    return name


def is_quantum_name(name):
    return name.startswith("r1_") or name.startswith("r2_")


def finding_comparator_role(name, best_sets, rbf_role):
    """Comparator role in the finding-label line. Section 4 (order, item 2) merges r2_tuned and
    r2_tuned_base and names no other role of this line, so every other model keeps its own name
    as its role: svm_rbf_cv is "svm_rbf_cv", the string the readers of the line write
    (lca_readers_stage3.json, Amendment 8 point 2: a cell that existed keeps its cell key). The
    best classical models are one role (Amendment 2). rbf_role "band-line": the role text that
    section 4 gives for the scale and band lines, "tuned RBF SVM", which this script carried
    over to this line up to stage 2d; with it a later reading of these cells by a reader list
    does not meet the stage 1 rows."""
    if name.startswith("best:"):
        return "best classical model" if best_sets == "one-role" else name
    if rbf_role == "band-line" and name == "svm_rbf_cv":
        return "tuned RBF SVM"
    return name


def read_finding(inp, rel, seeds_set_expected, protocol, best_sets, rbf_role="own-name"):
    """Files 5: six finding labels, contrast R-C1 (quantum minus quantum) dropped."""
    header, raw = inp.table(rel)
    rank = dict((name, i) for i, name in enumerate(FINDING_CONTRAST_ORDER))
    kept = []
    n_rule_differs = 0
    n_seed_set_differs = 0
    for position, r in enumerate(raw):
        by_name = r["contrast"] not in FINDING_NOT_QUALIFYING
        by_rule = is_quantum_name(r["first"]) and not is_quantum_name(r["second"])
        if by_name != by_rule:
            n_rule_differs += 1
        if r["seeds_set"] != seeds_set_expected:
            n_seed_set_differs += 1
        if not by_name:
            continue
        if r["contrast"] not in rank or r["first"] not in FINDING_QUANTUM_ROLE:
            inp.note("unknown contrast or model name in " + rel + ": " + r["contrast"] + ", " + r["first"])
            continue
        cell = "q" + r["q"]
        key = (LINE_FINDING, r["label"], r["model"], cell, "", FINDING_QUANTUM_ROLE[r["first"]],
               finding_comparator_role(r["second"], best_sets, rbf_role), r["metric"])
        row = Row(1, rel, "S1:" + rel, None, protocol, r["label"], r["model"], cell, r["first"],
                  r["second"], r["metric"], r["n_seeds"], to_float(r["delta_mean"]),
                  to_float(r["p_signflip_two_sided"]), to_float(r["two_lo90"]),
                  to_float(r["two_hi90"]), to_float(r["p_holm_family"]), key)
        kept.append((rank[r["contrast"]], position, row))
    kept.sort(key=lambda t: (t[0], t[1]))
    inp.check("rows in file: " + rel, 1560, len(raw))
    inp.check("rows that qualify: " + rel, 1440, len(kept))
    inp.check("rows where rule R3 on the model names differs from dropping R-C1: " + rel, 0, n_rule_differs)
    inp.check("rows whose seeds_set is not '" + seeds_set_expected + "': " + rel, 0, n_seed_set_differs)
    return [t[2] for t in kept]


def read_band(inp, rel, not_qualifying, rows_expected, qualify_expected, best_sets):
    """Files 6 and 7: two-repetition band cells on the insurance label."""
    header, raw = inp.table(rel)
    kept = []
    n_rule_differs = 0
    for position, r in enumerate(raw):
        by_name = r["family"] not in not_qualifying
        by_rule = is_quantum_name(r["first"]) and not is_quantum_name(r["second"])
        if by_name != by_rule:
            n_rule_differs += 1
        if not by_name:
            continue
        if r["first"] not in BAND_QUANTUM_ROLE or r["seeds_set"] not in BAND_SEED_ORDER:
            inp.note("unknown model or seed set in " + rel + ": " + r["first"] + ", " + r["seeds_set"])
            continue
        cell = "q" + r["q"]
        comparator = BAND_COMPARATOR_NAME.get(r["second"], r["second"])
        key = (LINE_BANDS, "insurance", r["model"], cell, r["prep"], BAND_QUANTUM_ROLE[r["first"]],
               classical_role(r["second"], best_sets), r["metric"])
        row = Row(1, rel, "S1:" + rel, r["seeds_set"], r["seeds_set"] + "/" + r["prep"], "insurance",
                  r["model"], cell, r["first"], comparator, r["metric"], r["n_seeds"],
                  to_float(r["delta_mean"]), to_float(r["p_signflip_two_sided"]),
                  to_float(r["two_lo90"]), to_float(r["two_hi90"]), to_float(r["p_holm_family"]), key)
        kept.append((BAND_SEED_ORDER[r["seeds_set"]], position, row))
    kept.sort(key=lambda t: (t[0], t[1]))
    inp.check("rows in file: " + rel, rows_expected, len(raw))
    inp.check("rows that qualify: " + rel, qualify_expected, len(kept))
    inp.check("rows where rule R3 on the model names differs from the families dropped: " + rel, 0,
              n_rule_differs)
    return [t[2] for t in kept]


def engineered_comparator(name, inp, rel):
    """Name written in the census (rule R5, Amendment 1 point 2) and comparator role (section 4)."""
    if name.startswith("best classical model"):
        return name, "best classical model"
    if name.startswith("retuned perceptron"):
        return name, "perceptron"
    if name.startswith("retuned gradient boosting"):
        return name, "gradient boosting"
    if name == "perceptron at the widest stage":
        return "tuned " + name, "perceptron"
    if name.startswith("RBF kernel ridge"):
        return "tuned " + name, "RBF kernel ridge"
    if name.startswith("RBF SVM"):
        return "tuned " + name, "tuned RBF SVM"
    if name.startswith("linear SVM"):
        return "tuned " + name, "tuned linear SVM"
    inp.note("comparator name not named by the runbook in " + rel + ": " + name)
    return name, name


def engineered_unit_tag(selection, inp):
    """Selections of stage 1 file 8 as separate units for the declarations of the same fits."""
    first_word = selection.split(" ")[0]
    if first_word == "A":
        return "#A"
    if first_word == "B":
        return "#B"
    if selection == "reference: stored run":
        return "#ref-stored"
    if selection == "reference: this run with the stored caps":
        return "#ref-caps"
    if selection.startswith("reference: stored quantum SVM against"):
        return "#ref-mixed"
    inp.note("selection of stage 1 file 8 without a unit name: " + selection)
    return "#" + selection


def read_engineered(inp, rel, which, rows_expected):
    """Files 8, 9 and 10: engineered labels, one row per encoder, seed set and comparator."""
    header, raw = inp.table(rel)
    selections = []
    if which == 8:
        for r in raw:
            if r["selection"] not in selections:
                selections.append(r["selection"])
        ordered = []
        for prefix in ENG_SELECTION_ORDER_PREFIX:
            ordered += [s for s in selections if s.split(" ")[0] == prefix]
        ordered += [s for s in selections if s not in ordered]
        selection_rank = dict((s, i) for i, s in enumerate(ordered))
    kept = []
    for position, r in enumerate(raw):
        unit = "S1:" + rel
        if which == 8:
            protocol = r["selection"] + "/" + r["seedset"]
            arm = r["quantum_arm"]
            sort = (selection_rank[r["selection"]], ENG_SEED_ORDER.get(r["seedset"], 99), position)
            unit = unit + engineered_unit_tag(r["selection"], inp)
        elif which == 9:
            protocol = "combined/" + r["seedset"]
            arm = r["quantum_arm"]
            sort = (0, 0, position)
        else:
            protocol = "widest stage " + r["widest_stage"] + "/" + r["seedset"]
            arm = ENG_F10_ARM
            sort = (0, 0, position)
        comparator, role = engineered_comparator(r["comparator"], inp, rel)
        key = (LINE_FAVOURABLE, ENG_KEY_LABEL, r["model"], ENG_KEY_CELL, "", ENG_QUANTUM_ROLE, role,
               ENG_METRIC)
        row = Row(1, rel, unit, r["seedset"], protocol, ENG_LABEL, r["model"], ENG_CELL, arm,
                  comparator, ENG_METRIC, r["n_seeds"], to_float(r["delta_mean"]),
                  to_float(r["p_two_sided"]), None, None, to_float(r["p_adjusted"]), key)
        kept.append((sort, row))
    kept.sort(key=lambda t: t[0])
    inp.check("rows in file: " + rel, rows_expected, len(raw))
    inp.check("rows that qualify: " + rel, rows_expected, len(kept))
    return [t[1] for t in kept]


def read_shots_or_noise(inp, rel, which, rows_expected, qualify_expected):
    """Files 11 and 12: only the contrast q_minus_rbfcv is quantum minus classical."""
    header, raw = inp.table(rel)
    out = []
    n_one_sided = 0
    for r in raw:
        if r["contrast"] != "q_minus_rbfcv":
            continue
        metric = METRIC_RENAME.get(r["metric"], r["metric"])
        cell = "q" + r["q"]
        p = to_float(r["p_signflip"])
        if r.get("p_kind", "two_sided") == "one_sided" and p is not None:
            p = min(1.0, 2.0 * p)
            n_one_sided += 1
        alt_key = None
        if which == 11:
            line = LINE_SHOTS
            arm = "qsvm_rule (" + r["level"] + ")"
        else:
            line = LINE_NOISE
            arm = "qsvm (" + r["level"] + ", " + r["mode"] + ", " + r["proj"] + ")"
            alt_key = (line, "insurance", r["model"], cell, "",
                       "qsvm (" + r["level"] + ", " + r["mode"] + ")", "tuned RBF SVM", metric)
        key = (line, "insurance", r["model"], cell, "", arm, "tuned RBF SVM", metric)
        row = Row(1, rel, "S1:" + rel, None, "", "insurance", r["model"], cell, arm, "svm_rbf_cv",
                  metric, r["n_seeds"], to_float(r["delta_mean"]), p, to_float(r["t90_low"]),
                  to_float(r["t90_high"]), to_float(r["p_holm"]), key)
        row.alt_key = alt_key
        out.append(row)
    inp.check("rows in file: " + rel, rows_expected, len(raw))
    inp.check("rows that qualify: " + rel, qualify_expected, len(out))
    inp.check("qualifying rows with a one-sided p (doubled): " + rel, 0, n_one_sided)
    return out


def read_echo(inp, rel):
    """File 13: each row holds two contrasts, no p stored; keyed on the stored echo file."""
    header, raw = inp.table(rel)
    out = []
    for r in raw:
        cell = "d=" + r["d"] + " N=full"
        for comparator, col, lo, hi in (
                ("rbf_tuned", "gap_q_rbf", "gap_lo90", "gap_hi90"),
                ("logreg_tuned", "gap_q_logreg", "gap_q_logreg_lo90", "gap_q_logreg_hi90")):
            key = (LINE_ECHO, r["label"], r["encoder"], cell, "", ECHO_ARM, comparator, "auc")
            out.append(Row(1, rel, "S1:" + rel, None, "split " + r["split_seed"], r["label"],
                           r["encoder"], cell, ECHO_ARM, comparator, "auc", "1", to_float(r[col]),
                           None, to_float(r[lo]), to_float(r[hi]), None, key))
    inp.check("rows in file: " + rel, 80, len(raw))
    inp.check("rows that qualify: " + rel, 160, len(out))
    return out


def read_stage1(inp, best_sets, finding_rbf_role="own-name"):
    """All stage 1 rows in the stage 1 order (section 4 and Amendment 1)."""
    rows = []

    def no_group(r):
        return None

    rows += read_scale(inp, F1_SCALE_NEW, lambda r: "seeds 10 to 19/" + r["prep"],
                       lambda r: r["prep"], no_group, 924, 924)
    rows += read_scale(inp, F2_SCALE_POOLED, lambda r: "seeds 0 to 19 pooled/" + r["prep"],
                       lambda r: r["prep"], no_group, 924, 924)
    wide = read_scale(inp, F3_SCALE_WIDE, lambda r: "reading " + r["reading"] + "/stage " + r["stage"],
                      lambda r: SCALE_WIDE_PREP, lambda r: r["reading"], 1980, 1980)
    inp.check("rows without a sign-flip p: " + F3_SCALE_WIDE, 660, sum(1 for r in wide if r.p is None))
    rows += wide
    for side in F4_SIDES:
        for reading in F4_READINGS:
            rel = "2026-11_scale_v3_cpu_check/paired_tests_" + side + "_" + reading + ".csv"
            prefix = side + "/reading " + reading + "/"
            rows += read_scale(inp, rel, lambda r, prefix=prefix: prefix + r["prep"],
                               lambda r: r["prep"], lambda r, reading=reading: reading, 924, 924)
    for rel, seeds_set, protocol in F5_FILES:
        rows += read_finding(inp, rel, seeds_set, protocol, best_sets, finding_rbf_role)
    rows += read_band(inp, F6_BAND_STORED, (), 2160, 2160, best_sets)
    rows += read_band(inp, F7_BAND_WIDE, BAND_NOT_QUALIFYING, 1440, 1080, best_sets)
    rows += read_engineered(inp, F8_ENG, 8, 120)
    rows += read_engineered(inp, F9_ENG_COMBINED, 9, 6)
    rows += read_engineered(inp, F10_ENG_WIDEST, 10, 18)
    rows += read_shots_or_noise(inp, F11_SHOTS, 11, 520, 220)
    rows += read_shots_or_noise(inp, F12_NOISE, 12, 52, 28)
    rows += read_echo(inp, F13_ECHO)
    inp.check("stage 1 rows read", STAGE1_ROWS_EXPECTED, len(rows))
    return rows


def stage1_reading_kind(r):
    """Reading kind of a stage 1 row (Amendment 1 point 4, Amendment 2 point 1)."""
    rel = r.source_file
    by_seed_set = {"s0_9": RK_FIRST_SEEDS, "s10_19": RK_OTHER_SEEDS, "pooled20": RK_POOLED,
                   "s0-9": RK_FIRST_SEEDS, "s10-19": RK_OTHER_SEEDS, "s0-19": RK_POOLED}
    if rel == F1_SCALE_NEW:
        return RK_OTHER_SEEDS
    if rel == F2_SCALE_POOLED:
        return RK_POOLED
    if rel == F3_SCALE_WIDE:
        stage = r.protocol.rsplit("stage ", 1)[-1]
        if stage == "0":
            return RK_STORED_GRIDS
        return RK_SENSITIVITY_ADDED if stage == "9" else RK_WIDER_GRID
    if rel.startswith("2026-11_scale_v3_cpu_check/"):
        return RK_HARDWARE
    for name, seeds_set, protocol in F5_FILES:
        if rel == name:
            if r.arm == "r2_tuned_base":
                return RK_WIDER_GRID
            if seeds_set == "disc" and r.arm == "r2_tuned" and r.comparator in ("best:pca", "best:full"):
                return RK_OTHER_CANDIDATES
            return {"disc": RK_FIRST_SEEDS, "holdout": RK_OTHER_SEEDS, "pooled20": RK_POOLED}[seeds_set]
    if rel == F6_BAND_STORED:
        if r.group == "s0_9" and r.comparator in ("best:full", "best:pool"):
            return RK_OTHER_CANDIDATES
        return by_seed_set.get(r.group, "")
    if rel == F7_BAND_WIDE:
        if r.arm == "r2_rep" and r.comparator == BAND_COMPARATOR_NAME["rbf_rep"]:
            return RK_STORED_GRIDS
        return RK_WIDER_GRID
    if rel == F8_ENG:
        if r.unit.endswith("#A"):
            return by_seed_set.get(r.group, "")
        return RK_SENSITIVITY_SELECTION if r.unit.endswith("#B") else RK_REFERENCE
    if rel == F9_ENG_COMBINED:
        return RK_LARGER_CANDIDATES
    if rel == F10_ENG_WIDEST:
        return RK_REFERENCE
    if rel in (F11_SHOTS, F12_NOISE):
        return RK_FIRST_SEEDS
    if rel == F13_ECHO:
        return RK_OTHER_SEEDS
    return ""


def stage1_weighting(spec):
    """(folder, side) -> list of (model names or None for every model, weighted), from the block
    stage1 > models of the reader list (how the weighting of the stage 1 models was established)."""
    table = defaultdict(list)
    for folders, entries in (spec.stage1.get("models") or {}).items():
        for folder in [f.strip() for f in folders.split(",")]:
            for entry in entries:
                text = re.sub(r"\s*\([^)]*\)", "", str(entry.get("model", "")))
                names = None if text.strip().lower().startswith("every") \
                    else [t.strip() for t in text.split(",") if t.strip()]
                table[(folder, str(entry.get("side", ""))[:1].lower())].append((names, entry.get("weighted")))
    return table


def stage1_weighted(table, folder, side, name):
    """Weighting of a written stage 1 model, or None where the block names no such model."""
    for names, weighted in table.get((folder, side), []):
        if names is None or any(n == name or n in name for n in names):
            return weighted
    return None


def annotate_stage1(inp, rows):
    """Label class, comparator class, kernel kind, level, reading kind and the mixed-weight flag of
    the stage 1 rows. No stage 1 row is on the earlier or mixed files or has a mis-scaled arm
    (section 1); the weighting of both sides comes from the reader list (Amendment 3 point 7)."""
    weighting = stage1_weighting(inp.spec)
    not_established = set()
    for r in rows:
        r.comp_class = name_comparator_class(r.comparator)
        r.kernel_kind = KIND_PURE
        engineered = r.source_file in (F8_ENG, F9_ENG_COMBINED, F10_ENG_WIDEST)
        r.label_class = "engineered" if engineered else "real"
        r.pooled_cell = engineered  # Amendment 3 point 16: a pooled cell
        r.reading_kind = stage1_reading_kind(r)
        q_weighted = stage1_weighted(weighting, r.folder(), "q", r.arm)
        c_weighted = stage1_weighted(weighting, r.folder(), "c", r.comparator)
        r.mixed_weight = q_weighted in (0, 1) and c_weighted in (0, 1) and q_weighted != c_weighted
        if q_weighted not in (0, 1):
            not_established.add(r.folder() + ": " + r.arm)
        if c_weighted not in (0, 1):
            not_established.add(r.folder() + ": " + r.comparator)
    inp.note("stage 1 rows flagged mixed-weight from the block stage1 > models of the reader list: %d"
             % sum(1 for r in rows if r.mixed_weight))
    for name in sorted(not_established):
        inp.note("stage 1 model whose weighting the reader list does not state (its rows stay in every "
                 "version): " + name)


# --------------------------------------------------------------------------------------------
# stages 2 and 2b: interpreter of the reader lists (Amendment 3 point 14, Amendment 5 point 2)
# --------------------------------------------------------------------------------------------


def field_matches(raw, value):
    """A field of the CSV against a value of a condition (text, or a number of the JSON)."""
    if raw is None:
        raw = ""
    if isinstance(value, bool):
        return raw.strip().lower() == str(value).lower()
    if isinstance(value, (int, float)):
        v = to_float(raw)
        return v is not None and v == value
    return raw == value or cell_text(raw) == value


def condition_holds(row, cond):
    col, op = cond[0], cond[1]
    value = cond[2] if len(cond) > 2 else None
    raw = row.get(col)
    if raw is None:
        raw = ""
    if op == "in":
        return any(field_matches(raw, v) for v in value)
    if op == "not_in":
        return not any(field_matches(raw, v) for v in value)
    if op in ("startswith", "not_startswith"):
        prefixes = value if isinstance(value, list) else [value]
        hit = any(raw.startswith(str(p)) for p in prefixes)
        return hit if op == "startswith" else not hit
    if op == "notnull":
        return raw.strip() != "" and raw.strip() not in PANDAS_NA_TEXT
    raise ValueError("unknown operator in a where condition: " + str(op))


class ReaderProblems(object):
    """What the structural checks need to know about one reader."""

    def __init__(self):
        self.missing_columns = set()
        self.uncovered = Counter()  # (field, rendered value) not in a map that has no default
        self.unknown_models = Counter()
        self.wrong_side = Counter()
        self.unreadable_numbers = Counter()
        self.missing_delta = 0
        self.missing_n = 0
        self.na_text = Counter()  # (column, text) that pandas would read as missing
        self.rewritten = Counter()  # column -> fields whose text the whole-number rule changed
        self.unknown_p_kind = 0
        self.repeated_models = 0  # long tables: a model that has several rows inside one cell
        self.unequal_n = 0


def make_renderer(spec_value, columns, problems, field):
    """Function row -> value for a constant, a template or {"t": .., "map": .., "default": ..}."""
    if isinstance(spec_value, dict):
        inner = make_renderer(spec_value.get("t", ""), columns, problems, field)
        mapping = spec_value.get("map") or {}
        default = spec_value.get("default")

        def render_mapped(row):
            rendered = inner(row)
            if rendered in mapping:
                return mapping[rendered]
            if default is None:
                problems.uncovered[(field, rendered)] += 1
                return rendered
            return default
        return render_mapped
    if not isinstance(spec_value, str):
        return lambda row: spec_value
    names = PLACEHOLDER.findall(spec_value)
    if not names:
        return lambda row: spec_value
    for name in names:
        if name not in columns:
            problems.missing_columns.add(name)

    def substitute(match, row):
        raw = row.get(match.group(1))
        if raw is None:
            return ""
        text = cell_text(raw)
        if text != raw:
            problems.rewritten[match.group(1)] += 1
        if raw.strip() == "" or raw.strip() in PANDAS_NA_TEXT:
            problems.na_text[(match.group(1), raw.strip())] += 1
        return text

    def render_template(row):
        return PLACEHOLDER.sub(lambda m: substitute(m, row), spec_value)
    return render_template


def number_of(row, column, problems):
    raw = row.get(column)
    if raw is None:
        return None
    value = to_float(raw)
    if value is None and raw.strip() != "" and raw.strip() not in PANDAS_NA_TEXT:
        problems.unreadable_numbers[column] += 1
    return value


def pandas_default_float(text):
    """A number as the default float converter of pandas reads it (the converter of the stored
    reader): at most 17 digits are accumulated in a double, then scaled by a power of ten. It
    differs from the exact value in the last place for some strings of 17 significant digits."""
    m = re.match(r"^\s*([+-]?)(\d*)(?:\.(\d*))?(?:[eE]([+-]?\d+))?\s*$", text or "")
    if not m or (m.group(2) == "" and not m.group(3)):
        return to_float(text)
    number, digits, exponent = 0.0, 0, 0
    for ch in m.group(2):
        if digits < 17:
            number = number * 10.0 + int(ch)
            digits += 1
        else:
            exponent += 1
    for ch in m.group(3) or "":
        if digits >= 17:
            break
        number = number * 10.0 + int(ch)
        digits += 1
        exponent -= 1
    if m.group(4):
        exponent += int(m.group(4))
    if abs(exponent) > 308:
        return to_float(text)
    if exponent > 0:
        number *= float("1e%d" % exponent)
    elif exponent < 0:
        number /= float("1e%d" % -exponent)
    return -number if m.group(1) == "-" else number


def mean_of(row, column, problems, float_mode):
    """One of the two means of a means-only row."""
    value = number_of(row, column, problems)
    if value is None or float_mode != "stored-reader":
        return value
    return pandas_default_float(row.get(column))


def one_sided_other_direction(row, setting):
    """Two-sided p from a stored one-sided p that tests against the observed difference, where the
    table has no p of the other direction (Amendment 4 point 1, Amendment 5 point 1)."""
    p = row.p_against
    if setting == "stored":
        if row.stage == 0:
            return row.p_table  # the stored table keeps its own expression
        return 1.0 if p >= 1.0 else min(1.0, 2.0 * (1.0 - p))
    if setting == "letter":
        return min(1.0, max(0.0, 2.0 * (1.0 - p)))
    # exact relation: the p of the other direction is 1 - p + s, s the smallest step of the test
    if row.delta == 0:
        return 1.0
    step = row.step
    if step is None:
        step = 2.0 ** (-row.n) if row.n is not None else 0.0
    return min(1.0, max(0.0, 2.0 * (1.0 - p + step)))


def set_one_sided(rows, setting):
    """The switch --one-sided changes the p of the rows with a one-sided p that tests against the
    observed difference, and under the exact relation of the rows with a difference of zero."""
    for r in rows:
        if r.p_against is not None:
            r.p = one_sided_other_direction(r, setting)
        elif r.zero_one_sided:
            r.p = 1.0 if setting == "exact" else r.p_base


def two_sided_p(p, kind, delta, p_other, problems):
    """Rule Q7. Returns (two-sided p, stored one-sided p still to be turned by --one-sided).

    kind "two": the stored two-sided p. kind "one": the stored one-sided p tests the quantum side
    above the comparator. A difference above zero: the stored p is doubled (at most 1). A
    difference below zero or of exactly zero: the stored one-sided p of the other direction
    (p_other) is doubled where the table has one; else the stored p is kept for the setting of
    --one-sided. A Monte Carlo sign-flip p is used like an exact one."""
    if kind is None:
        return None, None
    if kind == "two":
        return p, None
    if kind == "one":
        if delta is not None and delta <= 0:
            if p_other is not None:
                return min(1.0, 2.0 * p_other), None
            return None, p
        if p is None:
            return None, None
        return min(1.0, 2.0 * p), None
    problems.unknown_p_kind += 1
    return None, None


def paired_rows(reader, selected, columns, problems, pair_order):
    """Amendment 5 point 2, field pair_rows: inside every cell of a long table each quantum value
    of the model column is paired with each classical value. Cells in the order of the file, the
    models in the order of the two lists. A virtual row carries the columns of the quantum row and
    the two model names as __q and __c. With pair_order "file" the rows of the two sides inside a
    cell are taken in the order of the file instead of the order of the lists."""
    pair = reader["pair_rows"]
    model_col, value_col, n_col = pair.get("model_column"), pair.get("value_column"), pair.get("n_column")
    for col in list(pair.get("cell_columns") or []) + [model_col, value_col] + ([n_col] if n_col else []):
        if col not in columns:
            problems.missing_columns.add(col)
    cells = OrderedDict()
    for i, r in selected:
        cells.setdefault(tuple(r.get(c, "") for c in pair.get("cell_columns") or []), []).append(r)
    out = []
    for members in cells.values():
        by_model = defaultdict(list)
        for r in members:
            by_model[r.get(model_col, "")].append(r)
        q_values = list(pair.get("quantum_values") or [])
        c_values = list(pair.get("classical_values") or [])
        for values in (q_values, c_values):
            for value in values:
                if len(by_model.get(value, [])) > 1:
                    problems.repeated_models += 1
        if pair_order == "file":  # the rows of the two sides in the order of the file
            q_side = [(r.get(model_col, ""), r) for r in members if r.get(model_col, "") in q_values]
            c_side = [(r.get(model_col, ""), r) for r in members if r.get(model_col, "") in c_values]
        else:  # the values in the order of the two lists of the reader
            q_side = [(v, r) for v in q_values for r in by_model.get(v, [])]
            c_side = [(v, r) for v in c_values for r in by_model.get(v, [])]
        for q_value, q_row in q_side:
            for c_value, c_row in c_side:
                virtual = dict(q_row)
                virtual["__q"] = q_value
                virtual["__c"] = c_value
                out.append((virtual, q_row, c_row))
    return out


def interpret_reader(inp, reader, header, raw, stage):
    """Rows of one reader, in its order, and the facts for the structural checks."""
    rid = reader.get("id", "?")
    rel = reader["file"]
    columns = set(header)
    problems = ReaderProblems()
    conditions = reader.get("where") or []
    orders = reader.get("order") or []
    for cond in conditions:
        if cond[0] not in columns:
            problems.missing_columns.add(cond[0])
    for order in orders:
        if order[0] not in columns:
            problems.missing_columns.add(order[0])
    selected = [(i, r) for i, r in enumerate(raw) if all(condition_holds(r, c) for c in conditions)]
    for cond in conditions:  # text that pandas would read as missing in a column of a condition
        for i, r in selected:
            t = (r.get(cond[0]) or "").strip()
            if t in PANDAS_NA_TEXT:
                problems.na_text[(cond[0], t)] += 1
    if orders:
        def rank(row, order):
            values = order[1]
            for k, v in enumerate(values):
                if field_matches(row.get(order[0]), v):
                    return k
            return len(values)
        selected.sort(key=lambda t: tuple(rank(t[1], o) for o in orders) + (t[0],))

    pair = reader.get("pair_rows")
    delta_from = reader.get("delta_from")
    if pair:
        virtual_rows = paired_rows(reader, selected, columns, problems, inp.pair_order)
        columns = columns | set(["__q", "__c"])
    else:
        virtual_rows = [(r, r, None) for i, r in selected]

    render = {}
    for field in ("line", "label", "encoder", "cell", "variant", "protocol", "metric", "arm",
                  "comparator", "mixed_files", "reading_kind"):
        render[field] = make_renderer(reader.get(field, ""), columns, problems, field)
    models = reader.get("models") or {}
    n_spec = reader.get("n")
    delta_col = reader.get("delta")
    sign = reader.get("delta_sign", 1)
    p_col, p_kind, p_other_col = reader.get("p"), reader.get("p_kind"), reader.get("p_other")
    lo_col, hi_col, holm_col = reader.get("lo"), reader.get("hi"), reader.get("holm_stored")
    needed = [delta_col, p_col, p_other_col, lo_col, hi_col, holm_col] + list(delta_from or [])
    if isinstance(n_spec, str) and not (pair and pair.get("n_column")):
        needed.append(n_spec)
    for col in needed:
        if col is not None and col not in columns:
            problems.missing_columns.add(col)
    pooled = reader.get("pooled_copy_rows") or []
    aside_rules = reader.get("set_aside_rows") or []
    for entry in pooled + aside_rules:
        for col in entry.get("match", {}):
            if col not in columns:
                problems.missing_columns.add(col)
    means_only = bool(reader.get("means_only"))
    tolerance = reader.get("duplicate_tolerance") or SAME_FIT_TOLERANCE
    label_class = LABEL_CLASS_OF_KIND.get(reader.get("label_kind"), reader.get("label_kind") or "")
    not_plain = bool(reader.get("quantum_side_kind"))

    out = []
    for r, q_row, c_row in virtual_rows:
        line = render["line"](r)
        label = render["label"](r)
        encoder = render["encoder"](r)
        cell = render["cell"](r)
        variant = render["variant"](r)
        protocol = render["protocol"](r)
        metric = render["metric"](r)
        arm = render["arm"](r)
        comparator = render["comparator"](r)
        mixed = render["mixed_files"](r)
        q_model, c_model = models.get(arm), models.get(comparator)
        if q_model is None or "role" not in q_model:
            problems.unknown_models[("arm", arm)] += 1
        elif q_model.get("side") != "q":
            problems.wrong_side[("arm", arm)] += 1
        if c_model is None or "role" not in c_model:
            problems.unknown_models[("comparator", comparator)] += 1
        elif c_model.get("side") != "c":
            problems.wrong_side[("comparator", comparator)] += 1
        q_model = q_model or {}
        c_model = c_model or {}
        q_role = q_model.get("role", arm)
        c_role = c_model.get("role", comparator)
        encoder_key = encoder + MIXED_SUFFIX if mixed else encoder
        key = (line, label, encoder_key, cell, variant, q_role, c_role, metric)
        aside = None
        if pair and pair.get("n_column"):
            n_text = cell_text(q_row.get(pair["n_column"]) or "")
            if to_float(n_text) != to_float(c_row.get(pair["n_column"]) or ""):
                aside = ASIDE_UNEQUAL_N
                problems.unequal_n += 1
        elif isinstance(n_spec, str):
            n_text = cell_text(r.get(n_spec) or "")
        else:
            n_text = "" if n_spec is None else str(n_spec)
        if pair:
            q_value = mean_of(q_row, pair.get("value_column"), problems, inp.float_mode)
            c_value = mean_of(c_row, pair.get("value_column"), problems, inp.float_mode)
            delta = None if q_value is None or c_value is None else q_value - c_value
        elif delta_from:
            q_value = mean_of(r, delta_from[0], problems, inp.float_mode)
            c_value = mean_of(r, delta_from[1], problems, inp.float_mode)
            delta = None if q_value is None or c_value is None else q_value - c_value
        else:
            delta = number_of(r, delta_col, problems) if delta_col else None
            if delta is not None:
                delta = sign * delta
        p_raw = number_of(r, p_col, problems) if p_col else None
        p_other = number_of(r, p_other_col, problems) if p_other_col else None
        p, p_against = two_sided_p(p_raw, p_kind if p_col else None, delta, p_other, problems)
        lo = number_of(r, lo_col, problems) if lo_col else None
        hi = number_of(r, hi_col, problems) if hi_col else None
        if sign < 0:
            lo, hi = (None if hi is None else -hi), (None if lo is None else -lo)
        holm_stored = number_of(r, holm_col, problems) if holm_col else None
        row = Row(stage, rel, rid, None, protocol, label, encoder, cell, arm, comparator, metric, n_text,
                  delta, p, lo, hi, holm_stored, key)
        row.p_against = p_against
        row.zero_one_sided = p_kind == "one" and p_col is not None and delta == 0
        row.means_only = means_only
        row.tolerance = tolerance
        row.label_class = label_class
        row.comp_class = c_model.get("class", "")
        row.kernel_kind = q_model.get("kind", "")
        row.mis_scaled = q_model.get("mis_scaled") == 1
        q_weighted, c_weighted = q_model.get("weighted"), c_model.get("weighted")
        row.mixed_weight = q_weighted in (0, 1) and c_weighted in (0, 1) and q_weighted != c_weighted
        row.earlier_files = reader.get("earlier_files") == 1
        row.mixed_files = bool(mixed)
        row.not_plain = not_plain
        row.product_circuit = q_model.get("product_circuit") == 1
        row.pooled_cell = reader.get("pooled_cell") == 1
        row.reading_kind = render["reading_kind"](r) or ""
        if delta is None:
            problems.missing_delta += 1
        if row.n is None:
            problems.missing_n += 1
        for entry in pooled:
            if all(field_matches(r.get(col), val) for col, val in entry.get("match", {}).items()):
                row.pooled_of = entry.get("of")
        for entry in aside_rules:
            if aside is None and all(field_matches(r.get(col), val)
                                     for col, val in entry.get("match", {}).items()):
                aside = entry.get("reason") or "set aside"
        if aside is None and reader.get("paired") is False:
            aside = ASIDE_NOT_PAIRED
        row.aside = aside
        out.append(row)
    return out, problems, len(virtual_rows)


def read_reader_list(inp, readers, stage):
    """Rows of every reader of one list, in the order of the list; each file is read once."""
    by_file = OrderedDict()
    for reader in readers:
        by_file.setdefault(reader["file"], []).append(reader)
    rows_of = {}
    stats = OrderedDict()
    for rel, group in by_file.items():
        header, raw = inp.table(rel, md5_from="spec")
        for reader in group:
            rid = reader.get("id", "?")
            rows, problems, n_selected = interpret_reader(inp, reader, header, raw, stage)
            rows_of[rid] = rows
            stats[rid] = (reader, problems, len(raw), n_selected)
    rows = []
    for reader in readers:
        rows += rows_of.pop(reader.get("id", "?"))
    return rows, stats


def structural_checks(inp, stored, stage1, stage2, stage2b, stats, stats_2b, later=(), stats_later=None):
    """Checks of the reader lists against the files and against themselves (no value is compared).
    later, stats_later: the rows and readers of the reader lists after stage 2b, where the
    specification folder holds any."""
    spec = inp.spec
    later = list(later)
    stats_later = stats_later or OrderedDict()
    ids = spec.reader_ids
    inp.check("reader ids are unique over both lists", len(ids), len(set(ids)))
    inp.check("problems met while the specification was read", "none", "; ".join(spec.problems) or "none")
    stored_files = set(r.source_file for r in stored)
    units1 = set(r.unit for r in stage1)
    files1 = []
    for r in stage1:
        if r.source_file not in files1:
            files1.append(r.source_file)

    def source_exists(target):
        return target in stats or target in stats_2b or target in stats_later or target in stored_files \
            or target in units1 or "S1:" + target in units1 \
            or any(u.startswith("S1:" + target + "#") for u in units1)

    marked = Counter(r.unit for r in stage2 + stage2b + later if r.pooled_of is not None)
    for which, table in (("stage 2", stats), ("stage 2b", stats_2b), ("later", stats_later)):
        for rid, (reader, problems, n_file, n_selected) in table.items():
            rel = reader["file"]
            tag = rid + " (" + rel + ")"
            inp.check("rows in file as rows_in_file: " + tag, reader.get("rows_in_file"), n_file)
            inp.check("rows the reader gives as rows_qualify: " + tag, reader.get("rows_qualify"), n_selected)
            inp.check("columns named by the reader that the file lacks: " + tag, "none",
                      ", ".join(sorted(problems.missing_columns)) or "none")
            uncovered = sorted(set(field + "=" + str(value) for field, value in problems.uncovered))
            inp.check("values that a map without default does not cover: " + tag, "none",
                      "; ".join(uncovered[:6]) + (" ..." if len(uncovered) > 6 else "") or "none")
            unknown = sorted(set(side + "=" + str(name) for side, name in problems.unknown_models))
            inp.check("written arms and comparators without a model and role: " + tag, "none",
                      "; ".join(unknown[:6]) + (" ..." if len(unknown) > 6 else "") or "none")
            wrong = sorted(set(side + "=" + str(name) for side, name in problems.wrong_side))
            inp.check("arms not on side q or comparators not on side c: " + tag, "none",
                      "; ".join(wrong[:6]) or "none")
            inp.check("rows without a readable mean difference: " + tag, 0, problems.missing_delta)
            inp.check("rows without a number of seeds: " + tag, 0, problems.missing_n)
            inp.check("fields of a number column that are no number: " + tag, "none",
                      ", ".join(sorted(problems.unreadable_numbers)) or "none")
            inp.check("p_kind is two, one or none: " + tag, 0, problems.unknown_p_kind)
            t = spec.first_commit.get(rel)
            inp.check("first_commit_unix has the file: " + tag, "yes", "yes" if t is not None else "no")
            if t is not None and reader.get("commit_group") is not None:
                inp.check("commit group of the file as the reader states it: " + tag,
                          reader.get("commit_group"), commit_group(t))
            folder = rel.split("/", 1)[0]
            if which == "stage 2":
                listed = spec.folders.get(folder, {}).get("readers", [])
                inp.check("reader listed under its folder in lca_folder_classes.json: " + tag, "yes",
                          "yes" if rid in listed else "no")
            elif which == "stage 2b" or reader.get("means_only"):
                inp.check("means-only reader has no test and one way to form the difference: " + tag, "yes",
                          "yes" if reader.get("means_only") and reader.get("p") is None
                          and bool(reader.get("delta_from")) != bool(reader.get("pair_rows")) else "no")
            for target in reader.get("same_fits_as") or []:
                inp.check("declared source exists: " + rid + " same_fits_as " + target, "yes",
                          "yes" if source_exists(target) else "no")
            for entry in reader.get("pooled_copy_rows") or []:
                inp.check("reader of a pooled copy exists: " + rid + " of " + str(entry.get("of")), "yes",
                          "yes" if source_exists(str(entry.get("of"))) else "no")
            inp.check("pooled_copy_rows entries that mark at least one row: " + rid,
                      len(reader.get("pooled_copy_rows") or []),
                      min(marked.get(rid, 0), len(reader.get("pooled_copy_rows") or [])))
            if problems.na_text:
                inp.note("text that pandas reads as missing, in a column a template or condition uses: "
                         + tag + ": " + "; ".join(sorted(set(c + "=" + repr(t) for c, t in problems.na_text))))
            if problems.rewritten:
                inp.note("whole numbers written without their decimal point in a template: " + tag
                         + ": columns " + ", ".join(sorted(problems.rewritten)))
            if problems.repeated_models:
                inp.note("long table with several rows of one model inside a cell (every pairing is "
                         "read): " + tag)
    inp.check("stage 2 rows read as the sum of rows_qualify",
              sum(reader.get("rows_qualify", 0) for reader in spec.readers), len(stage2))
    inp.check("stage 2b rows read as the sum of rows_qualify",
              sum(reader.get("rows_qualify", 0) for reader in spec.readers_2b), len(stage2b))
    if spec.later_files:
        inp.check("rows of the later reader lists read as the sum of rows_qualify ("
                  + ", ".join(spec.later_files) + ")",
                  sum(reader.get("rows_qualify", 0) for reader in spec.readers_later), len(later))
    for rid in spec.overrides:
        inp.check("reader of an override exists: " + rid, "yes",
                  "yes" if rid in stats or rid in stats_2b or rid in stats_later else "no")

    # stage 1: commit times, declarations and pooled copies
    for rel in files1:
        inp.check("first_commit_unix has the file: stage 1 " + rel, "yes",
                  "yes" if rel in spec.first_commit else "no")
    for rel in sorted(stored_files):
        inp.check("first_commit_unix has the file: stored " + rel, "yes",
                  "yes" if rel in spec.first_commit else "no")
    for unit, decl in spec.declarations.items():
        inp.check("declaring stage 1 unit exists: " + unit, "yes", "yes" if unit in units1 else "no")
        for target in decl.get("same_fits_as") or []:
            inp.check("declared source exists: " + unit + " same_fits_as " + target, "yes",
                      "yes" if source_exists(target) else "no")
    index = Counter((r.source_file, r.protocol, r.encoder, r.comparator) for r in stage1)
    for entry in spec.stage1_pooled:
        ident = (entry.get("file"), entry.get("protocol"), entry.get("encoder"), entry.get("comparator"))
        inp.check("stage 1 pooled copy names exactly one row: " + " / ".join(str(x) for x in ident), 1,
                  index.get(ident, 0))
        inp.check("reader of a stage 1 pooled copy exists: " + str(entry.get("of")), "yes",
                  "yes" if entry.get("of") in stats else "no")
    inp.check("stage 1 rows without a reading kind", 0, sum(1 for r in stage1 if not r.reading_kind))
    from_lists = stage2 + stage2b + later
    inp.check("rows of stages 2 and 2b without a reading kind", 0,
              sum(1 for r in from_lists if not r.reading_kind))
    inp.check("rows of stages 2 and 2b whose comparator class is not one of the four stored classes", 0,
              sum(1 for r in from_lists if r.comp_class not in ALL_CLASSES
                  or (r.class_name_rule or r.comp_class) not in ALL_CLASSES))
    inp.check("rows of stages 2 and 2b whose kernel kind is neither pure quantum nor hybrid", 0,
              sum(1 for r in from_lists if r.kernel_kind not in (KIND_PURE, KIND_HYBRID)))
    inp.check("rows of stages 2 and 2b whose label class is not one of the six", 0,
              sum(1 for r in from_lists if r.label_class not in LABEL_CLASSES))

    # roles of the stage 1 rows against the roles the readers of the same line write
    roles_of_line = defaultdict(set)
    for table in (stats, stats_2b, stats_later):
        for rid, (reader, problems, n_file, n_selected) in table.items():
            line = reader.get("line")
            if isinstance(line, str):
                for model in (reader.get("models") or {}).values():
                    roles_of_line[line].add(model.get("role"))
    unknown_roles = defaultdict(set)
    for r in stage1:
        line = r.key[0]
        if line in roles_of_line:
            for role in (r.key[5], r.key[6]):
                if role not in roles_of_line[line]:
                    unknown_roles[line].add(role)
        elif not line.startswith("stored:"):
            unknown_roles[line].add("(no reader of stage 2 or 2b writes this line)")
    for line, roles in sorted(unknown_roles.items()):
        inp.note("stage 1 line '" + line + "', roles that no reader of the line writes: "
                 + "; ".join(sorted(roles)))
    # a stage 1 model that a reader of the same line also writes must carry the role the reader
    # gives it; otherwise a later reading of its cells would be taken for a new cell (as the
    # tuned RBF SVM of the finding-label line was until stage 3a)
    written = defaultdict(lambda: defaultdict(set))  # line -> (side, model name) -> roles
    for table in (stats, stats_2b, stats_later):
        for rid, (reader, problems, n_file, n_selected) in table.items():
            line = reader.get("line")
            if isinstance(line, str):
                for name, model in (reader.get("models") or {}).items():
                    written[line][(model.get("side"), name)].add(model.get("role"))
    clashes = set()
    seen = set()
    for r in stage1:
        models = written.get(r.key[0])
        if not models:
            continue
        for side, name, role in (("q", r.arm, r.key[5]), ("c", r.comparator, r.key[6])):
            if (r.key[0], side, name, role) in seen:
                continue
            seen.add((r.key[0], side, name, role))
            if name.startswith("best:") and inp.best_sets != "one-role":
                continue  # --best-sets separate keeps the candidate sets apart on purpose
            roles = set()
            for (other_side, other), other_roles in models.items():
                if other_side == side and (other == name or other.startswith(name + " (")):
                    roles |= other_roles
            if roles and role not in roles:
                clashes.add("%s: %s is '%s' in stage 1 and '%s' in the reader lists"
                            % (r.key[0], name, role, "', '".join(sorted(str(x) for x in roles))))
    inp.check("stage 1 models that a reader of the same line also writes (the same name, or the name "
              "with a qualifier in parentheses) under another role", "none",
              "; ".join(sorted(clashes)) or "none")
    inp.check("rows with a part of the cell key that holds the separator of the key", 0,
              sum(1 for r in stored + stage1 + from_lists if any(KEY_SEPARATOR in part for part in r.key)))

    # folders: every folder of the tree is classified, every folder read has a fitting class
    if os.path.isdir(inp.res):
        on_disk = sorted(d for d in os.listdir(inp.res) if os.path.isdir(os.path.join(inp.res, d)))
        missing = [d for d in on_disk if d not in spec.folders]
        inp.check("folders of the tree without a class in lca_folder_classes.json", "none",
                  ", ".join(missing) or "none")
    for folder in sorted(set(r.folder() for r in stage2)):
        cls = str(spec.folders.get(folder, {}).get("class"))
        inp.check("class of a folder with stage 2 readers is iii or has tables added: " + folder, "yes",
                  "yes" if cls == "iii" or "with tables added" in cls else "no (" + cls + ")")
    for folder in sorted(set(r.folder() for r in stage1)):
        cls = str(spec.folders.get(folder, {}).get("class"))
        inp.check("class of a stage 1 folder starts with ii: " + folder, "yes",
                  "yes" if cls == "ii" or cls.startswith("ii,") else "no (" + cls + ")")
    for folder in sorted(set(r.folder() for r in stored)):
        cls = str(spec.folders.get(folder, {}).get("class"))
        inp.check("class of a folder of the stored table starts with i: " + folder, "yes",
                  "yes" if cls == "i" or cls.startswith("i,") else "no (" + cls + ")")
    for ident in spec.facts:
        if not (ident[0] in stored_files or ident[0] in files1
                or any(reader.get("file") == ident[0] for reader in spec.all_readers())):
            inp.note("pair fact on a file that no row is read from: " + str(ident[0]))


# --------------------------------------------------------------------------------------------
# Amendment 7: comparator classes by what the comparator is, arms that select or weight kernels
# --------------------------------------------------------------------------------------------


def apply_classes(inp, rows):
    """Amendment 7 point 2: the class of a row is class_by_what_it_is of the entry of
    lca_comparator_classes.json that is marked changed, has the source file and the comparator of
    the row and, where it names one, the end of its protocol; otherwise the class of the rule of
    the names (the class the row was read with). Both classes are kept on the row: the stored
    version is reproduced with the rule of the names."""
    spec = inp.spec
    used = set()
    n_name_differs = n_several = 0
    for r in rows:
        r.class_name_rule = r.comp_class
        r.class_what_it_is = r.comp_class
        if not spec.amendment7:
            continue
        entries = [e for e in spec.class_entries.get((r.source_file, r.comparator), ())
                   if r.protocol.endswith(e.get("protocol_ends_with") or "")]
        for e in entries:
            used.add(id(e))
        if any(e.get("class_by_the_name_rule") != r.class_name_rule for e in entries):
            n_name_differs += 1
        changed = [e for e in entries if e.get("changed") == "yes"]
        if len(set(e.get("class_by_what_it_is") for e in changed)) > 1:
            n_several += 1
        if changed:
            r.class_what_it_is = changed[0].get("class_by_what_it_is")
            r.comp_class = r.class_what_it_is
        for e in entries:  # Amendment 9 point 3: the better of two tunings under the other class
            if e.get("class_under_the_other_reading"):
                r.class_other = e.get("class_under_the_other_reading")
    unused = [e for entries in spec.class_entries.values() for e in entries if id(e) not in used]
    inp.class_stats = (n_name_differs, n_several, unused)


def use_classes(rows, name_rule):
    """Switch the comparator class of the rows to the rule of the names (reproduction of the
    stored version) or to what the comparator is (complete version)."""
    for r in rows:
        if r.class_name_rule is not None:
            r.comp_class = r.class_name_rule if name_rule else r.class_what_it_is


def class_changed(r):
    return r.class_name_rule is not None and r.class_what_it_is != r.class_name_rule


def row_size(r):
    """Training size of a row in the words of the facts table. q2sar files: the mode of the cell
    text and the variant, "<mode> angle=<a> leak=<l>". Other files: "ntrain <n>", with the draw
    where the cell text names one at its start ("sample=draws 1-4 ntrain=100" gives "ntrain 100
    draws 1-4"), or "full"."""
    cell = r.cell
    if r.folder() == Q2SAR_FOLDER:
        m = re.search(r"\(([^()]*)\)\s*$", cell)
        mode = m.group(1).strip() if m else re.sub(r"^\s*q\s*\d+\s+", "", cell).strip()
        variant = r.main_key[4] if r.stage > 1 else ""
        return (mode + " " + variant).strip()
    m = re.search(r"ntrain=(\w+)", cell)
    if not m or m.group(1) == "full":
        return "full"
    size = "ntrain " + m.group(1)
    draw = re.match(r"\s*sample=(.+?)\s+ntrain=", cell)
    if draw:
        size += " " + draw.group(1).strip()
    return size


def named_arm(spec, fit_set, arm):
    """--selection-arm named: the arm of the facts that the arm text of the row names first, as
    a word of its own (an underscore of the fact arm can be a space in the text)."""
    best = None
    for candidate in spec.sel_arms.get(fit_set, ()):
        for form in set([candidate, candidate.replace("_", " ")]):
            m = re.search(r"(?<![A-Za-z0-9_])" + re.escape(form) + r"(?![A-Za-z0-9_])", arm)
            if m and (best is None or m.start() < best[0]):
                best = (m.start(), candidate)
    return best[1] if best else None


def merged_picks(facts):
    """The picks of several fact rows as one text, most frequent first."""
    total = Counter()
    for fact in facts:
        for part in fact.picks.split(";"):
            name, sep, n = part.rpartition(":")
            if sep and whole_number_or_none(n) is not None:
                total[name.strip()] += whole_number_or_none(n)
    return "; ".join("%s: %d" % kv for kv in sorted(total.items(), key=lambda kv: (-kv[1], kv[0])))


def whole_number_or_none(text):
    try:
        return int(text.strip())
    except ValueError:
        return None


def selection_of(spec, r, arm_rule, notes):
    """Amendment 7 point 1 for one row: (status, rule, fits, fits with a quantum member, fits
    classical only, fits not stored, picks), or None for an arm that neither selects nor weights.

    The fits of the row: the fact rows of the sets of fits that lca_selection_sources.json names
    for its source file and protocol (and the start of its cell text, where the entry has one),
    with the same arm. A plain average has a quantum member in every fit by construction. Where
    no fact row of the arm stores a pick or weight: not stored. Otherwise the cell is matched:
    same label, same encoder, same size (the size of the fact equals the size of the row or
    starts with it and a space), q inside the q of the cell (a cell without q takes every q);
    no fact row of the cell: not stored."""
    entries = [e for e in spec.sel_sources.get(r.source_file, ())
               if r.protocol.startswith(e.get("protocol_starts_with") or "")
               and r.cell.startswith(e.get("cell_starts_with") or "")]
    if not entries:
        return None
    sets = []
    for e in entries:
        for name in e["__sets"]:
            if name not in sets:
                sets.append(name)
    arm_facts = []
    for name in sets:
        facts = spec.sel_facts.get((name, r.arm))
        if facts is None and arm_rule == "named":
            facts = spec.sel_facts.get((name, named_arm(spec, name, r.arm)))
        arm_facts += facts or []
    if not arm_facts:
        return None
    if len(entries) > 1:
        notes["rows that several entries of the sources file fit (their sets of fits are joined)"] += 1
    if spec.amendment9 and all(f.members_classical == 0 for f in arm_facts):
        # Amendment 9 point 4, before any other status: a pool without a classical member is a
        # quantum kernel by construction, whatever is stored of its picks
        return (SEL_QUANTUM_ONLY, arm_facts[0].rule_kind, 0, 0, 0, 0, "")
    size = row_size(r)
    q = cell_q(r)
    matched = [f for f in arm_facts if f.label == r.label and f.encoder == r.encoder
               and (f.size == size or f.size.startswith(size + " "))
               and (q is None or (f.q is not None and q[0] <= f.q <= q[1]))]
    fits = sum(f.fits for f in matched)
    with_q = sum(f.with_q for f in matched)
    classical = sum(f.classical for f in matched)
    unstored = sum(f.unstored for f in matched)
    rule = arm_facts[0].rule_kind
    # the fits are summed only where the status comes from stored picks or weights: a plain
    # average and an arm without a stored pick or weight carry no number of fits
    if all(f.rule_kind == RULE_AVERAGE for f in arm_facts):
        return (SEL_EVERY, rule, 0, 0, 0, 0, "")
    if all(f.not_stored() for f in arm_facts):
        return (SEL_NOT_STORED, rule, 0, 0, 0, 0, "")
    if not matched:
        notes["rows of an arm with stored picks or weights without a fact row of their cell "
              "(pick or weight not stored)"] += 1
        return (SEL_NOT_STORED, rule, 0, 0, 0, 0, "")
    if with_q == 0 and unstored == 0:
        status = SEL_NONE
    elif with_q < fits:
        status = SEL_SOME
        if unstored == fits:
            notes["rows whose fact rows store no pick or weight although other cells of the arm do "
                  "(classical member in some fits by the letter)"] += 1
        elif unstored:
            notes["rows with picks or weights stored for a part of their fits (classical member in "
                  "some fits)"] += 1
    else:
        status = SEL_EVERY
    return (status, rule, fits, with_q, classical, unstored, merged_picks(matched))


def apply_selection(inp, stored, new, arm_rule, weighting_flag="by-kind"):
    """Selection status of every row (stored and new, both blocks). A new row whose selected
    kernel is classical in every fit, or whose weighting arm has no quantum member with a stored
    weight in any fit, is set aside with that reason (after any reason it already has); a stored
    row in that case stays in the reproduction of the stored version and is left out of the
    complete version. With the picks table of Amendment 9 the rows with the flag "pick or weight
    not stored" are resolved from it."""
    spec = inp.spec
    inp.selection_notes = Counter()
    inp.picks_used = set()
    inp.picks_absent = []
    if not spec.amendment7:
        return
    for r in stored + new:
        found = selection_of(spec, r, arm_rule, inp.selection_notes)
        if found is None:
            continue
        r.sel_status, r.sel_rule, r.sel_fits, r.sel_with_q, r.sel_classical, r.sel_unstored, r.sel_picks = found
        if inp.picks is not None and r.sel_status == SEL_NOT_STORED:
            resolve_from_picks(inp, r)
        elif spec.amendment9 and weighting_flag == "by-kind" and r.sel_rule == RULE_WEIGHTS:
            # the flag of a weighting arm in the words of Amendment 9, also where the weights
            # were already read from a tracked table under Amendment 7
            if r.sel_status == SEL_SOME:
                r.sel_status = SEL_NO_WEIGHT_SOME
                inp.selection_notes["rows of weighting arms resolved under Amendment 7 that carry the "
                                    "flag of a weighting arm (no quantum member with a stored weight in "
                                    "some fits)"] += 1
            elif r.sel_status == SEL_NONE:
                r.sel_status = SEL_NO_WEIGHT_ANY
        if r.sel_status in SEL_SET_ASIDE:
            if r.stage == 0:
                r.sel_out = True
            elif r.aside is None:
                r.aside = ASIDE_CLASSICAL if r.sel_status == SEL_NONE else ASIDE_NO_WEIGHT


def resolve_from_picks(inp, r):
    """Amendment 9 point 1: a row with the flag "pick or weight not stored" is resolved from the
    picks table by its identity (source file, protocol, label, encoder, cell, quantum arm,
    comparator, metric, block). The rule of Amendment 7 decides from the numbers of fits; a row
    that the table does not resolve keeps a flag that names the kind of arm."""
    ident = (r.source_file, r.protocol, r.label, r.encoder, r.cell, r.arm, r.comparator, r.metric,
             bool(r.means_only))
    entry = inp.picks.get(ident)
    weighting = r.sel_rule == RULE_WEIGHTS
    if entry is None:
        inp.picks_absent.append(r)
    else:
        inp.picks_used.add(ident)
    if entry is not None and entry["resolution"].strip() == "resolved":
        fits = whole_number(entry["fits"]) or 0
        with_q = whole_number(entry["fits_with_a_quantum_member"]) or 0
        if weighting:
            without = whole_number(entry["fits_without_a_stored_quantum_member"])
            if without is None:
                without = fits - with_q
            with_q = fits - without
            status = SEL_NO_WEIGHT_ANY if fits and without == fits \
                else (SEL_NO_WEIGHT_SOME if without else SEL_EVERY)
        else:
            status = SEL_NONE if fits and with_q == 0 else (SEL_SOME if with_q < fits else SEL_EVERY)
        stated = entry["status_class"].strip()
        if PICKS_CLASSES.get(stated, ("",))[0] != status or stated.startswith("weighting") != weighting:
            inp.picks_problems["rows whose status by the numbers of fits differs from status_class"] += 1
        r.sel_status, r.sel_fits, r.sel_with_q = status, fits, with_q
        r.sel_classical, r.sel_unstored, r.sel_picks = fits - with_q, 0, entry["picks"]
        return
    # not resolved: the flag names the kind of arm, by its construction in the run script
    if r.sel_rule == RULE_AVERAGE:
        r.sel_status = SEL_EVERY
    else:
        r.sel_status = SEL_WEIGHT_UNSTORED if weighting else SEL_PICK_UNSTORED


def selection_flag(r):
    """The flag of Amendment 7 point 1 and Amendment 9 point 1 in the words of the amendments."""
    if r.sel_status == SEL_SOME:
        return "selection picked a classical member in %d of %d fits" % (r.sel_fits - r.sel_with_q, r.sel_fits)
    if r.sel_status == SEL_NO_WEIGHT_SOME:
        return "no quantum member with a stored weight in %d of %d fits" % (r.sel_fits - r.sel_with_q,
                                                                            r.sel_fits)
    if r.sel_status in SEL_UNSTORED:
        return r.sel_status
    return ""


def amendment7_checks(inp, stored, new):
    """Checks of the files of Amendment 7 against the numbers the amendment states."""
    spec = inp.spec
    if not spec.amendment7:
        inp.note("the files of Amendment 7 (" + ", ".join(AMENDMENT7_FILES) + ") are not all in the "
                 "specification folder: its two rules are not applied")
        return
    if spec.amendment9:
        # Amendment 9 point 4 writes the facts again (arm names of 70 rows) and states no md5
        inp.note("md5 of " + SELECTION_FACTS + " (written again by Amendment 9 point 4, which states "
                 "none): " + spec.md5[SELECTION_FACTS])
        inp.check("md5 of " + COMPARATOR_CLASSES + " as Amendment 9 states it", COMPARATOR_CLASSES_MD5_A9,
                  spec.md5[COMPARATOR_CLASSES])
    else:
        inp.check("md5 of " + SELECTION_FACTS + " as Amendment 7 states it", SELECTION_FACTS_MD5,
                  spec.md5[SELECTION_FACTS])
        inp.check("md5 of " + COMPARATOR_CLASSES + " as Amendment 7 states it", COMPARATOR_CLASSES_MD5,
                  spec.md5[COMPARATOR_CLASSES])
    inp.check("rows of " + SELECTION_FACTS, SELECTION_FACTS_ROWS, len(spec.sel_fact_rows))
    inp.check("entries of " + COMPARATOR_CLASSES, 132, spec.n_class_entries)
    inp.check("entries of " + COMPARATOR_CLASSES + " whose class differs from the rule of the names",
              CLASS_FILE_CHANGED.get(spec.md5[COMPARATOR_CLASSES], "a file that an amendment states"),
              spec.n_class_changed)
    table = Counter((f.group, f.rule_kind, f.column()) for f in spec.sel_fact_rows)
    for (group, rule), expected in SELECTION_FACT_TABLE.items():
        inp.check("fact rows with a quantum member in every fit, some fits, no fit, and not stored "
                  "(table of Amendment 7): group " + group + ", " + rule, expected,
                  tuple(table.get((group, rule, k), 0) for k in range(4)))
    inp.check("fact rows outside the six lines of the table of Amendment 7", 0,
              sum(n for (group, rule, k), n in table.items() if (group, rule) not in SELECTION_FACT_TABLE))
    inp.check("identities (set of fits, label, encoder, q, size, arm) that the facts hold more than once", 0,
              sum(1 for n in Counter((f.fit_set, f.label, f.encoder, f.q, f.size, f.arm)
                                     for f in spec.sel_fact_rows).values() if n > 1))
    inp.check("entries of " + SELECTION_SOURCES + " whose text names no set of fits of the facts", "none",
              "; ".join(spec.sel_unknown_sets) or "none")
    inp.check("readers whose blanket set-aside of Amendment 5 is lifted by Amendment 7",
              ", ".join(sorted(LIFTED_BLANKET)), ", ".join(sorted(spec.lifted)))
    n_name_differs, n_several, unused = inp.class_stats
    inp.check("rows whose class by the rule of the names differs from class_by_the_name_rule of their "
              "entry in " + COMPARATOR_CLASSES, 0, n_name_differs)
    inp.check("rows that fit several changed entries with different classes", 0, n_several)
    if unused:
        inp.note("entries of " + COMPARATOR_CLASSES + " that fit no row read: %d (%d of them marked "
                 "changed), for example %s" % (len(unused), sum(1 for e in unused if e.get("changed") == "yes"),
                                               "; ".join(sorted(set(str(e.get("source_file")) + " / "
                                                                    + str(e.get("comparator"))
                                                                    for e in unused))[:4])))
    named = set(name for entries in spec.sel_sources.values() for e in entries for name in e["__sets"])
    loose = [name for name in spec.sel_fit_sets if name not in named]
    if loose:
        inp.note("sets of fits of the facts that no entry of " + SELECTION_SOURCES + " names: "
                 + "; ".join(loose))
    with_status = set()
    for r in stored + new:
        if r.sel_status:
            for e in spec.sel_sources.get(r.source_file, ()):
                if r.protocol.startswith(e.get("protocol_starts_with") or "") \
                        and r.cell.startswith(e.get("cell_starts_with") or ""):
                    with_status.add(id(e))
    idle = [e for entries in spec.sel_sources.values() for e in entries if id(e) not in with_status]
    if idle:
        inp.note("entries of " + SELECTION_SOURCES + " under which no row read has an arm of the facts "
                 "(the arm must be written as in the facts): " + "; ".join(sorted(set(
                     str(e.get("source_file")) + " [" + (e.get("protocol_starts_with") or "") + "]"
                     for e in idle))))
    for text, n in sorted(inp.selection_notes.items()):
        inp.note("selection status: " + text + ": %d" % n)


def amendment9_checks(inp, stored, new):
    """Checks of the files of Amendment 9 against the numbers the amendment states (structure
    alone: no difference, sign or p value is used)."""
    spec = inp.spec
    if not spec.amendment9:
        return
    inp.check("pairs of " + REPEAT_FACTS + " held twice with different evidence", 0, spec.repeat_fact_clashes)
    differs = set()
    for later, earlier, kind, seed_set, n in spec.repeat_fact_rows:
        for protocol in (later[2], earlier[0]):
            if seed_set_of(protocol) != seed_set.strip():
                differs.add("'" + protocol + "' gives '" + seed_set_of(protocol) + "', the file '"
                            + seed_set.strip() + "'")
    inp.check("protocols of " + REPEAT_FACTS + " whose seed set, read by the rule of Amendment 9 point 6, "
              "differs from the column seed_set", "none",
              "; ".join(sorted(differs)[:6]) + (" ... (%d)" % len(differs) if len(differs) > 6 else "") or "none")
    inp.check("entries of " + COMPARATOR_CLASSES + " with a class under the other reading (Amendment 9 "
              "point 3 names 15)", 15,
              sum(1 for entries in spec.class_entries.values() for e in entries
                  if e.get("class_under_the_other_reading")))
    # the pooled readers of point 7: pairings formed and pooled copies, before the rule for repeats
    formed, copies = Counter(), Counter()
    for r in new:
        if r.stage > 3:
            formed[r.unit] += 1
            if r.pooled_of is not None:
                copies[r.unit] += 1
    stating = [reader for reader in spec.readers_later if "pairings_formed" in reader]
    for reader in stating:
        rid = reader.get("id")
        inp.check("pairings formed, pooled copies and pairings left, as the pooled reader states them: "
                  + str(rid), (reader.get("pairings_formed"), reader.get("pooled_copies_expected"),
                               reader.get("counted_expected")),
                  (formed.get(rid, 0), copies.get(rid, 0), formed.get(rid, 0) - copies.get(rid, 0)))
    if stating:
        inp.check("pairings formed by the pooled readers and pooled copies among them (Amendment 9 point 7: "
                  "1,458 and 570)", (1458, 570),
                  (sum(formed.get(reader.get("id"), 0) for reader in stating),
                   sum(copies.get(reader.get("id"), 0) for reader in stating)))
    if not spec.amendment7:
        return
    if inp.picks is None:
        inp.note("the picks table " + PICKS_TABLE + " is not in the tree: the rows with the flag 'pick or "
                 "weight not stored' keep it (Amendment 9 point 1 is not applied)")
        return
    inp.check("problems met while the picks table was read or joined", "none",
              "; ".join("%s: %d" % kv for kv in sorted(inp.picks_problems.items())) or "none")
    inp.check("rows of the picks table", PICKS_ROWS, len(inp.picks))
    by_class = Counter(raw["status_class"].strip() for raw in inp.picks.values()
                       if raw["resolution"].strip() == "resolved")
    for name, (status, expected) in PICKS_CLASSES.items():
        inp.check("resolved rows of the picks table (Amendment 9 point 1): " + name, expected,
                  by_class.get(name, 0))
    inp.check("rows of the picks table that it does not resolve", PICKS_UNRESOLVED,
              sum(1 for raw in inp.picks.values() if raw["resolution"].strip() != "resolved"))
    inp.check("rows of the picks table that no row read with the flag of Amendment 7 meets by its identity",
              0, len(inp.picks) - len(inp.picks_used))


POOLED_HEADER = ["kind", "readers", "pairings_formed", "pooled_copies_marked", "counted",
                 "not_counted_pooled_copy", "not_counted_duplicate", "of_the_duplicates_also_a_pooled_copy",
                 "not_counted_set_aside"]


def pooled_table(spec, new):
    """The pooled readers of Amendment 9 point 7 by kind of table (structure alone): pairings
    formed, pooled copies marked by pooled_copy_rows, and what is counted after the rule for
    repeats."""
    readers = set(reader.get("id") for reader in spec.readers_later if "pairings_formed" in reader)
    groups = OrderedDict()
    ids = defaultdict(set)
    for r in new:
        if r.unit not in readers:
            continue
        kind = POOLED_KINDS.get(r.folder(), r.folder())
        for name in (kind, "all pooled readers"):
            slot = groups.setdefault(name, Counter())
            ids[name].add(r.unit)
            slot["formed"] += 1
            slot["marked"] += int(r.pooled_of is not None)
            slot[r.status] += 1
            slot["both"] += int(r.status == DUPLICATE and r.pooled_of is not None)
    order = [k for k in POOLED_KINDS.values() if k in groups] \
        + [k for k in groups if k not in POOLED_KINDS.values() and k != "all pooled readers"] \
        + [k for k in groups if k == "all pooled readers"]
    return [[kind, len(ids[kind]), groups[kind]["formed"], groups[kind]["marked"], groups[kind][COUNTED],
             groups[kind][POOLED_COPY], groups[kind][DUPLICATE], groups[kind]["both"], groups[kind][SET_ASIDE]]
            for kind in order]


def print_pooled(rows):
    if not rows:
        return
    print("Pooled readers (Amendment 9 point 7; kind: readers, pairings formed, pooled copies marked, "
          "counted, not counted as pooled copy, as duplicate, duplicates that are also a pooled copy, "
          "set aside)")
    for rec in rows:
        print("  %s: %s" % (rec[0], ", ".join(str(x) for x in rec[1:])))


REPEAT_HEADER = ["reader", "source_file", "means_only", "declared_repeats_before", "returns_other_seeds",
                 "returns_other_picks_or_models", "returns_other", "newly_set_aside"]


def repeat_changes(inp):
    """lca_repeat_changes.csv (Amendment 9 point 6), per reader with a row that the one rule
    moves: whether the reader declared repeats inside its table under amendments 3 to 8 (1 or 0,
    as the census writes the column), the rows that return because their repeat is on other
    seeds, because the stored picks show other fits, for another reason, and the rows newly set
    aside."""
    out = []
    for unit, slot in inp.repeat_moves.items():
        source_file, means_only, declared = inp.repeat_units.get(unit, ["", 0, 0])
        seeds = slot.get("returns: other seeds", 0)
        fits = slot.get("returns: other fits", 0)
        returns = sum(n for what, n in slot.items() if what.startswith("returns: "))
        out.append([unit, source_file, means_only, declared, seeds, fits, returns - seeds - fits,
                    slot.get("newly set aside, paired", 0) + slot.get("newly set aside, means only", 0)])
    return out


def print_repeat_moves(inp):
    moves = inp.repeat_moves
    if not moves and not inp.repeat_stats:
        return
    print("Repeat rule (Amendment 9 point 6): what the one rule moves against the rule of amendments 3 to 8, "
          "per reader")
    total = Counter()
    for unit, slot in moves.items():
        print("  %s: %s" % (unit, ", ".join("%s %d" % kv for kv in sorted(slot.items()))))
        total.update(slot)
    print("  all readers: " + (", ".join("%s %d" % kv for kv in sorted(total.items())) or "nothing moves"))
    for text, n in inp.repeat_stats.items():
        print("  %s: %d" % (text, n))


CLASS_OTHER_HEADER = ["source_file", "comparator", "class_counted", "class_under_the_other_reading",
                      "block"] + COUNT_COLS


def class_other_reading(rows, adjusted):
    """lca_class_other_reading.csv (Amendment 9 point 3): the counted rows against the better of
    two tunings, counted as "tuned or matched classical", with the class they would have under
    the other reading; per source file, comparator and block."""
    groups = OrderedDict()
    for r in rows:
        if r.class_other:
            block = BLOCK_MEANS if r.means_only else BLOCK_PAIRED
            groups.setdefault((r.source_file, r.comparator, r.comp_class, r.class_other, block), []).append(r)
    out = []
    for ident, group in groups.items():
        counts = tally(group, adjusted)
        out.append(list(ident) + [counts[k] for k in COUNT_COLS])
    return out


def selection_summary(stored, new, inp=None):
    """Rows by selection status and rows whose class changes (structure alone, no value of a row)."""
    counted = [r for r in new if r.status == COUNTED]
    complete = [r for r in stored if not r.sel_out] + counted
    paired = [r for r in complete if not r.means_only]
    means = [r for r in complete if r.means_only]
    out = OrderedDict()
    for name, rows in (("stored and counted rows, both blocks", complete), ("paired block", paired),
                       ("paired block, stored rows", [r for r in paired if r.stage == 0]),
                       ("paired block, new rows", [r for r in paired if r.stage > 0]),
                       ("means-only block", means), ("stored rows", stored)):
        c = Counter(r.sel_status for r in rows if r.sel_status)
        out["rows by selection status, " + name] = ", ".join(
            "%s %d" % (status, c[status]) for status in SEL_STATUSES if c.get(status)) or "none"
    out["new rows set aside: the selected kernel is classical in every fit"] = sum(
        1 for r in new if r.status == SET_ASIDE and r.aside == ASIDE_CLASSICAL)
    out["new rows set aside: no quantum member has a stored weight in any fit"] = sum(
        1 for r in new if r.status == SET_ASIDE and r.aside == ASIDE_NO_WEIGHT)
    out["new rows with one of these two statuses that are not counted for an earlier reason (duplicate, "
        "pooled copy, other set-aside)"] = sum(
            1 for r in new if r.sel_status in SEL_SET_ASIDE
            and not (r.status == SET_ASIDE and r.aside in (ASIDE_CLASSICAL, ASIDE_NO_WEIGHT)))
    out["stored rows with one of these two statuses (left out of the complete version)"] = sum(
        1 for r in stored if r.sel_out)
    if inp is not None and inp.picks is not None:
        absent = inp.picks_absent
        out["rows with the flag of Amendment 7 that the picks table does not hold (they take the flag of "
            "their kind of arm): read, of these counted"] = "%d, %d" % (
                len(absent), sum(1 for r in absent if r.stage == 0 or r.status == COUNTED))
        resolved = [r for r in complete if r.sel_status in (SEL_SOME, SEL_NO_WEIGHT_SOME)]
        out["counted rows with a flag of k of n fits: selecting arms, weighting arms"] = "%d, %d" % (
            sum(1 for r in resolved if r.sel_status == SEL_SOME),
            sum(1 for r in resolved if r.sel_status == SEL_NO_WEIGHT_SOME))
    out["rows whose comparator class changes: every row read"] = sum(1 for r in stored + new if class_changed(r))
    out["rows whose comparator class changes: stored and counted rows, both blocks"] = sum(
        1 for r in complete if class_changed(r))
    out["rows whose comparator class changes: paired block"] = sum(1 for r in paired if class_changed(r))
    out["rows whose comparator class changes: stored rows"] = sum(1 for r in stored if class_changed(r))
    out["rows against the better of two tunings (class under the other reading): stored and counted rows, "
        "both blocks"] = sum(1 for r in complete if r.class_other)
    return out


def print_selection(summary):
    print("Amendment 7 (selecting and weighting arms, comparator classes by what they are)")
    for name, value in summary.items():
        print("  %s: %s" % (name, value))


# --------------------------------------------------------------------------------------------
# duplicates, pooled copies, rows set aside, order of readings
# (Amendment 3 points 4 and 5, rule Q4, Amendment 4 point 2, Amendment 5 point 2)
# --------------------------------------------------------------------------------------------


def set_keys(stage1, noise_model):
    """The switch --noise-model changes the cell key of the rows of stage 1 file 12 only."""
    for r in stage1:
        if r.alt_key is not None:
            r.key = r.alt_key if noise_model == "level-mode" else r.main_key


SEEDS_IN_WORDS = re.compile(r"seeds\s+(\d+)\s*(?:to|-)\s*(\d+)", re.I)
SEEDS_SHORT = re.compile(r"(?<![A-Za-z0-9])s(\d+)[_-](\d+)(?![0-9])")
SEEDS_POOLED20 = re.compile(r"pooled20|20 seeds pooled", re.I)
SEEDS_DRAW = re.compile(r"\bdraws?\s+(\d+(?:\s*(?:-|to)\s*\d+)?)", re.I)


def seed_set_of(protocol):
    """Amendment 9 point 6: the seed set that a protocol names: "seeds a to b" (also written
    sa_b or sa-b), "pooled20" or "20 seeds pooled" (seeds 0 to 19), "draw(s) n"; the empty text
    where it names none."""
    parts = []
    m = SEEDS_IN_WORDS.search(protocol) or SEEDS_SHORT.search(protocol)
    if m:
        parts.append("seeds %d to %d" % (int(m.group(1)), int(m.group(2))))
    elif SEEDS_POOLED20.search(protocol):
        parts.append("seeds 0 to 19")
    d = SEEDS_DRAW.search(protocol)
    if d:
        parts.append("draw " + re.sub(r"\s+", " ", d.group(1)))
    return "; ".join(parts)


def set_status(inp, stored, new, overlap, test_rule, repeat_rule="declared"):
    """Duplicates, pooled copies and rows set aside.

    repeat_rule "declared" (amendments 3 to 8): a row is a duplicate when a row of a declared
    source (same_fits_as, or an earlier row of its own reader where the reader declares
    same_fits_within) has the same cell key without the line, the same number of seeds and the
    same mean difference (1e-9, or the tolerance its reader states). Rows of stage 1 that carry
    a group of fits only match rows of the same group.

    repeat_rule "one-rule" (Amendment 9 point 6), for every reader of every stage. Inside a
    reader: an earlier row with the same cell key, the same seed set named by the protocol, the
    same number of seeds, the same group of fits and an equal difference, unless
    lca_repeat_facts.csv says "other fits" for the pair. Across readers: a row of a declared
    source as before, unless the two protocols name different seed sets. The first earlier row
    that qualifies is the original.

    Identical fits stored once with a test and once without (Amendment 6 point 2, --test-rule
    tested-row-kept): the row without the p is the duplicate, whichever reader declared it; a row
    of the stored table is never set aside. --test-rule p: a row with a p is never a duplicate of
    a row without one, and nothing else changes (letter of Amendment 5). --test-rule means-only:
    the same for means-only rows alone. Order of the reasons for a row that is not counted:
    duplicate, pooled copy, set aside (with --overlap pooled-first: pooled copy, duplicate, set
    aside)."""
    spec = inp.spec
    by_unit = defaultdict(lambda: defaultdict(list))
    units = set()
    for r in stored + new:
        units.add(r.unit)
        r.seed_set = seed_set_of(r.protocol)
        if r.delta is not None:
            by_unit[r.unit][(r.key[1:], r.n)].append(r)

    def units_of(target):
        """A declared source: a reader id, a file of the stored table, or a stage 1 file."""
        if target in units:
            return [target]
        if "S1:" + target in units:
            return ["S1:" + target]
        prefix = (target if target.startswith("S1:") else "S1:" + target) + "#"
        return [u for u in units if u.startswith(prefix)]

    declared = {}
    for reader in spec.all_readers():
        sources = []
        for target in reader.get("same_fits_as") or []:
            sources += units_of(target)
        declared[reader.get("id")] = (sources, bool(reader.get("same_fits_within")))
    for unit, decl in spec.declarations.items():
        sources = []
        for target in decl.get("same_fits_as") or []:
            sources += units_of(target)
        declared[unit] = (sources, bool(decl.get("same_fits_within")))

    def has_p(row):
        return row.p is not None or row.p_against is not None

    def same_fits(row, other):
        if abs(other.delta - row.delta) > row.tolerance:
            return False
        return row.group is None or other.group is None or row.group == other.group

    def fact_of(row, other):
        """Evidence of lca_repeat_facts.csv for a later and an earlier row of one reader."""
        return spec.repeat_facts.get(((row.unit, row.source_file, row.protocol, row.label, row.encoder,
                                       row.cell, row.arm, row.comparator, row.metric),
                                      (other.protocol, other.arm, other.comparator)))

    def why_not(row, other):
        """Why an equal row is not the same fits under the one rule; empty where it is."""
        if other.unit == row.unit:
            if other.key != row.key:
                return "other cell key"
            if other.seed_set != row.seed_set:
                return "other seeds"
            return "other fits" if fact_of(row, other) == "other fits" else ""
        if row.seed_set and other.seed_set and row.seed_set != other.seed_set:
            return "other seeds"
        return ""

    def candidates(r, inside_always):
        """Equal rows that could be the original of r: rows of the declared sources, and earlier
        rows of its own reader (where it declares repeats inside its table, or always)."""
        if r.delta is None:
            return []
        sources, within = declared.get(r.unit, ([], False))
        lookup = (r.key[1:], r.n)
        found = []
        for source in sources:
            found += [o for o in by_unit[source].get(lookup, ()) if o is not r and same_fits(r, o)
                      and (source != r.unit or o.uid < r.uid)]
        if (within or inside_always) and r.unit not in sources:
            found += [o for o in by_unit[r.unit].get(lookup, ()) if o.uid < r.uid and same_fits(r, o)]
        return found

    def partners_declared(r):
        return candidates(r, False)

    def partners_one_rule(r):
        return [o for o in candidates(r, True) if not why_not(r, o)]

    def duplicates_under(partners_of):
        """(rows that equal an original, rows without a p turned into the duplicate of a row
        that stores their test, stored rows that would be turned)."""
        match = set()
        turned = {}
        n_stored = 0
        for r in new:
            partners = partners_of(r)
            if not partners:
                continue
            if test_rule == "means-only":
                if any(r.means_only or not o.means_only for o in partners):
                    match.add(r.uid)
            elif not has_p(r):
                match.add(r.uid)
            elif any(has_p(o) for o in partners):
                match.add(r.uid)
            elif test_rule == "tested-row-kept":
                for o in partners:  # this row stores the test: the rows without it are the duplicates
                    if o.stage == 0:
                        n_stored += 1
                    else:
                        turned.setdefault(o.uid, r)
        return match, turned, n_stored

    match_old, turned_old, n_stored_old = duplicates_under(partners_declared)
    if repeat_rule == "one-rule":
        match, turned, n_stored_untested = duplicates_under(partners_one_rule)
    else:
        match, turned, n_stored_untested = match_old, turned_old, n_stored_old

    # what the one rule moves against the rule of amendments 3 to 8, per reader
    inp.repeat_moves = OrderedDict()
    inp.repeat_stats = Counter()
    if repeat_rule == "one-rule":
        old_set = match_old | set(turned_old)
        new_set = match | set(turned)
        by_uid = dict((r.uid, r) for r in new)
        for r in new:
            was, now = r.uid in old_set, r.uid in new_set
            if was == now:
                continue
            slot = inp.repeat_moves.setdefault(r.unit, Counter())
            if now:
                slot["newly set aside, means only" if r.means_only else "newly set aside, paired"] += 1
                continue
            # a duplicate until now that returns: why its originals no longer hold
            if r.uid in match_old:
                reasons = [why_not(r, o) for o in partners_declared(r)]
            else:
                reasons = [why_not(turned_old[r.uid], r)]
            first = reasons[0] if reasons else ""
            slot["returns: " + (first or "not established")] += 1
            if len(set(reasons)) > 1:
                slot["returns with several reasons among their earlier rows"] += 1
        inp.repeat_units = {}
        for r in new:
            if r.unit in inp.repeat_moves and r.unit not in inp.repeat_units:
                # the third field: whether the reader declared repeats inside its table until now
                inp.repeat_units[r.unit] = [r.source_file, int(bool(r.means_only)),
                                            int(declared.get(r.unit, ([], False))[1])]
        # the pairs of equal rows inside a reader against the pairs of lca_repeat_facts.csv
        held = set()
        for r in new:
            if r.delta is None:
                continue
            for o in by_unit[r.unit].get((r.key[1:], r.n), ()):
                if o.uid < r.uid and o.key == r.key and same_fits(r, o) and o.seed_set == r.seed_set:
                    inp.repeat_stats["pairs of equal rows inside a reader (same cell key, seed set, number "
                                     "of seeds, group of fits and difference)"] += 1
                    kind = fact_of(r, o)
                    if kind is None:
                        inp.repeat_stats["of these without an entry in " + REPEAT_FACTS
                                         + " (equal numbers decide)"] += 1
                    else:
                        held.add(((r.unit, r.source_file, r.protocol, r.label, r.encoder, r.cell, r.arm,
                                   r.comparator, r.metric), (o.protocol, o.arm, o.comparator)))
                        inp.repeat_stats["of these with the entry: " + kind] += 1
        inp.repeat_stats["entries of " + REPEAT_FACTS + " that fit no such pair of the recount"] = sum(
            1 for later, earlier, kind, seed_set, n in spec.repeat_fact_rows if (later, earlier) not in held)

    pooled_stage1 = dict()
    for entry in spec.stage1_pooled:
        pooled_stage1[(entry.get("file"), entry.get("protocol"), entry.get("encoder"),
                       entry.get("comparator"))] = entry.get("of")
    for r in new:
        r.dup_match = r.uid in match
        r.dup_declared = r.uid in match_old
        r.status = COUNTED
        if r.stage == 1:
            r.pooled_of = pooled_stage1.get((r.source_file, r.protocol, r.encoder, r.comparator))
        is_duplicate = r.dup_match or r.uid in turned
        is_pooled = r.pooled_of is not None
        r.also_duplicate = is_pooled and is_duplicate
        if is_duplicate and (overlap == "duplicate-first" or not is_pooled):
            r.status = DUPLICATE
        elif is_pooled:
            r.status = POOLED_COPY
        elif r.aside is not None:
            r.status = SET_ASIDE
    inp.turned = OrderedDict()
    for uid, keeper in turned.items():
        inp.turned[uid] = keeper.source_file
    inp.stored_untested_partners = n_stored_untested


def set_reading_classes(inp, stored, new):
    """Order of Amendment 3 point 5 and Amendment 5 point 2: stored rows first, then the counted
    new rows by the first commit of their file, ties in the order in which the rows are read; the
    means-only rows come after every other new row."""
    spec = inp.spec
    for r in new:
        r.commit = spec.first_commit.get(r.source_file)
        r.reading_class = ""
    counted = [r for r in new if r.status == COUNTED]
    counted.sort(key=lambda r: (r.means_only, r.commit if r.commit is not None else float("inf"), r.uid))
    seen = set(r.key for r in stored)
    for r in counted:
        r.reading_class = REPEAT if r.key in seen else FIRST
        seen.add(r.key)
    return counted


def status_table(stage1, stage2, stage2b):
    """Rows read, counted and not counted by reason, per stage (no value of a row is used)."""
    table = OrderedDict()
    groups = [("stage 1", stage1), ("stage 2", stage2),
              ("stage 2b (means only)", [r for r in stage2b if r.stage == 3])]
    for number in sorted(set(r.stage for r in stage2b if r.stage > 3)):  # the later reader lists
        groups.append((LATER_STAGE_LABELS.get(number, "later reader list"),
                       [r for r in stage2b if r.stage == number]))
    for name, rows in groups:
        c = Counter(r.status for r in rows)
        table[name] = OrderedDict([("rows_read", len(rows)), ("counted", c.get(COUNTED, 0)),
                                   ("duplicates", c.get(DUPLICATE, 0)),
                                   ("pooled_copies", c.get(POOLED_COPY, 0)),
                                   ("set_aside", c.get(SET_ASIDE, 0))])
    return table


def block_table(stored, new):
    """Rows of the paired block and of the means-only block (no value of a row is used)."""
    counted = [r for r in new if r.status == COUNTED]
    c = Counter(r.status for r in new)
    kept = [r for r in stored if not r.sel_out]  # Amendment 7 point 1: the complete version
    paired = kept + [r for r in counted if not r.means_only]
    first = kept + [r for r in counted if not r.means_only and r.reading_class == FIRST]
    means = [r for r in counted if r.means_only]
    means_first = [r for r in means if r.reading_class == FIRST]

    def families(rows):
        return len(set(r.family() for r in rows))

    return OrderedDict([
        ("paired block: stored rows and counted rows that are not means only", len(paired)),
        ("paired block, count 2: stored rows and first readings", len(first)),
        ("means-only block: pairings", len(means)),
        ("means-only block: pairings on cells that no paired row reads", len(means_first)),
        ("families (source file, protocol, quantum arm, comparator, metric): paired block", families(paired)),
        ("families: paired block, count 2", families(first)),
        ("families: means-only block", families(means)),
        ("families: means-only block, pairings on cells that no paired row reads", families(means_first)),
        ("means-only block: pairings of a pooled cell (pooled_cell 1)", sum(1 for r in means if r.pooled_cell)),
        ("rows not counted", c.get(DUPLICATE, 0) + c.get(POOLED_COPY, 0) + c.get(SET_ASIDE, 0)),
        ("  duplicates", c.get(DUPLICATE, 0)),
        ("  pooled copies", c.get(POOLED_COPY, 0)),
        ("  set aside", c.get(SET_ASIDE, 0)),
    ])


def print_blocks(blocks):
    print("Blocks (Amendment 6 point 1)")
    for name, value in blocks.items():
        print("  %s: %d" % (name, value))


def expectation_checks(inp, stage2b, stats_2b):
    """The numbers of identical rows that the stage 2b readers state, against the rows found."""
    found = Counter(r.unit for r in stage2b if r.dup_declared)  # stated under the declared rule
    differs = []
    n_stated = 0
    for rid, (reader, problems, n_file, n_selected) in stats_2b.items():
        for field in ("identical_to_same_fits_as_expected", "duplicates_expected"):
            if field in reader:
                n_stated += 1
                if reader[field] != found.get(rid, 0):
                    differs.append("%s %s %d, found %d" % (rid, field, reader[field], found.get(rid, 0)))
    inp.check("stage 2b readers whose stated number of identical rows differs from the rows found "
              "(of %d readers that state one)" % n_stated, "none",
              "; ".join(differs[:12]) + (" ... (%d readers)" % len(differs) if len(differs) > 12 else "")
              or "none")


# --------------------------------------------------------------------------------------------
# counting
# --------------------------------------------------------------------------------------------


def holm_in_scope(rows):
    """Holm inside each family over the rows of the scope that have a p."""
    members = defaultdict(list)
    for r in rows:
        if r.p is not None:
            members[r.family()].append(r)
    adjusted = {}
    size = {}
    for fam, group in members.items():
        size[fam] = len(group)
        for r, value in zip(group, holm_adjust([g.p for g in group])):
            adjusted[r.uid] = value
    return adjusted, size


def is_ahead(r, adjusted):
    h = adjusted.get(r.uid)
    return r.delta is not None and r.delta > 0 and h is not None and h < ALPHA


def is_behind(r, adjusted):
    h = adjusted.get(r.uid)
    return r.delta is not None and r.delta < 0 and h is not None and h < ALPHA


def tally(rows, adjusted):
    c = OrderedDict((name, 0) for name in COUNT_COLS)
    families = set()
    for r in rows:
        c["contrasts"] += 1
        families.add(r.family())
        delta, p = r.delta, r.p
        if p is not None:
            c["contrasts_with_p"] += 1
        if delta is None:
            c["no_mean_stored"] += 1
            continue
        if delta > 0:
            c["ahead_on_mean"] += 1
        elif delta < 0:
            c["behind_on_mean"] += 1
        else:
            c["equal_on_mean"] += 1
        if p is not None:
            if p < ALPHA:
                if delta > 0:
                    c["ahead_raw_p_lt_0_05"] += 1
                elif delta < 0:
                    c["behind_raw_p_lt_0_05"] += 1
            h = adjusted.get(r.uid)
            if h is not None and h < ALPHA:
                if delta > 0:
                    c["ahead_after_holm"] += 1
                    if r.holm_stored is None or r.holm_stored < ALPHA:
                        c["ahead_after_holm_and_stored_holm"] += 1
                elif delta < 0:
                    c["behind_after_holm"] += 1
        else:
            if delta > 0 and r.lo is not None and r.lo > 0:
                c["interval_above_0_no_p"] += 1
            if delta < 0 and r.hi is not None and r.hi < 0:
                c["interval_below_0_no_p"] += 1
    c["families"] = len(families)
    return c


def lead_record(r, holm_value, family_size_with_p):
    return OrderedDict([
        ("source_file", r.source_file),
        ("protocol", r.protocol),
        ("data_or_label", r.label),
        ("encoder", r.encoder),
        ("cell", r.cell),
        ("quantum_arm", r.arm),
        ("comparator", r.comparator),
        ("metric", r.metric),
        ("n_seeds", r.n_text),
        ("delta", num_text(r.delta)),
        ("p", num_text(r.p)),
        ("family_size_with_p", str(family_size_with_p)),
        ("p_holm", num_text(holm_value)),
        ("holm_stored_in_source", num_text(r.holm_stored)),
        ("reading_class", r.reading_class),
        ("cell_key", r.cell_key()),
    ])


def first_readings_inside(stored_rows, counted_rows):
    """First readings when the order of readings is applied to the rows of one version alone."""
    seen = set(r.key for r in stored_rows)
    ordered = sorted(counted_rows, key=lambda r: (r.means_only, r.commit if r.commit is not None
                                                  else float("inf"), r.uid))
    first = set()
    for r in ordered:
        if r.key not in seen:
            first.add(r.uid)
        seen.add(r.key)
    return [r for r in counted_rows if r.uid in first]


def scope_rows_of(stored, counted, version, version_readings, one_sided, selection=False):
    """Rows of every scope of the totals inside one version (the stored scope with the stored
    expression is counted apart). Amendment 6 point 1: the count scopes are over the paired
    block; the pairings stored as means only are scopes of their own. selection: with the scopes
    of Amendment 7 point 1."""
    stored_v = [r for r in stored if r.in_version(version)]
    counted_v = [r for r in counted if r.in_version(version)]
    if version_readings == "per-version" and version != "V1":
        first_all = first_readings_inside(stored_v, counted_v)
    else:
        first_all = [r for r in counted_v if r.reading_class == FIRST]
    paired = [r for r in counted_v if not r.means_only]
    first = [r for r in first_all if not r.means_only]
    means = [r for r in counted_v if r.means_only]

    def plain(rows):
        return [r for r in rows if not r.not_plain]

    def gates(rows):
        return [r for r in rows if not r.product_circuit]

    def without(rows, statuses):
        return [r for r in rows if r.sel_status not in statuses]

    all_stored = stored_v
    # Amendment 7 point 1: a stored row whose selected kernel is classical in every fit stays in
    # the stored scopes and is left out of the complete version
    stored_v = [r for r in stored_v if not r.sel_out]
    scopes = OrderedDict([
        (S_STORED_NOW[one_sided], all_stored),
        (S_COUNT1, stored_v + paired),
        (S_COUNT2, stored_v + first),
        (S_NEW_ALL, paired),
        (S_NEW_FIRST, first),
        (S_COUNT1_PLAIN, stored_v + plain(paired)),
        (S_COUNT2_PLAIN, stored_v + plain(first)),
        (S_COUNT1_GATES, stored_v + gates(paired)),
        (S_COUNT2_GATES, stored_v + gates(first)),
        (S_COUNT1_STRICT, stored_v + gates(plain(paired))),
        (S_COUNT2_STRICT, stored_v + gates(plain(first))),
        (S_MEANS_ALL, means),
        (S_MEANS_FIRST, [r for r in first_all if r.means_only]),
        (S_MEANS_STRICT, gates(plain(means))),
    ])
    if selection:  # the totals with and without the flagged rows of selecting or weighting arms
        scopes[S_COUNT1_SEL_MIXED] = without(stored_v + paired, (SEL_SOME,))
        scopes[S_COUNT2_SEL_MIXED] = without(stored_v + first, (SEL_SOME,))
        if selection == "amendment 9":  # one more flag; "every flagged row" for "both kinds"
            scopes[S_COUNT1_SEL_NO_WEIGHT] = without(stored_v + paired, (SEL_NO_WEIGHT_SOME,))
            scopes[S_COUNT2_SEL_NO_WEIGHT] = without(stored_v + first, (SEL_NO_WEIGHT_SOME,))
        scopes[S_COUNT1_SEL_UNSTORED] = without(stored_v + paired, SEL_UNSTORED)
        scopes[S_COUNT2_SEL_UNSTORED] = without(stored_v + first, SEL_UNSTORED)
        if selection == "amendment 9":
            scopes[S_COUNT1_SEL_EVERY] = without(stored_v + paired, SEL_FLAGGED)
            scopes[S_COUNT2_SEL_EVERY] = without(stored_v + first, SEL_FLAGGED)
            scopes[S_MEANS_SEL_EVERY] = without(means, SEL_FLAGGED)
        else:
            scopes[S_COUNT1_SEL_BOTH] = without(stored_v + paired, SEL_FLAGGED)
            scopes[S_COUNT2_SEL_BOTH] = without(stored_v + first, SEL_FLAGGED)
            scopes[S_MEANS_SEL_BOTH] = without(means, SEL_FLAGGED)
    return scopes


# --------------------------------------------------------------------------------------------
# tables of Amendment 5: status of the leads, settings, mirror image, paragraph
# --------------------------------------------------------------------------------------------


def f1_or_auc(metric):
    m = metric.lower()
    return "f1" in m or "auc" in m


def smallest_step(r):
    """Smallest step of the sign-flip test of a row (Amendment 5 point 1)."""
    if r.step is not None:
        return r.step
    return 2.0 ** (-r.n) if r.n is not None else None


def level_of(r, fact):
    """single cell or pooled: from the pair facts, else the flag of the reader, else (stored rows)
    the cell text."""
    if fact is not None and fact.get("cell_level"):
        return LEVEL_SINGLE if fact["cell_level"].strip().lower().startswith("single cell") else LEVEL_POOLED
    return LEVEL_POOLED if r.pooled_cell else LEVEL_SINGLE


def regime_of(cell, level):
    """Amendment 5 point 7, from the cell text."""
    if "ntrain=" in cell:
        return "small training set"
    if level == LEVEL_POOLED:
        return "pooled: " + cell
    q = one_qubit_count(cell)
    if q is None:
        return cell
    if q <= 16:
        return "q up to 16"
    return "q 17 to 64" if q <= 64 else "q above 64"


def standing(r, adjusted):
    if is_ahead(r, adjusted):
        return "ahead"
    return "behind" if is_behind(r, adjusted) else "tie"


def lead_status(inp, table, adjusted, family_size):
    """One line per cell key with a counted row ahead after Holm against a tuned, matched or best
    classical comparator, on a real or public label, with no mis-scaled arm (Amendment 5 point 6).
    table: the rows of count 1 in the order of the table."""
    facts = inp.spec.facts
    by_key = defaultdict(list)
    by_setting = defaultdict(list)  # the cell key without the comparator role
    for r in table:
        by_key[r.key].append(r)
        if r.strong_comparator():
            by_setting[r.key[:6] + r.key[7:]].append(r)

    def qualifies(r):
        return is_ahead(r, adjusted) and r.strong_comparator() \
            and r.label_class in ("real", "public") and not r.mis_scaled

    out = []
    mains = []
    done = set()
    for lead in table:
        if lead.key in done or not qualifies(lead):
            continue
        done.add(lead.key)
        readings = by_key[lead.key]
        ahead = [r for r in readings if qualifies(r)]
        main = min(ahead, key=lambda r: (adjusted[r.uid], r.uid))
        fact_of = dict((r.uid, facts.get((r.source_file, r.arm, r.comparator))) for r in ahead)
        main_fact = fact_of[main.uid]
        answers = []
        for r in ahead:
            fact = fact_of[r.uid]
            if fact is None:
                answers.append(None)
            else:
                answers.append(all(str(fact.get(k, "")).strip().lower() == "yes" for k in FACT_SAME_KEYS))
        if any(a is False for a in answers):
            like_for_like = "no"
        elif any(a is None for a in answers):
            like_for_like = NOT_ESTABLISHED
        else:
            like_for_like = "yes"
        what_differs = "; ".join(sorted(set(fact.get("what_differs", "") for fact in fact_of.values()
                                            if fact is not None and fact.get("what_differs"))))
        level = level_of(main, main_fact)
        all_ahead = [r for r in readings if is_ahead(r, adjusted)]
        behind = [r for r in readings if is_behind(r, adjusted)]
        independent = [r for r in all_ahead if r.reading_kind in INDEPENDENT_KINDS]
        if len(readings) == 1:
            reading_status = "single reading"
        elif behind:
            reading_status = "reversed"
        elif len(independent) >= 2:
            reading_status = "confirmed by a second reading"
        elif all(r.reading_kind == RK_POOLED for r in all_ahead):
            reading_status = "lead in a pooled reading only"
        elif len(all_ahead) >= 2:
            reading_status = "ahead again on the same data"
        else:
            reading_status = "not repeated"
        second_on = ""
        if reading_status == "confirmed by a second reading":
            second_on = RK_OTHER_SEEDS if any(r.reading_kind == RK_OTHER_SEEDS for r in independent) \
                else "another run or file (seeds not established as different)"
        size = family_size.get(main.family(), 0)
        step = smallest_step(main)
        reachable = "" if step is None else num_text(min(1.0, size * 2.0 * step))
        rivals = by_setting[lead.key[:6] + lead.key[7:]]
        strongest = min(rivals, key=lambda r: (r.delta if r.delta is not None else float("inf"), r.uid))
        best_set = [r for r in rivals if r.comp_class == CLASS_BEST]
        strongest_best = min(best_set, key=lambda r: (r.delta if r.delta is not None else float("inf"), r.uid)) \
            if best_set else None
        deltas = [r.delta for r in ahead]
        mains.append(main)
        out.append(OrderedDict([
            ("cell_key", KEY_SEPARATOR.join(lead.key)),
            ("label_class", main.label_class),
            ("line", lead.key[0]),
            ("data_or_label", main.label),
            ("encoder", main.encoder),
            ("cell", main.cell),
            ("metric", main.metric),
            ("kernel_kind", main.kernel_kind),
            ("level", level),
            ("regime", regime_of(main.cell, level)),
            ("in_V2", "yes" if all(r.in_version("V2") for r in ahead) else "no"),
            ("in_V3", "yes" if all(r.in_version("V3") for r in ahead) else "no"),
            ("readme_status", main_fact.get("readme_status", NOT_ESTABLISHED) if main_fact else NOT_ESTABLISHED),
            ("like_for_like", like_for_like),
            ("what_differs", what_differs),
            ("readings", len(readings)),
            ("seeds", "; ".join(sorted(set(r.n_text for r in readings), key=lambda t: (to_float(t) or 0, t)))),
            ("readings_ahead_after_holm", len(all_ahead)),
            ("readings_behind_after_holm", len(behind)),
            ("readings_mean_above_zero", sum(1 for r in readings if r.delta is not None and r.delta > 0)),
            ("readings_mean_below_zero", sum(1 for r in readings if r.delta is not None and r.delta < 0)),
            ("readings_without_a_test", sum(1 for r in readings if r.p is None)),
            ("independent_readings_ahead", len(independent)),
            ("reading_status", reading_status),
            ("second_reading_on", second_on),
            ("family_size", size),
            ("seeds_main", main.n_text),
            ("smallest_reachable_holm_p", reachable),
            ("source_file", main.source_file),
            ("protocol", main.protocol),
            ("quantum_arm", main.arm),
            ("comparator", main.comparator),
            ("comparator_class", main.comp_class),
            ("not_plain_kernel_svm", int(main.not_plain)),
            ("p_holm_main", num_text(adjusted[main.uid])),
            ("strongest_comparator_in_table", strongest.comparator),
            ("difference_against_it", num_text(strongest.delta)),
            ("standing_against_it", standing(strongest, adjusted)),
            ("strong_comparators_in_table", len(set(r.comparator for r in rivals))),
            ("strong_rows_in_table", len(rivals)),
            ("strong_rows_ahead", sum(1 for r in rivals if is_ahead(r, adjusted))),
            ("strong_rows_behind", sum(1 for r in rivals if is_behind(r, adjusted))),
            ("best_set_rows", len(best_set)),
            ("best_set_rows_ahead", sum(1 for r in best_set if is_ahead(r, adjusted))),
            ("best_set_rows_behind", sum(1 for r in best_set if is_behind(r, adjusted))),
            ("standing_against_the_strongest_best_set",
             standing(strongest_best, adjusted) if strongest_best is not None else ""),
            ("rows_ahead", len(ahead)),
            ("lead_main", num_text(main.delta)),
            ("lead_smallest", num_text(min(deltas))),
            ("lead_largest", num_text(max(deltas))),
            ("interval_lo", num_text(main.lo)),
            ("interval_hi", num_text(main.hi)),
            # Amendment 7 point 1: the selection status of the main row of the cell
            ("selection_status", main.sel_status),
            ("selection_rule_kind", main.sel_rule),
            ("selection_fits", main.sel_fits),
            ("selection_fits_with_a_quantum_member", main.sel_with_q),
            ("selection_picks", main.sel_picks),
            ("selection_flag", selection_flag(main)),
        ]))
    return out, mains


def unit_of(spec, r):
    """Data unit of the reading group of a row (source file, protocol, start of the cell text),
    or None where the list of units has no such group."""
    for unit in spec.units.get((r.source_file, r.protocol), ()):
        if r.cell.startswith(unit.get("cell_prefix") or ""):
            return unit
    return None


def relation(main_unit, other_unit):
    """Relation of a reading to another one, from the data units alone."""
    if main_unit is None or other_unit is None:
        return REL_UNKNOWN
    a, b = main_unit.get("data_unit"), other_unit.get("data_unit")
    if a == b:
        return REL_SAME
    if b in (main_unit.get("contains") or []):
        return REL_PART
    if a in (other_unit.get("contains") or []):
        return REL_CONTAINS
    if b in (main_unit.get("overlaps") or []) or a in (other_unit.get("overlaps") or []):
        return REL_SHARES
    return REL_NEW


def loose_label(label):
    return "insurance" if label == "ins" else label


def loose_metric(metric):
    m = metric.lower()
    if m.startswith("test_"):
        m = m[5:]
    return "acc" if m == "accuracy" else m


def loose_arms(r):
    names = set([r.arm, r.key[5]])
    if names & set(["qsvm_rule (exact)", "qsvm_C1_rule"]):
        names |= set(["qsvm_rule (exact)", "qsvm_C1_rule"])
    return names


def cell_size(cell):
    """(the cell text gives a number of training rows, that number or None for the full set)."""
    m = re.search(r"(?:ntrain|N)=(\w+)", cell)
    if not m:
        return False, None
    value = m.group(1)
    return True, None if value == "full" else to_float(value)


def cell_q(r):
    """The q of a cell text as an interval, or None where the text holds no q."""
    cell = r.cell
    if r.source_file.rsplit("/", 1)[-1] in FILES_WITH_LABEL_CELLS and cell.startswith("label="):
        return (4, 12)
    m = re.search(r"\bq\s*(\d+)\s*-\s*(\d+)", cell)  # regime=q a-b, qa-b
    if m:
        return (int(m.group(1)), int(m.group(2)))
    for pattern in (r"small\(([^)]*)\)", r"mean over q\s*(.*)$"):
        m = re.search(pattern, cell)
        if m:
            numbers = [int(x) for x in re.findall(r"\d+", m.group(1))]
            if numbers:
                return (min(numbers), max(numbers))
    numbers = [int(x) for x in re.findall(r"\bq\s*(\d+)", cell)]
    if numbers:
        return (min(numbers), max(numbers))
    return None


def same_regime(main, other):
    """Rule R3 of Amendment 6 point 4: the same training size and the q inside the q of the
    main row."""
    main_has_size, main_size = cell_size(main.cell)
    other_has_size, other_size = cell_size(other.cell)
    main_q, other_q = cell_q(main), cell_q(other)
    if (main_q is None and not main_has_size) or (other_q is None and not other_has_size):
        return main.cell == other.cell  # neither q nor size: matched only by the same text
    if main_size != other_size:
        return False
    if main_q is None:
        return True  # a main row without a q is matched on the size alone
    return other_q is not None and main_q[0] <= other_q[0] and other_q[1] <= main_q[1]


def add_related(inp, table, status, mains, adjusted, family_size, untested):
    """Related readings of the lead cells under the looser key, their data units and the
    replication status of each cell (Amendment 6 point 4). Adds the columns to the status table
    and returns the list of the related readings."""
    spec = inp.spec
    index = defaultdict(list)
    for r in table:
        index[(loose_label(r.label), r.encoder, loose_metric(r.metric))].append(r)
    listed = []
    for s, main in zip(status, mains):
        main_unit = unit_of(spec, main)
        arms = loose_arms(main)
        comparators = set([main.comparator, main.key[6]])
        readings = []
        for r in index[(loose_label(main.label), main.encoder, loose_metric(main.metric))]:
            if r is main or not (loose_arms(r) & arms) \
                    or not (set([r.comparator, r.key[6]]) & comparators) or not same_regime(main, r):
                continue
            unit = unit_of(spec, r)
            # a related reading that stores no p: "no test" (the census records this fourth value
            # as a deviation from the three standings of the amendment), or a tie by the letter
            stand = "no test" if r.p is None and untested == "no-test" else standing(r, adjusted)
            readings.append((r, unit, relation(main_unit, unit), stand,
                             not (unit is not None and unit.get("not_used_for_status"))))
        used = [x for x in readings if x[4]]
        ahead = [(main, main_unit)] + [(r, unit) for r, unit, rel, stand, use in used if stand == "ahead"]
        if any(stand == "behind" for r, unit, rel, stand, use in used):
            replication = "contradicted"
        elif any(relation(ahead[i][1], ahead[j][1]) in NEW_DATA
                 for i in range(len(ahead)) for j in range(i + 1, len(ahead))):
            replication = "replicated on new data"
        elif len(ahead) > 1:
            replication = "repeated on the same data only"
        else:
            replication = "not repeated"
        s["replication_status"] = replication
        s["related_readings"] = len(readings)
        s["related_readings_used"] = len(used)
        on_new = Counter(x[3] for x in used if x[2] in NEW_DATA)
        on_same = Counter(x[3] for x in used if x[2] not in NEW_DATA)
        for name, c in (("related_on_new_data", on_new), ("related_on_the_same_data", on_same)):
            s[name] = "%d: %d ahead, %d tie, %d behind, %d without a test" % (
                sum(c.values()), c["ahead"], c["tie"], c["behind"], c["no test"])
        s["related_on_new_data_ahead"] = on_new["ahead"]
        s["related_on_new_data_tie"] = on_new["tie"]
        s["related_on_new_data_without_a_test"] = on_new["no test"]
        s["related_on_new_data_behind"] = on_new["behind"]
        s["related_on_the_same_data_ahead"] = on_same["ahead"]
        s["related_presented_as_replication_by_the_readme"] = sum(
            1 for r, unit, rel, stand, use in readings
            if unit is not None and unit.get("readme_presents_as") == "replication on new data")
        s["main_data_unit"] = main_unit.get("data_unit", "") if main_unit else NOT_ESTABLISHED
        for r, unit, rel, stand, use in readings:
            listed.append(OrderedDict([
                ("lead_cell_key", s["cell_key"]),
                ("lead_data_unit", s["main_data_unit"]),
                ("source_file", r.source_file),
                ("protocol", r.protocol),
                ("data_or_label", r.label),
                ("encoder", r.encoder),
                ("cell", r.cell),
                ("metric", r.metric),
                ("quantum_arm", r.arm),
                ("comparator", r.comparator),
                ("n_seeds", r.n_text),
                ("reading_kind", r.reading_kind),
                ("same_cell_key", int(r.key == main.key)),
                ("data_unit", unit.get("data_unit", "") if unit else NOT_ESTABLISHED),
                ("relation_to_the_main_row", rel),
                ("delta_quantum_minus_comparator", num_text(r.delta)),
                ("family_size", family_size.get(r.family(), 0)),
                ("p_holm", num_text(adjusted.get(r.uid))),
                ("standing", stand),
                ("without_a_test", int(r.p is None)),
                ("used_for_status", int(use)),
                ("readme_presents_as", unit.get("readme_presents_as", "") if unit else ""),
                ("readme_quote", unit.get("readme_quote", "") if unit else ""),
                ("cell_key", r.cell_key()),
            ]))
    return listed


def lead_settings(status):
    """The cells of the status table by label class, line, label, kind of kernel and regime
    (Amendment 5 point 7); column names as in the table of the census."""
    groups = OrderedDict()
    for s in status:
        groups.setdefault(tuple(s[k] for k in SETTING_KEYS), []).append(s)
    out = []
    for ident, cells in groups.items():
        rec = OrderedDict(zip(SETTING_KEYS, ident))
        rec["cells"] = len(cells)
        rec["rows_ahead"] = sum(s["rows_ahead"] for s in cells)
        rec["metrics"] = "; ".join(sorted(set(s["metric"] for s in cells)))
        rec["comparators"] = "; ".join(sorted(set(s["comparator"] for s in cells)))
        rec["smallest_lead"] = num_text(min(float(s["lead_smallest"]) for s in cells))
        rec["largest_lead"] = num_text(max(float(s["lead_largest"]) for s in cells))
        for status_name in READING_STATUSES:
            rec["cells " + status_name] = sum(1 for s in cells if s["reading_status"] == status_name)
        rec["of the confirmed, on other seeds or splits"] = sum(
            1 for s in cells if s["second_reading_on"] == RK_OTHER_SEEDS)
        for answer in ("yes", "no", NOT_ESTABLISHED):
            rec["cells like for like: " + answer] = sum(1 for s in cells if s["like_for_like"] == answer)
        rec["cells_pooled"] = sum(1 for s in cells if s["level"] == LEVEL_POOLED)
        rec["cells_in_V2"] = sum(1 for s in cells if s["in_V2"] == "yes")
        rec["cells_in_V3"] = sum(1 for s in cells if s["in_V3"] == "yes")
        rec["cells_readme_artefact_corrected_or_superseded"] = sum(
            1 for s in cells if s["readme_status"] in ("artefact", "corrected", "superseded"))
        rec["cells_not_a_plain_kernel_svm"] = sum(1 for s in cells if s["not_plain_kernel_svm"])
        # a family cannot register where even its smallest reachable Holm p is not below 0.05
        rec["cells_family_cannot_register"] = sum(
            1 for s in cells if s["smallest_reachable_holm_p"] != ""
            and float(s["smallest_reachable_holm_p"]) >= ALPHA)
        rec["smallest_family"] = min(s["family_size"] for s in cells)
        rec["largest_family"] = max(s["family_size"] for s in cells)
        for answer in ("ahead", "tie", "behind"):
            rec["against the strongest comparator of the table: " + answer] = sum(
                1 for s in cells if s["standing_against_it"] == answer)
        rec["cells_with_a_best_set_row"] = sum(1 for s in cells if s["best_set_rows"] > 0)
        rec["cells_ahead_of_a_best_set"] = sum(1 for s in cells if s["best_set_rows_ahead"] > 0)
        rec["cells_behind_a_best_set"] = sum(1 for s in cells if s["best_set_rows_behind"] > 0)
        rec["cells_selection_mixed"] = sum(1 for s in cells if s["selection_status"] == SEL_SOME)
        rec["cells_selection_not_stored"] = sum(1 for s in cells if s["selection_status"] in SEL_UNSTORED)
        rec["cells_selection_no_stored_weight"] = sum(
            1 for s in cells if s["selection_status"] == SEL_NO_WEIGHT_SOME)
        out.append(rec)
    return out


class Cells(object):
    """Counts of one group of rows: rows, families, distinct cells, leads."""

    __slots__ = ("n", "with_p", "families", "cells", "above", "below", "equal", "ahead", "behind",
                 "ahead_cells", "behind_cells", "ahead_mis_scaled", "ahead_mixed_weight", "ahead_pooled",
                 "smallest", "largest", "largest_metric", "largest_f1_auc", "means", "means_above",
                 "means_below")

    def __init__(self):
        self.n = self.with_p = self.above = self.below = self.equal = self.ahead = self.behind = 0
        self.means = self.means_above = self.means_below = 0
        self.ahead_mis_scaled = self.ahead_mixed_weight = self.ahead_pooled = 0
        self.families, self.cells, self.ahead_cells, self.behind_cells = set(), set(), set(), set()
        self.smallest = self.largest = self.largest_f1_auc = None
        self.largest_metric = ""

    def add_row(self, r, adjusted, facts):
        self.n += 1
        self.families.add(r.family())
        self.cells.add(r.key)
        if r.p is not None:
            self.with_p += 1
        if r.delta is not None:
            if r.delta > 0:
                self.above += 1
            elif r.delta < 0:
                self.below += 1
            else:
                self.equal += 1
        if is_ahead(r, adjusted):
            self.ahead += 1
            self.ahead_cells.add(r.key)
            self.ahead_mis_scaled += int(r.mis_scaled)
            self.ahead_mixed_weight += int(r.mixed_weight)
            if level_of(r, facts.get((r.source_file, r.arm, r.comparator))) == LEVEL_POOLED:
                self.ahead_pooled += 1
            if self.smallest is None or r.delta < self.smallest:
                self.smallest = r.delta
            if self.largest is None or r.delta > self.largest:
                self.largest, self.largest_metric = r.delta, r.metric
            if f1_or_auc(r.metric) and (self.largest_f1_auc is None or r.delta > self.largest_f1_auc):
                self.largest_f1_auc = r.delta
        elif is_behind(r, adjusted):
            self.behind += 1
            self.behind_cells.add(r.key)

    def add_means_only(self, r):
        """A pairing stored as means only, beside the rows of the paired block."""
        self.means += 1
        if r.delta is not None and r.delta > 0:
            self.means_above += 1
        elif r.delta is not None and r.delta < 0:
            self.means_below += 1

    def merge(self, other):
        self.n += other.n
        self.with_p += other.with_p
        self.above += other.above
        self.below += other.below
        self.equal += other.equal
        self.means += other.means
        self.means_above += other.means_above
        self.means_below += other.means_below
        self.ahead += other.ahead
        self.behind += other.behind
        self.ahead_mis_scaled += other.ahead_mis_scaled
        self.ahead_mixed_weight += other.ahead_mixed_weight
        self.ahead_pooled += other.ahead_pooled
        self.families |= other.families
        self.cells |= other.cells
        self.ahead_cells |= other.ahead_cells
        self.behind_cells |= other.behind_cells
        if other.smallest is not None and (self.smallest is None or other.smallest < self.smallest):
            self.smallest = other.smallest
        if other.largest is not None and (self.largest is None or other.largest > self.largest):
            self.largest, self.largest_metric = other.largest, other.largest_metric
        if other.largest_f1_auc is not None and (self.largest_f1_auc is None
                                                 or other.largest_f1_auc > self.largest_f1_auc):
            self.largest_f1_auc = other.largest_f1_auc

    def values(self):
        """In the order of GROUP_COUNTS and GROUP_LEADS."""
        return [self.n, self.with_p, len(self.families), len(self.cells), self.above, self.below,
                self.ahead, len(self.ahead_cells), self.behind, len(self.behind_cells),
                self.ahead_mis_scaled, self.ahead_mixed_weight, self.ahead_pooled,
                num_text(self.smallest), num_text(self.largest), self.largest_metric,
                num_text(self.largest_f1_auc)]


def strong_balance(rows, means_rows, adjusted, version, facts):
    """The mirror image (Amendment 5 point 8, Amendment 6 point 1): rows of the paired block on
    real and, apart, public labels against a tuned, matched or best classical comparator,
    mis-scaled arms left out; by kind of kernel, by comparator class and by line, with and
    without the flagged readers and the arms without a two-qubit gate; the pairings stored as
    means only of the same group in three columns of their own. Layout of the census: the
    breakdowns stand in the column line."""
    atoms = OrderedDict()

    def atom_of(r):
        if not (r.label_class in ("real", "public") and r.strong_comparator() and not r.mis_scaled):
            return None
        ident = (r.label_class, r.kernel_kind, r.key[0], r.comp_class, r.not_plain or r.product_circuit)
        if ident not in atoms:
            atoms[ident] = Cells()
        return atoms[ident]

    for r in rows:
        atom = atom_of(r)
        if atom is not None:
            atom.add_row(r, adjusted, facts)
    for r in means_rows:
        atom = atom_of(r)
        if atom is not None:
            atom.add_means_only(r)
    groups = OrderedDict()

    def into(ident, atom):
        if ident not in groups:
            groups[ident] = Cells()
        groups[ident].merge(atom)

    for (label_class, kind, line, comp_class, flagged), atom in atoms.items():
        for k in (ALL, kind):
            into((label_class, k, ALL), atom)
            into((label_class, k, LINE_CLASS_PREFIX + comp_class), atom)
            if not flagged:
                into((label_class, k, LINE_PLAIN), atom)
        into((label_class, kind, line), atom)
    name = BALANCE_V1 if version == "V1" else version
    order_k = [ALL, KIND_HYBRID, KIND_PURE]
    out = []
    for ident in sorted(groups, key=lambda t: (t[0], order_k.index(t[1]) if t[1] in order_k else 9,
                                               not t[2].startswith(ALL), t[2])):
        cells = groups[ident]
        out.append([name] + list(ident) + cells.values() + [cells.means, cells.means_above, cells.means_below])
    return out


MEANS_CLASS_HEADER = ["block", "version", "label_class", "comparator_class", "kernel_kind"] + COUNT_COLS


def means_by_class(rows, block, version):
    """The pairings stored as means only by label class, comparator class and kind of kernel
    (Amendment 6 point 1), in the layout of the census: the comparator class also takes "all" and
    "tuned, matched or best"; label class and kind of kernel take "all" in the total row only."""
    groups = OrderedDict()
    for r in rows:
        classes = [r.comp_class, ALL] + ([GROUP_STRONG] if r.strong_comparator() else [])
        for cc in classes:
            groups.setdefault((r.label_class, cc, r.kernel_kind), []).append(r)
        groups.setdefault((ALL, ALL, ALL), []).append(r)
    out = []
    for ident in sorted(groups, key=lambda t: (t[0] == ALL, t)):
        counts = tally(groups[ident], {})
        out.append([block, version] + list(ident) + [counts[k] for k in COUNT_COLS])
    return out


def selection_by_arm(paired_rows, means_rows, adjusted):
    """lca_selection_by_arm.csv (Amendment 7 point 1): the rows of selecting and weighting arms
    by block, source folder, arm, rule and selection status: rows, distinct cells, the fits
    behind the rows (summed over the rows) and those with a quantum member, the rows ahead and
    behind on the mean and after Holm (Holm of count 1; a pairing stored as means only has no
    test)."""
    groups = OrderedDict()
    for block, rows in ((BLOCK_PAIRED, paired_rows), (BLOCK_MEANS, means_rows)):
        for r in rows:
            if r.sel_status:
                groups.setdefault((block, r.folder(), r.arm, r.sel_rule, r.sel_status), []).append(r)
    out = []
    for ident in sorted(groups):
        rows = groups[ident]
        fits = sum(r.sel_fits for r in rows)
        with_q = sum(r.sel_with_q for r in rows)
        out.append(list(ident) + [
            len(rows), len(set(r.key for r in rows)), fits, with_q,
            "%.4f" % (with_q / float(fits)) if fits else "",
            sum(1 for r in rows if r.delta is not None and r.delta > 0),
            sum(1 for r in rows if r.delta is not None and r.delta < 0),
            sum(1 for r in rows if is_ahead(r, adjusted)),
            sum(1 for r in rows if is_behind(r, adjusted))])
    return out


CLASS_CHANGE_HEADER = ["source_file", "comparator", "class_by_the_name_rule", "class_by_what_it_is",
                       "scope"] + COUNT_COLS + ["rows_whose_class_changes"]


def class_changes(spec, rows, adjusted, scope, mode):
    """lca_class_changes.csv (Amendment 7 point 2), per source file and comparator with an entry
    marked changed. --class-change-rows pair (default): every row of the pair, also the rows
    whose protocol the entry does not name and whose class therefore stays (the comparators of
    the MNIST files outside band A); changed: only the rows whose class changes. The last column
    gives the rows whose class changes in both cases."""
    groups = OrderedDict()
    for r in rows:
        entries = [e for e in spec.class_entries.get((r.source_file, r.comparator), ())
                   if e.get("changed") == "yes"]
        if entries and (mode == "pair" or class_changed(r)):
            ident = (r.source_file, r.comparator, entries[0].get("class_by_the_name_rule"),
                     entries[0].get("class_by_what_it_is"))
            groups.setdefault(ident, []).append(r)
    out = []
    for ident, group in groups.items():
        counts = tally(group, adjusted)
        out.append(list(ident) + [scope] + [counts[k] for k in COUNT_COLS]
                   + [sum(1 for r in group if class_changed(r))])
    return out


OUT_LEAVE_OUT = "lca_recount_leave_out.csv"
LEAVE_OUT_HEADER = ["scope", "rows", "rows_left_out", "contrasts", "families", "cells", "ahead_on_mean",
                    "behind_on_mean", "ahead_after_holm", "behind_after_holm", "cells_ahead_after_holm",
                    "cells_behind_after_holm"]


def leave_out_later_rows(inp, path, stored_rows, paired, lead_keys):
    """--leave-out-later-rows FILE: a sensitivity table, no rule and no other count changes.
    FILE lists pairs of equal rows inside a reader; its first twelve columns are the identity of
    a pair as in lca_repeat_facts.csv (reader, source file, protocol, label, encoder, cell,
    quantum arm, comparator, metric of the later row, then the protocol, arm and comparator of
    the earlier row). The paired block is taken as counted; the later row of every listed pair
    that is counted is left out (a row listed in several pairs once). Count 1 (every reading)
    and count 2 (stored rows and first readings, the reading classes as counted) of V1 are
    given with and without those rows; Holm is taken again inside what remains of each
    family."""
    listed = OrderedDict()  # identity of the later row -> the earlier rows it is listed with
    n_pairs = 0
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        next(reader, None)
        for fields in reader:
            if len(fields) < 12:
                continue
            n_pairs += 1
            listed.setdefault(tuple(fields[:9]), []).append(tuple(fields[9:12]))
    facts = inp.spec.repeat_facts
    n_other_fits = sum(1 for later, earlier_rows in listed.items() for earlier in earlier_rows
                       if facts.get((later, earlier)) == "other fits")

    def identity(r):
        return (r.unit, r.source_file, r.protocol, r.label, r.encoder, r.cell, r.arm, r.comparator, r.metric)

    left = [r for r in paired if identity(r) in listed]
    left_uids = set(r.uid for r in left)
    found = set(identity(r) for r in left)
    first = [r for r in paired if r.reading_class == FIRST]
    table = []
    for scope, rows in ((S_COUNT1, stored_rows + paired), (S_COUNT2, stored_rows + first)):
        for variant, kept in (("with the rows", rows),
                              ("without the rows", [r for r in rows if r.uid not in left_uids])):
            adjusted = holm_in_scope(kept)[0]
            ahead = [r for r in kept if is_ahead(r, adjusted)]
            behind = [r for r in kept if is_behind(r, adjusted)]
            table.append([scope, variant, len(rows) - len(kept), len(kept), len(set(r.family() for r in kept)),
                          len(set(r.key for r in kept)),
                          sum(1 for r in kept if r.delta is not None and r.delta > 0),
                          sum(1 for r in kept if r.delta is not None and r.delta < 0),
                          len(ahead), len(behind), len(set(r.key for r in ahead)),
                          len(set(r.key for r in behind))])
    classes = Counter(r.label_class for r in left)
    info = OrderedDict([
        ("pairs listed", n_pairs),
        ("of these with the entry 'other fits' in " + REPEAT_FACTS, n_other_fits),
        ("distinct later rows listed", len(listed)),
        ("later rows found counted in the paired block (the rows left out)", len(left)),
        ("listed later rows that are not counted or not found", len(listed) - len(found)),
        ("rows left out by label class", ", ".join("%s %d" % (k, classes[k]) for k in LABEL_CLASSES if classes.get(k))
         or "none"),
        ("rows left out that are the first reading of their cell", sum(1 for r in left
                                                                      if r.reading_class == FIRST)),
        ("rows left out on a lead cell of the status table (%d cells)" % len(lead_keys),
         sum(1 for r in left if r.key in lead_keys)),
    ])
    return {"table": table, "info": info}


def paragraph(rows, adjusted, scope, version, facts):
    """Numbers of the paragraph (Amendment 5 point 9) by comparator group, label class and kind
    of kernel, in the layout of the census."""
    atoms = OrderedDict()
    for r in rows:
        ident = (r.comp_class, r.label_class, r.kernel_kind)
        if ident not in atoms:
            atoms[ident] = Cells()
        atoms[ident].add_row(r, adjusted, facts)
    groups = OrderedDict()
    for (comp_class, label_class, kind), atom in atoms.items():
        comparator_groups = [GROUP_ALL]
        if comp_class in (CLASS_UNWEIGHTED, CLASS_UNTUNED):
            comparator_groups.append(GROUP_UNTUNED)
        if comp_class == CLASS_TUNED:
            comparator_groups += [GROUP_TUNED, GROUP_STRONG]
        if comp_class == CLASS_BEST:
            comparator_groups += [GROUP_BEST, GROUP_STRONG]
        label_classes = [ALL, label_class] + ([LABEL_STORED_REAL] if label_class != "planted" else [])
        for g in comparator_groups:
            for lc in label_classes:
                for k in (ALL, kind):
                    if lc == ALL and k != ALL:
                        continue  # the census gives the kinds of kernel inside a label class only
                    if (g, lc, k) not in groups:
                        groups[(g, lc, k)] = Cells()
                    groups[(g, lc, k)].merge(atom)
    order_g = [GROUP_ALL, GROUP_UNTUNED, GROUP_TUNED, GROUP_BEST, GROUP_STRONG]
    order_l = [ALL] + LABEL_CLASSES + [LABEL_STORED_REAL]
    order_k = [ALL, KIND_HYBRID, KIND_PURE]
    out = []
    for ident in sorted(groups, key=lambda t: (order_g.index(t[0]), order_l.index(t[1]) if t[1] in order_l
                                               else 99, order_k.index(t[2]) if t[2] in order_k else 99)):
        out.append([scope, version] + list(ident) + groups[ident].values())
    return out


def paragraph_number(rows, comparator_group, label_class, kind, column):
    """One number of a paragraph table (rows as written by paragraph())."""
    for rec in rows:
        if rec[2] == comparator_group and rec[3] == label_class and rec[4] == kind:
            return rec[PARAGRAPH_HEADER.index(column)]
    return 0


def stored_reference_checks(inp, stored_totals, stored_paragraph):
    """The stored rows with the stored expression against the stored census (its
    census_versions.csv, where the tree holds it) and against the stored paragraph."""
    path = inp.path(STORED_CENSUS_VERSIONS)
    if os.path.isfile(path):
        with open(path, newline="", encoding="utf-8-sig") as fh:
            reference = dict((version_code(r.get("version", "")), r) for r in csv.DictReader(fh))
        differs = []
        for version in VERSIONS:
            for col in COUNT_COLS:
                theirs = to_float(reference.get(version, {}).get(col))
                if theirs is None or int(theirs) != stored_totals[version][col]:
                    differs.append(version + " " + col)
        inp.check("stored rows with the stored expression against the stored census_versions.csv, "
                  "versions V1 to V3r, every column", "equal", "equal" if not differs
                  else "differs: " + ", ".join(differs[:8]))
    else:
        inp.note("stored census_versions.csv not in the tree: the versions of the stored rows were not "
                 "compared with it")

    def number(group, label_class, kind, column):
        return paragraph_number(stored_paragraph, group, label_class, kind, column)

    found = [
        number(GROUP_ALL, ALL, ALL, "ahead_after_holm"),
        number(GROUP_ALL, ALL, ALL, "behind_after_holm"),
        number(GROUP_UNTUNED, ALL, ALL, "ahead_after_holm"),
        number(GROUP_UNTUNED, ALL, ALL, "ahead_after_holm_of_a_mis_scaled_arm"),
        number(GROUP_TUNED, ALL, ALL, "ahead_after_holm"),
        number(GROUP_STRONG, LABEL_STORED_REAL, ALL, "ahead_after_holm"),
        number(GROUP_BEST, ALL, ALL, "ahead_after_holm"),
        number(GROUP_BEST, ALL, ALL, "contrasts"),
        number(GROUP_STRONG, LABEL_STORED_REAL, KIND_PURE, "ahead_after_holm"),
        number(GROUP_STRONG, LABEL_STORED_REAL, KIND_PURE, "contrasts"),
        number(GROUP_STRONG, LABEL_STORED_REAL, KIND_PURE, "behind_after_holm"),
        number(GROUP_STRONG, LABEL_STORED_REAL, KIND_HYBRID, "ahead_after_holm"),
        number(GROUP_STRONG, LABEL_STORED_REAL, KIND_HYBRID, "contrasts"),
        number(GROUP_STRONG, LABEL_STORED_REAL, KIND_HYBRID, "behind_after_holm"),
    ]
    # the 0.019 of the stored paragraph is the largest lead of a hybrid kernel in F1 or AUC
    largest = to_float(str(number(GROUP_STRONG, LABEL_STORED_REAL, KIND_HYBRID, "largest_lead_in_f1_or_auc")))
    found.append("%.3f" % largest if largest is not None else "none")
    inp.check("numbers of the stored paragraph from the stored rows with the stored expression "
              "(462, 351, 343, 43, 119, 40, 0 of 74, 3 of 2,538, 171, 37 of 744, 26, largest hybrid lead "
              "0.019)", ", ".join(str(x) for x in STORED_PARAGRAPH), ", ".join(str(x) for x in found))
    return found


def version_code(text):
    """V1, V2, V3 or V3r from a version name of the stored census or of the complete census."""
    t = text.strip()
    for code in ("V3r", "V1", "V2", "V3"):
        if t.startswith(code):
            return code
    return t


# --------------------------------------------------------------------------------------------
# the recount
# --------------------------------------------------------------------------------------------


def classify(inp, stored, stage1, stage2, stage2b, noise_model, overlap, test_rule, repeat_rule="declared"):
    """Cell keys, reasons for rows that are not counted, order of readings."""
    new = stage1 + stage2 + stage2b
    for uid, r in enumerate(stored + new):
        r.uid = uid
    set_keys(stage1, noise_model)
    set_status(inp, stored, new, overlap, test_rule, repeat_rule)
    set_reading_classes(inp, stored, new)
    return new


def headline(stored, counted, one_sided):
    """Count 1 and count 2 in V1 under one setting of --one-sided (for the table of settings)."""
    set_one_sided(stored + counted, one_sided)
    first = [r for r in counted if r.reading_class == FIRST]
    out = OrderedDict()
    for scope, rows in ((S_COUNT1, stored + counted), (S_COUNT2, stored + first), (S_NEW_ALL, counted),
                        (S_NEW_FIRST, first)):
        out[scope] = tally(rows, holm_in_scope(rows)[0])
    return out


def recount(inp, stored, stage1, stage2, stage2b, args):
    """Statuses, order of readings and every count, under the settings of the run."""
    spec = inp.spec
    new = classify(inp, stored, stage1, stage2, stage2b, args.noise_model, args.overlap, args.test_rule,
                   args.repeat_rule)
    counted = [r for r in new if r.status == COUNTED]
    # Amendment 6 point 1: the headline is the paired block; the means-only pairings are apart
    paired = [r for r in counted if not r.means_only]
    means = [r for r in counted if r.means_only]
    first = [r for r in paired if r.reading_class == FIRST]
    means_first = [r for r in means if r.reading_class == FIRST]
    inp.check("rows without a p that are duplicates of a row that stores their test (Amendment 6 "
              "point 2 names 132 rows of the wide-grid file, reading C, stage 0)", 132, len(inp.turned))
    inp.check("rows of the stored table that would be set aside by that rule", 0, inp.stored_untested_partners)
    inp.check("families that hold rows of both blocks", 0,
              len(set(r.family() for r in paired) & set(r.family() for r in means)))

    # the stored rows with the stored expression: must reproduce the stored census; Amendment 7
    # point 2: the stored version keeps the comparator classes of the rule of the names
    use_classes(stored, True)
    set_one_sided(stored, "stored")
    totals = OrderedDict()
    stored_totals = OrderedDict()
    adj_stored = None
    for version in VERSIONS:
        rows = [r for r in stored if r.in_version(version)]
        adjusted = holm_in_scope(rows)[0]
        stored_totals[version] = tally(rows, adjusted)
        totals[(S_STORED, version)] = stored_totals[version]
        if version == "V1":
            adj_stored = adjusted
            stored_paragraph = paragraph(rows, adjusted, P_STORED, version, spec.facts)
    n_differs = 0
    n_flag_differs = 0
    for r in stored:
        mine, theirs = adj_stored.get(r.uid), r.stored_holm_family
        if (mine is None) != (theirs is None):
            n_differs += 1
        elif mine is not None and abs(mine - theirs) > 1e-9:
            n_differs += 1
        ahead = int(is_ahead(r, adj_stored))
        behind = int(is_behind(r, adj_stored))
        both = int(ahead and (r.holm_stored is None or r.holm_stored < ALPHA))
        if (str(ahead), str(behind), str(both)) != r.stored_flags:
            n_flag_differs += 1
    paragraph_found = stored_reference_checks(inp, stored_totals, stored_paragraph)
    class_change_rows = class_changes(spec, stored, adj_stored, CHANGE_STORED, args.class_change_rows)

    # every other count under the setting of the run, with the classes by what the comparator is
    use_classes(stored + new, False)
    set_one_sided(stored + new, args.one_sided)
    holm_v1 = {}
    paragraph_rows = list(stored_paragraph)
    balance_rows = []
    means_class_rows = []
    for version in VERSIONS:
        scopes = scope_rows_of(stored, counted, version, args.version_readings, args.one_sided,
                               ("amendment 9" if spec.amendment9 else "amendment 7") if spec.amendment7
                               else False)
        for scope, rows in scopes.items():
            adjusted, size = holm_in_scope(rows)
            totals[(scope, version)] = tally(rows, adjusted)
            if version == "V1":
                holm_v1[scope] = (adjusted, size)
            if version != "V3r" and (scope in (S_COUNT1, S_COUNT2, S_MEANS_ALL, S_MEANS_FIRST)
                                     or (scope == S_STORED_NOW[args.one_sided] and version == "V1")):
                # --stored-rows-classes name-rule: a scope of the stored rows alone belongs to
                # the stored version and keeps the classes of the rule of the names
                by_name = scope == S_STORED_NOW[args.one_sided] and args.stored_rows_classes == "name-rule"
                if by_name:
                    use_classes(rows, True)
                paragraph_rows += paragraph(rows, adjusted, scope, version, spec.facts)
                if by_name:
                    use_classes(rows, False)
            if scope == S_COUNT1 and version != "V3r":
                balance_rows += strong_balance(rows, scopes[S_MEANS_ALL], adjusted, version, spec.facts)
            if scope in (S_MEANS_ALL, S_MEANS_FIRST) and version != "V3r":
                means_class_rows += means_by_class(rows, scope, version)
    adj1, size1 = holm_v1[S_COUNT1]
    adj2 = holm_v1[S_COUNT2][0]
    n_holm_moves = sum(1 for r in first if adj2.get(r.uid) != adj1.get(r.uid))
    families_of_class = defaultdict(set)
    for r in paired:
        families_of_class[r.family()].add(r.reading_class)
    n_mixed = sum(1 for v in families_of_class.values() if len(v) > 1)

    # per source file (every file read; count columns over the counted rows, Holm of count 1)
    by_file = OrderedDict()
    for r in stored + new:
        slot = by_file.get(r.source_file)
        if slot is None:
            slot = by_file[r.source_file] = {"rows": [], "stages": set(),
                                             "n": OrderedDict((k, 0) for k in FILE_COLUMNS)}
        slot["stages"].add(r.stage)
        slot["n"]["rows_read"] += 1
        if r.stage == 0 or r.status == COUNTED:
            slot["n"]["counted"] += 1
            slot["rows"].append(r)
            if r.reading_class == FIRST:
                slot["n"]["first_readings"] += 1
            elif r.reading_class == REPEAT:
                slot["n"]["repeat_readings"] += 1
        elif r.status == DUPLICATE:
            slot["n"]["duplicates"] += 1
        elif r.status == POOLED_COPY:
            slot["n"]["pooled_copies"] += 1
        else:
            slot["n"]["set_aside"] += 1
    for slot in by_file.values():
        slot["counts"] = tally(slot["rows"], adj1)
        del slot["rows"]

    # per folder of lca_folder_classes.json (new rows only)
    folders = OrderedDict()
    for name in spec.folders:
        folders[name] = OrderedDict((k, 0) for k in FOLDER_COLUMNS)
    for r in new:
        slot = folders.setdefault(r.folder(), OrderedDict((k, 0) for k in FOLDER_COLUMNS))
        slot["rows_read_now"] += 1
        if r.status == COUNTED:
            slot["rows_added"] += 1
        elif r.status == DUPLICATE:
            slot["duplicates"] += 1
        elif r.status == POOLED_COPY:
            slot["pooled_copies"] += 1
        else:
            slot["set_aside"] += 1

    # what the stored version left out (Amendment 3 point 10): counted new rows of the paired
    # block by commit group, with the subsets of the census; the pairings stored as means only
    # stand beside them
    adj_new_all = holm_v1[S_NEW_ALL][0]
    adj_new_first = holm_v1[S_NEW_FIRST][0]
    controls = ("planted", "permuted", "synthetic")
    subsets = [
        ("all", paired, adj_new_all, lambda r: True),
        ("real labels (clinical, administrative, public)", paired, adj_new_all,
         lambda r: r.label_class in ("real", "public")),
        ("engineered labels", paired, adj_new_all, lambda r: r.label_class == "engineered"),
        ("planted, permuted or synthetic controls", paired, adj_new_all, lambda r: r.label_class in controls),
        ("real labels, tuned, matched or best classical comparator", paired, adj_new_all,
         lambda r: r.label_class in ("real", "public") and r.strong_comparator()),
        ("label class real (clinical or administrative labels)", paired, adj_new_all,
         lambda r: r.label_class == "real"),
        ("label class public", paired, adj_new_all, lambda r: r.label_class == "public"),
        ("label class real, tuned, matched or best classical comparator", paired, adj_new_all,
         lambda r: r.label_class == "real" and r.strong_comparator()),
        ("first readings only", first, adj_new_first, lambda r: True),
        ("beside it, not in the headline: pairings stored as means only", means, {}, lambda r: True),
        ("beside it: pairings stored as means only, label class real", means, {},
         lambda r: r.label_class == "real"),
        ("beside it: pairings stored as means only, on cells that no paired row reads", means_first, {},
         lambda r: True),
    ]
    left_out = []
    for group in GROUP_TEXT:
        for subset, pool, adjusted, keep in subsets:
            rows = [r for r in pool if commit_group(r.commit) == group and keep(r)]
            left_out.append(OrderedDict([
                ("commit_group", group),
                ("subset", subset),
                ("files", len(set(r.source_file for r in rows))),
                ("folders", len(set(r.folder() for r in rows))),
                ("counts", tally(rows, adjusted)),
                ("cells_ahead_after_holm", len(set(r.key for r in rows if is_ahead(r, adjusted)))),
                ("cells_behind_after_holm", len(set(r.key for r in rows if is_behind(r, adjusted)))),
            ]))
    n_no_group = sum(1 for r in paired if commit_group(r.commit) not in GROUP_TEXT)

    # leads of count 1 (stored rows included), by cell, and the tables of Amendments 5 and 6;
    # the tables are written for the paired block (--status-rows all: with the means-only rows)
    stored_complete = [r for r in stored if not r.sel_out]  # Amendment 7 point 1
    table = stored_complete + (paired if args.status_rows == "paired" else counted)
    selection_rows = selection_by_arm(stored_complete + paired, means, adj1)
    class_change_rows += class_changes(spec, stored_complete + paired + means, adj1, CHANGE_COMPLETE,
                                       args.class_change_rows)
    leads = []
    new_leads = []
    new_intervals = []
    cells = OrderedDict()
    for r in table:
        if is_ahead(r, adj1):
            record = lead_record(r, adj1.get(r.uid), size1.get(r.family(), 0))
            leads.append(record)
            cells[record["cell_key"]] = cells.get(record["cell_key"], 0) + 1
            if r.stage > 0:
                new_leads.append(record)
        if r.stage > 0 and r.p is None and not r.means_only and r.delta is not None and r.delta > 0 \
                and r.lo is not None and r.lo > 0:
            new_intervals.append(lead_record(r, None, size1.get(r.family(), 0)))
    status, mains = lead_status(inp, table, adj1, size1)
    related = add_related(inp, stored_complete + paired, status, mains, adj1, size1, args.untested_standing)
    settings = lead_settings(status)
    means_version_rows = [[scope, VERSION_NAMES[version]] + [totals[(scope, version)][k] for k in COUNT_COLS]
                          for scope in (S_MEANS_ALL, S_MEANS_FIRST) for version in VERSIONS]
    lead_keys = set(tuple(s["cell_key"].split(KEY_SEPARATOR)) for s in status)
    n_lead_rows_without_fact = sum(
        1 for r in table if r.key in lead_keys and is_ahead(r, adj1)
        and (r.source_file, r.arm, r.comparator) not in spec.facts)
    used_facts = set((r.source_file, r.arm, r.comparator) for r in table
                     if r.key in lead_keys and is_ahead(r, adj1))
    leave_out = None
    if getattr(args, "leave_out_later_rows", None):  # a sensitivity table; nothing else changes
        leave_out = leave_out_later_rows(inp, args.leave_out_later_rows, stored_complete, paired, lead_keys)

    return {
        "leave_out": leave_out,
        "totals": totals,
        "by_file": by_file,
        "folders": folders,
        "left_out": left_out,
        "leads": leads,
        "new_leads": new_leads,
        "new_intervals": new_intervals,
        "cells": cells,
        "status": status,
        "related": related,
        "candidates": [x for x in status if x["standing_against_it"] == "ahead"],
        "settings": settings,
        "balance": balance_rows,
        "paragraph": paragraph_rows,
        "paragraph_stored": paragraph_found,
        "means_versions": means_version_rows,
        "means_classes": means_class_rows,
        "selection": selection_rows,
        "class_changes": class_change_rows,
        "selection_summary": selection_summary(stored, new, inp) if spec.amendment7 else None,
        "pooled": pooled_table(spec, new),
        "class_other": class_other_reading(stored_complete + paired + means, adj1),
        "stages": status_table(stage1, stage2, stage2b),
        "inp": inp,
        "blocks": block_table(stored, new),
        "n_stored": len(stored),
        "n_both_marks": sum(1 for r in new if r.also_duplicate),
        "n_first": len(first),
        "n_repeat": len(paired) - len(first),
        "n_first_means": len(means_first),
        "n_stored_holm_differs": n_differs,
        "n_stored_flags_differ": n_flag_differs,
        "n_holm_moves": n_holm_moves,
        "n_mixed_families": n_mixed,
        "n_no_group": n_no_group,
        "n_one_sided_against": sum(1 for r in table if r.p_against is not None),
        "n_one_sided_against_p1": sum(1 for r in table if r.p_against is not None and r.p_against >= 1.0),
        "n_lead_rows_without_fact": n_lead_rows_without_fact,
        "n_facts_unused": len(set(spec.facts) - used_facts),
        "stored_files": set(r.source_file for r in stored),
        "flags": OrderedDict([
            ("means_only", sum(1 for r in counted if r.means_only)),
            ("not_plain_kernel_svm", sum(1 for r in counted if r.not_plain)),
            ("product_circuit", sum(1 for r in counted if r.product_circuit)),
            ("mis_scaled_kernel", sum(1 for r in table if r.mis_scaled)),
            ("mixed_weight", sum(1 for r in table if r.mixed_weight)),
            ("earlier_files_experiment", sum(1 for r in table if r.earlier_files)),
            ("mixed_files_row", sum(1 for r in table if r.mixed_files)),
        ]),
        "label_classes": Counter(r.label_class for r in table),
    }


# --------------------------------------------------------------------------------------------
# outputs
# --------------------------------------------------------------------------------------------


def write_csv(path, header, records):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        for rec in records:
            writer.writerow(rec)


def write_outputs(result, spec, out):
    os.makedirs(out, exist_ok=True)
    write_csv(os.path.join(out, "lca_recount_totals.csv"), ["scope", "version"] + COUNT_COLS,
              [[scope, VERSION_NAMES[version]] + [c[k] for k in COUNT_COLS]
               for (scope, version), c in result["totals"].items()])
    stage_names = ("stored", "stage 1", "stage 2", "stage 2b", "later reader lists")
    write_csv(os.path.join(out, "lca_recount_by_file.csv"),
              ["source_file", "census_stage", "commit_group"] + FILE_COLUMNS + COUNT_COLS,
              [[rel, " and ".join(stage_names[s] if s < 4 else LATER_STAGE_LABELS.get(s, stage_names[4])
                                  for s in sorted(slot["stages"])),
                commit_group(spec.first_commit.get(rel))]
               + [slot["n"][k] for k in FILE_COLUMNS] + [slot["counts"][k] for k in COUNT_COLS]
               for rel, slot in result["by_file"].items()])
    write_csv(os.path.join(out, "lca_recount_folders.csv"), ["folder", "class"] + FOLDER_COLUMNS,
              [[name, spec.folders.get(name, {}).get("class", "")] + [slot[k] for k in FOLDER_COLUMNS]
               for name, slot in result["folders"].items()])
    write_csv(os.path.join(out, "lca_recount_left_out.csv"),
              ["commit_group", "subset", "files", "folders"] + COUNT_COLS
              + ["cells_ahead_after_holm", "cells_behind_after_holm"],
              [[GROUP_TEXT[rec["commit_group"]], rec["subset"], rec["files"], rec["folders"]]
               + [rec["counts"][k] for k in COUNT_COLS]
               + [rec["cells_ahead_after_holm"], rec["cells_behind_after_holm"]]
               for rec in result["left_out"]])
    write_csv(os.path.join(out, "lca_recount_leads.csv"), LEAD_COLUMNS,
              [[rec[k] for k in LEAD_COLUMNS] for rec in result["leads"]])
    write_csv(os.path.join(out, "lca_recount_leads_by_cell.csv"), ["cell_key", "rows_ahead_after_holm"],
              [[key, n] for key, n in result["cells"].items()])
    write_csv(os.path.join(out, "lca_recount_new_leads.csv"), NEW_LEAD_COLUMNS,
              [[rec[k] for k in NEW_LEAD_COLUMNS] for rec in result["new_leads"]])
    write_csv(os.path.join(out, "lca_recount_new_interval_above_0.csv"), NEW_LEAD_COLUMNS,
              [[rec[k] for k in NEW_LEAD_COLUMNS] for rec in result["new_intervals"]])
    status = result["status"]
    status_columns = list(status[0].keys()) if status else ["cell_key"]
    write_csv(os.path.join(out, OUT_STATUS), status_columns, [[s[k] for k in status_columns] for s in status])
    settings = result["settings"]
    settings_columns = list(settings[0].keys()) if settings else list(SETTING_KEYS)
    write_csv(os.path.join(out, OUT_SETTINGS), settings_columns,
              [[s[k] for k in settings_columns] for s in settings])
    write_csv(os.path.join(out, OUT_BALANCE), BALANCE_HEADER, result["balance"])
    write_csv(os.path.join(out, OUT_PARAGRAPH), PARAGRAPH_HEADER, result["paragraph"])
    related = result["related"]
    related_columns = list(related[0].keys()) if related else ["lead_cell_key"]
    write_csv(os.path.join(out, OUT_RELATED), related_columns, [[x[k] for k in related_columns] for x in related])
    write_csv(os.path.join(out, OUT_CANDIDATES), status_columns,
              [[x[k] for k in status_columns] for x in result["candidates"]])
    write_csv(os.path.join(out, OUT_MEANS_VERSIONS), ["block", "version"] + COUNT_COLS, result["means_versions"])
    write_csv(os.path.join(out, OUT_MEANS_CLASSES), MEANS_CLASS_HEADER, result["means_classes"])
    for name in (OUT_SELECTION, OUT_CLASS_CHANGES):  # a table of an earlier run must not stay behind
        if os.path.isfile(os.path.join(out, name)):
            os.remove(os.path.join(out, name))
    if spec.amendment7:
        write_csv(os.path.join(out, OUT_SELECTION), SELECTION_HEADER, result["selection"])
        write_csv(os.path.join(out, OUT_CLASS_CHANGES), CLASS_CHANGE_HEADER, result["class_changes"])
    for name in (OUT_CLASS_OTHER, OUT_REPEAT_MOVES, OUT_POOLED, OUT_LEAVE_OUT):
        if os.path.isfile(os.path.join(out, name)):
            os.remove(os.path.join(out, name))
    if result.get("leave_out"):
        write_csv(os.path.join(out, OUT_LEAVE_OUT), LEAVE_OUT_HEADER, result["leave_out"]["table"])
    if spec.amendment9:
        write_csv(os.path.join(out, OUT_CLASS_OTHER), CLASS_OTHER_HEADER, result["class_other"])
        write_csv(os.path.join(out, OUT_REPEAT_MOVES), REPEAT_HEADER, repeat_changes(result["inp"]))
        write_csv(os.path.join(out, OUT_POOLED), POOLED_HEADER, result["pooled"])


ALTERNATIVE_SCOPES = [S_COUNT1, S_COUNT2, S_NEW_ALL, S_NEW_FIRST]


def write_alternatives(alternatives, out):
    """alternatives: list of (switch, setting, used in this run, totals of V1)."""
    records = []
    for switch, setting, used, totals in alternatives:
        for scope in ALTERNATIVE_SCOPES:
            records.append([switch, setting, int(used), scope] + [totals[scope][k] for k in COUNT_COLS])
    write_csv(os.path.join(out, "lca_recount_alternatives.csv"),
              ["switch", "setting", "used_in_this_run", "scope"] + COUNT_COLS, records)


def print_checks(inp):
    bad = [c for c in inp.checks if not c[3]]
    print("Structural checks: %d made, %d not as expected" % (len(inp.checks), len(bad)))
    for name, expected, found, ok in bad:
        print("  MISMATCH " + name + ": expected " + str(expected) + ", found " + str(found))
    for text in inp.notes:
        print("  NOTE " + text)
    return len(bad)


def print_stages(stages):
    print("Rows by stage (rows read: counted, duplicates, pooled copies, set aside)")
    total = Counter()
    for name, c in stages.items():
        print("  %s: %d read: %d, %d, %d, %d" % (name, c["rows_read"], c["counted"], c["duplicates"],
                                                 c["pooled_copies"], c["set_aside"]))
        for k, v in c.items():
            total[k] += v
    print("  all new rows: %d read: %d, %d, %d, %d" % (total["rows_read"], total["counted"],
                                                      total["duplicates"], total["pooled_copies"],
                                                      total["set_aside"]))
    early = Counter()
    for name in ("stage 1", "stage 2"):
        for k, v in stages[name].items():
            early[k] += v
    print("  rows of stages 1 and 2 not counted: %d"
          % (early["duplicates"] + early["pooled_copies"] + early["set_aside"]))


def print_report(result, args):
    print("lca_recount.py, settings: --one-sided %s --overlap %s --noise-model %s --best-sets %s "
          "--version-readings %s --test-rule %s --float %s --pair-order %s --status-rows %s "
          "--selection-arm %s --stored-rows-classes %s --class-change-rows %s --finding-rbf-role %s "
          "--repeat-rule %s --weighting-flag %s"
          % (args.one_sided, args.overlap, args.noise_model, args.best_sets, args.version_readings,
             args.test_rule, args.float_mode, args.pair_order, args.status_rows, args.selection_arm,
             args.stored_rows_classes, args.class_change_rows, args.finding_rbf_role, args.repeat_rule,
             args.weighting_flag))
    print("")
    print("Totals (scope, version: contrasts, families, ahead_on_mean, behind_on_mean, ahead_after_holm, "
          "behind_after_holm)")
    for (scope, version), c in result["totals"].items():
        print("  %s, %s: %d, %d, %d, %d, %d, %d" % (scope, version, c["contrasts"], c["families"],
                                                    c["ahead_on_mean"], c["behind_on_mean"],
                                                    c["ahead_after_holm"], c["behind_after_holm"]))
    print("")
    print_stages(result["stages"])
    print_blocks(result["blocks"])
    if result["selection_summary"]:
        print_selection(result["selection_summary"])
        print("Rows of %s: %d; rows of %s: %d; rows of %s: %d"
              % (OUT_SELECTION, len(result["selection"]), OUT_CLASS_CHANGES, len(result["class_changes"]),
                 OUT_CLASS_OTHER, len(result["class_other"])))
    print_repeat_moves(result["inp"])
    print_pooled(result["pooled"])
    if result.get("leave_out"):
        print("Sensitivity (--leave-out-later-rows): count 1 and count 2 of V1 with and without the later "
              "rows of the listed pairs")
        print("  " + ", ".join(LEAVE_OUT_HEADER))
        for rec in result["leave_out"]["table"]:
            print("  " + ", ".join(str(x) for x in rec))
        for name, value in result["leave_out"]["info"].items():
            print("  %s: %s" % (name, value))
    print("Paired block: first readings %d, repeat readings %d; means-only pairings on cells that no "
          "paired row reads: %d" % (result["n_first"], result["n_repeat"], result["n_first_means"]))
    print("Rows that are a declared pooled copy and also equal a row of a declared source: %d"
          % result["n_both_marks"])
    print("Rows of count 1 whose stored one-sided p tests against the observed difference, no p of the "
          "other direction in the table: %d, of them with a stored p of 1: %d"
          % (result["n_one_sided_against"], result["n_one_sided_against_p1"]))
    print("Flags (rows of count 1): " + ", ".join("%s %d" % kv for kv in result["flags"].items()))
    print("Label classes (rows of count 1): "
          + ", ".join("%s %d" % (k, result["label_classes"].get(k, 0)) for k in LABEL_CLASSES))
    print("")
    print("Left out by the stored version (commit group, subset: files, folders, contrasts, families, "
          "ahead_on_mean, behind_on_mean, ahead_after_holm, behind_after_holm, cells ahead, cells behind)")
    for rec in result["left_out"]:
        if rec["subset"] not in ("all", "first readings only",
                                 "beside it, not in the headline: pairings stored as means only"):
            continue
        c = rec["counts"]
        print("  %s, %s: %d, %d, %d, %d, %d, %d, %d, %d, %d, %d"
              % (rec["commit_group"], rec["subset"], rec["files"], rec["folders"], c["contrasts"],
                 c["families"], c["ahead_on_mean"], c["behind_on_mean"], c["ahead_after_holm"],
                 c["behind_after_holm"], rec["cells_ahead_after_holm"], rec["cells_behind_after_holm"]))
    if result["n_no_group"]:
        print("  counted new rows whose file has no first commit time: %d" % result["n_no_group"])
    print("")
    print("Leads of count 1 (rows ahead after Holm, stored rows included): %d rows in %d cells; "
          "new rows among them: %d" % (len(result["leads"]), len(result["cells"]),
                                       len(result["new_leads"])))
    status = result["status"]
    print("Status table of the leads: %d cells, %d rows ahead; rows ahead without an entry in the pair "
          "facts: %d; pair facts that no row ahead of the table uses: %d"
          % (len(status), sum(s["rows_ahead"] for s in status), result["n_lead_rows_without_fact"],
             result["n_facts_unused"]))
    by_class = Counter((s["label_class"], s["reading_status"]) for s in status)
    for label_class in LABEL_CLASSES:
        parts = ["%s %d" % (name, by_class[(label_class, name)]) for name in READING_STATUSES
                 if by_class[(label_class, name)]]
        if parts:
            print("  %s: %d cells: %s" % (label_class, sum(1 for s in status if s["label_class"] == label_class),
                                         ", ".join(parts)))
    print("  like for like: " + ", ".join("%s %d" % kv for kv in sorted(
        Counter(s["like_for_like"] for s in status).items())))
    print("  level: " + ", ".join("%s %d" % kv for kv in sorted(Counter(s["level"] for s in status).items())))
    print("  standing against the strongest comparator of the table: " + ", ".join("%s %d" % kv for kv in sorted(
        Counter(s["standing_against_it"] for s in status).items())))
    related = result["related"]
    print("Related readings of the lead cells under the looser key: %d rows (%d used for the status); "
          "by relation to the main row: %s"
          % (len(related), sum(1 for x in related if x["used_for_status"]),
             ", ".join("%s %d" % kv for kv in sorted(Counter(x["relation_to_the_main_row"]
                                                             for x in related).items()))))
    for name, cells in (("the cells of the status table", status), ("the candidates (cells ahead of the "
                                                                    "strongest comparator)",
                                                                    result["candidates"])):
        counts = Counter((x["label_class"], x["replication_status"]) for x in cells)
        print("Replication status of %s: %d cells" % (name, len(cells)))
        for label_class in LABEL_CLASSES:
            parts = ["%s %d" % (st, counts[(label_class, st)]) for st in REPLICATION_STATUSES
                     if counts[(label_class, st)]]
            if parts:
                print("  %s: %s" % (label_class, ", ".join(parts)))
    print("Settings: %d; rows of the mirror image: %d; rows of the paragraph table: %d"
          % (len(result["settings"]), len(result["balance"]), len(result["paragraph"])))
    print("Stored paragraph from the stored rows with the stored expression: "
          + ", ".join(str(x) for x in result["paragraph_stored"]))
    print("Stored rows: recomputed Holm values that differ from the stored p_holm_family by more "
          "than 1e-9: %d; rows whose three stored flags after Holm differ from the recount: %d"
          % (result["n_stored_holm_differs"], result["n_stored_flags_differ"]))
    print("Families of count 1 that hold both first and repeat readings: %d; first readings whose "
          "Holm value differs between count 1 and count 2: %d"
          % (result["n_mixed_families"], result["n_holm_moves"]))


# --------------------------------------------------------------------------------------------
# optional comparison with the files of the census
# --------------------------------------------------------------------------------------------

CENSUS_VERSIONS = "lca_census_versions.csv"
CENSUS_SOURCES = "lca_sources.csv"
CENSUS_FOLDERS = "lca_folders.csv"
CENSUS_LEFT_OUT = "lca_left_out.csv"
CENSUS_LEADS = "lca_leads.csv"
CENSUS_LEADS_BY_CELL = "lca_leads_by_cell.csv"
CENSUS_FILES = [CENSUS_VERSIONS, CENSUS_SOURCES, CENSUS_FOLDERS, CENSUS_LEFT_OUT, CENSUS_LEADS,
                CENSUS_LEADS_BY_CELL, OUT_MEANS_VERSIONS, OUT_MEANS_CLASSES, OUT_STATUS, OUT_RELATED,
                OUT_CANDIDATES, OUT_SETTINGS, OUT_BALANCE, OUT_PARAGRAPH]
FILES_2B = (OUT_STATUS, OUT_RELATED, OUT_CANDIDATES, OUT_SETTINGS, OUT_BALANCE, OUT_PARAGRAPH,
            OUT_SELECTION, OUT_CLASS_CHANGES, OUT_REPEAT_MOVES, OUT_CLASS_OTHER)
# Amendment 7: columns of the status table and the two tables of the amendment
SELECTION_STATUS_COLUMNS = ["selection_status", "selection_rule_kind", "selection_fits",
                            "selection_fits_with_a_quantum_member", "selection_flag"]
SELECTION_KEYS = SELECTION_HEADER[:5]
SELECTION_COMPARED = SELECTION_HEADER[5:]
CLASS_CHANGE_KEYS = ["source_file", "comparator", "scope"]
CLASS_CHANGE_COMPARED = ["class_by_the_name_rule", "class_by_what_it_is"] + COUNT_COLS
RELATED_KEYS = ["lead_cell_key", "source_file", "protocol", "cell", "quantum_arm", "comparator", "n_seeds"]
RELATED_COMPARED = ["data_unit", "relation_to_the_main_row", "standing", "used_for_status", "family_size",
                    "without_a_test", "same_cell_key", "reading_kind", "delta_quantum_minus_comparator",
                    "p_holm", "readme_presents_as", "lead_data_unit"]
STATUS_COMPARED = [
    "label_class", "line", "data_or_label", "encoder", "cell", "metric", "kernel_kind", "quantum_arm",
    "comparator", "comparator_class", "source_file", "protocol", "not_plain_kernel_svm", "level",
    "regime", "in_V2", "in_V3", "readings", "readings_ahead_after_holm", "readings_behind_after_holm",
    "readings_mean_above_zero", "readings_mean_below_zero", "readings_without_a_test",
    "independent_readings_ahead", "reading_status", "second_reading_on", "family_size", "seeds_main",
    "smallest_reachable_holm_p", "p_holm_main", "strong_comparators_in_table", "strong_rows_in_table",
    "strong_rows_ahead", "strong_rows_behind", "strongest_comparator_in_table", "difference_against_it",
    "standing_against_it", "best_set_rows", "best_set_rows_ahead", "best_set_rows_behind", "rows_ahead",
    "lead_main", "lead_smallest", "lead_largest", "interval_lo", "interval_hi", "like_for_like",
    "readme_status", "replication_status", "related_readings", "related_readings_used",
    "related_on_new_data", "related_on_the_same_data", "related_on_new_data_ahead",
    "related_on_new_data_tie", "related_on_new_data_without_a_test", "related_on_new_data_behind",
    "related_on_the_same_data_ahead", "related_presented_as_replication_by_the_readme", "main_data_unit",
]
GROUP_COMPARED = GROUP_COUNTS + GROUP_LEADS


def read_plain(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def as_count(text):
    """Integer of a count field of the census, or the raw text where it is none."""
    if text is None:
        return "missing"
    t = text.strip()
    if t == "":
        return "missing"
    try:
        v = float(t)
    except ValueError:
        return t
    if v == int(v):
        return int(v)
    return v


def same_number(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-9
    return a == b


def same_value(a, b):
    """Two fields of a table: equal text, equal numbers to 1e-9, or the same yes or no."""
    sa, sb = str(a).strip(), str(b).strip()
    if sa == sb:
        return True
    fa, fb = to_float(sa), to_float(sb)
    if fa is not None and fb is not None:
        return abs(fa - fb) <= 1e-9
    la, lb = sa.lower(), sb.lower()
    yes, no = ("yes", "true", "1", "1.0"), ("no", "false", "0", "0.0")
    return (la in yes and lb in yes) or (la in no and lb in no) or la == lb


def rounded(text, digits):
    v = to_float(text)
    if v is None:
        return ""
    v = round(v, digits)
    if v == 0:
        v = 0.0
    return ("%." + str(digits) + "f") % v


def unmatched(a, b):
    return sum((a - b).values()), sum((b - a).values())


def key_text(value, column):
    """A key field for matching: version names by their code, any spelling of "all" as all in the
    grouping columns; every other field as it is written."""
    t = str(value if value is not None else "").strip()
    if column == "version":
        return version_code(t)
    if column == "scope":
        return t[:-len(" (as stored)")] if t.endswith(" (as stored)") else t
    low = t.lower()
    if column in ("label_class", "kernel_kind", "comparator_class") and (low == "" or low == "all"):
        return ALL
    return t


def compare_keyed(rows, details, name, mine, theirs, key_columns, columns):
    """Rows of two tables matched on their key columns; the columns named are compared. A row
    whose compared columns are all empty or zero needs no counterpart."""
    prefix = name + " | "

    def is_empty(r):
        return all(str(r.get(c, "")).strip() in ("", "0", "0.0") for c in columns)

    mine_by, theirs_by = OrderedDict(), OrderedDict()
    for table, target in ((mine, mine_by), (theirs, theirs_by)):
        for r in table:
            target.setdefault(tuple(key_text(r.get(k), k) for k in key_columns), r)
    only_mine = [k for k in mine_by if k not in theirs_by and not is_empty(mine_by[k])]
    only_theirs = [k for k in theirs_by if k not in mine_by and not is_empty(theirs_by[k])]
    matched = [k for k in mine_by if k in theirs_by]
    rows.append(("count", prefix + "rows with a count (distinct keys " + ", ".join(key_columns) + ")",
                 len(matched) + len(only_mine), len(matched) + len(only_theirs),
                 int(len(only_mine) == len(only_theirs))))
    rows.append(("count", prefix + "keys of one table that the other lacks", len(only_mine), len(only_theirs),
                 int(not only_mine and not only_theirs)))
    for key in only_mine[:3]:
        details.append(name + ": key of the recount that the census lacks: " + " | ".join(key))
    for key in only_theirs[:3]:
        details.append(name + ": key of the census that the recount lacks: " + " | ".join(key))
    their_columns = set(theirs[0].keys()) if theirs else set()
    my_columns = set(mine[0].keys()) if mine else set()
    for col in columns:
        if col not in my_columns or (theirs and col not in their_columns):
            rows.append(("naming", prefix + "column " + col + " present in both tables",
                         "yes" if col in my_columns else "no", "yes" if col in their_columns else "no", 0))
            continue
        differing = 0
        for key in matched:
            r, other = mine_by[key], theirs_by[key]
            agree = same_value(r.get(col, ""), other.get(col, ""))
            if not agree:
                differing += 1
            rows.append(("count", prefix + " | ".join(key) + " | " + col, r.get(col, ""), other.get(col, ""),
                         int(agree)))
        if differing:
            details.append(name + ": column " + col + " differs in " + str(differing) + " matched rows")


def compare(result, spec, directory):
    """Two lists of rows (kind, item, recount, census, agree), kind count or naming: the items of
    the totals, files, folders, left-out rows and leads, and the items of the four tables of
    Amendment 5."""
    rows = []
    rows_2b = []
    absent = []
    details = []

    def add(kind, item, mine, other):
        rows.append((kind, item, mine, other, int(same_number(mine, other))))

    # totals
    path = os.path.join(directory, CENSUS_VERSIONS)
    if os.path.isfile(path):
        theirs = {}
        for r in read_plain(path):
            theirs[(r.get("scope"), version_code(r.get("version", "")))] = r
        skipped = 0
        for (scope, version), counts in result["totals"].items():
            other_row = theirs.get((scope, version))
            if other_row is None and not (scope in SCOPES and version == "V1"):
                skipped += 1
                continue
            for col in COUNT_COLS:
                other = as_count(other_row.get(col)) if other_row is not None else "missing"
                add("count", "totals: lca_recount_totals.csv against " + CENSUS_VERSIONS + " | scope: "
                    + scope + " | version " + version + " | " + col, counts[col], other)
        if skipped:
            details.append("totals: %d scope and version pairs of the recount have no row of that name in %s "
                           "and were not compared" % (skipped, CENSUS_VERSIONS))
        unknown = sorted(set(k[0] for k in theirs if k[0] not in set(s for s, v in result["totals"])))
        for scope in unknown[:6]:
            details.append("totals: scope of the census that the recount does not write: " + str(scope))
    else:
        absent.append(CENSUS_VERSIONS)

    # per source file
    path = os.path.join(directory, CENSUS_SOURCES)
    if os.path.isfile(path):
        their_rows = read_plain(path)
        columns = [c for c in FILE_COLUMNS if c != "set_aside" or (their_rows and c in their_rows[0])]
        theirs = OrderedDict()
        for r in their_rows:
            slot = theirs.setdefault(r.get("source_file", ""), dict((c, 0) for c in columns))
            for col in columns:
                v = as_count(r.get(col))
                if v == "missing":
                    v = 0
                if isinstance(slot[col], (int, float)) and isinstance(v, (int, float)):
                    slot[col] += v
                else:
                    slot[col] = v
        zero = dict((c, 0) for c in FILE_COLUMNS)
        keys = list(result["by_file"].keys()) + [k for k in theirs if k not in result["by_file"]]
        stored_mine, stored_other = [0, 0], [0, 0]
        for rel in keys:
            mine = result["by_file"][rel]["n"] if rel in result["by_file"] else zero
            other = theirs.get(rel, zero)
            stored_file = rel in result["stored_files"]
            for col in columns:
                if stored_file and col in ("first_readings", "repeat_readings"):
                    # the text does not say whether the rows of the stored table are called first
                    # readings: compared once for the stored files together, as naming
                    k = 0 if col == "first_readings" else 1
                    stored_mine[k] += mine[col]
                    stored_other[k] += other[col] if isinstance(other[col], (int, float)) else 0
                    continue
                add("count", "by file: lca_recount_by_file.csv against " + CENSUS_SOURCES
                    + " | scope: rows of source file " + rel + " | " + col, mine[col], other[col])
        add("naming", "by file: lca_recount_by_file.csv against " + CENSUS_SOURCES + " | scope: the files of "
            "the stored table together | first_readings and repeat_readings written for stored rows",
            "%d and %d" % tuple(stored_mine), "%d and %d" % tuple(stored_other))
    else:
        absent.append(CENSUS_SOURCES)

    # per folder
    path = os.path.join(directory, CENSUS_FOLDERS)
    if os.path.isfile(path):
        their_rows = read_plain(path)
        theirs = OrderedDict((r.get("folder", ""), r) for r in their_rows)
        columns = [c for c in FOLDER_COLUMNS if c != "set_aside" or (their_rows and c in their_rows[0])]
        keys = list(result["folders"].keys()) + [k for k in theirs if k not in result["folders"]]
        for name in keys:
            mine = result["folders"].get(name)
            other = theirs.get(name)
            prefix = ("folders: lca_recount_folders.csv against " + CENSUS_FOLDERS
                      + " | scope: new rows of folder " + name)
            add("count", prefix + " | class",
                spec.folders.get(name, {}).get("class", "missing") if mine is not None else "missing",
                other.get("class", "missing").strip() if other is not None else "missing")
            for col in columns:
                v = as_count(other.get(col)) if other is not None else 0
                add("count", prefix + " | " + col, mine[col] if mine is not None else 0,
                    0 if v == "missing" else v)
    else:
        absent.append(CENSUS_FOLDERS)

    # what the stored version left out
    path = os.path.join(directory, CENSUS_LEFT_OUT)
    if os.path.isfile(path):
        theirs = {}
        for r in read_plain(path):
            theirs[((r.get("commit_group") or "").strip()[:1], (r.get("subset") or "").strip())] = r
        for rec in result["left_out"]:
            other = theirs.get((rec["commit_group"], rec["subset"]))
            prefix = ("left out: lca_recount_left_out.csv against " + CENSUS_LEFT_OUT
                      + " | scope: counted new rows of commit group " + rec["commit_group"]
                      + ", subset " + rec["subset"])
            values = [("files", rec["files"]), ("folders", rec["folders"])]
            values += [(k, rec["counts"][k]) for k in COUNT_COLS]
            values += [("cells_ahead_after_holm", rec["cells_ahead_after_holm"]),
                       ("cells_behind_after_holm", rec["cells_behind_after_holm"])]
            for col, mine in values:
                if other is None:
                    # a group without rows may have no row in the census file
                    add("count", prefix + " | " + col, mine, 0 if rec["counts"]["contrasts"] == 0 else "missing")
                else:
                    add("count", prefix + " | " + col, mine, as_count(other.get(col)))
    else:
        absent.append(CENSUS_LEFT_OUT)

    # leads of count 1
    path = os.path.join(directory, CENSUS_LEADS)
    if os.path.isfile(path):
        other_rows = read_plain(path)
        stored_files = result["stored_files"]

        def multisets(records, delta_col, holm_col):
            count_keys, full_keys, value_keys, classes = Counter(), Counter(), Counter(), Counter()
            for r in records:
                rel = r.get("source_file", "")
                reading_class = r.get("reading_class", "")
                if rel in stored_files:
                    classes[reading_class] += 1
                    reading_class = STORED_CLASS  # the label of stored rows is naming, see below
                delta, holm_value = rounded(r.get(delta_col, ""), 12), rounded(r.get(holm_col, ""), 9)
                base = (rel, r.get("data_or_label", ""), r.get("encoder", ""), r.get("cell", ""),
                        r.get("metric", ""), reading_class, delta, holm_value)
                count_keys[base] += 1
                full_keys[base + (r.get("cell_key", ""), r.get("protocol", "") or "",
                                  r.get("quantum_arm", ""), r.get("comparator", ""))] += 1
                value_keys[(rel, reading_class, delta, holm_value)] += 1
            return count_keys, full_keys, value_keys, classes

        m_count, m_full, m_value, m_classes = multisets(result["leads"], "delta", "p_holm")
        o_count, o_full, o_value, o_classes = multisets(other_rows, "delta_quantum_minus_comparator",
                                                        "p_holm_v")
        prefix = ("leads: lca_recount_leads.csv against " + CENSUS_LEADS
                  + " | scope: count 1, rows ahead after Holm, stored rows included")
        add("count", prefix + " | number of rows", len(result["leads"]), len(other_rows))
        a, b = unmatched(m_count, o_count)
        rows.append(("count", prefix + " | rows of one list without a partner in the other, key "
                     "(source_file, data_or_label, encoder, cell, metric, reading_class, delta to 12 "
                     "decimals, Holm p to 9 decimals; reading_class of stored rows not compared)",
                     a, b, int(a == 0 and b == 0)))
        if a or b:  # where the rows without a partner sit, for the printed report
            mine_only, other_only = Counter(), Counter()
            for key, n in (m_count - o_count).items():
                mine_only[key[0]] += n
            for key, n in (o_count - m_count).items():
                other_only[key[0]] += n
            for rel in sorted(set(mine_only) | set(other_only)):
                details.append("leads without a partner in " + rel + ": recount "
                               + str(mine_only.get(rel, 0)) + ", census " + str(other_only.get(rel, 0)))
        a, b = unmatched(m_value, o_value)
        rows.append(("naming", prefix + " | rows of one list without a partner in the other, values "
                     "only (source_file, reading_class, delta, Holm p): if this agrees and the key "
                     "above does not, only the written label, encoder, cell or metric differs",
                     a, b, int(a == 0 and b == 0)))
        a, b = unmatched(m_full, o_full)
        rows.append(("naming", prefix + " | rows of one list without a partner in the other, full key "
                     "(adds cell_key, protocol, quantum_arm, comparator)", a, b, int(a == 0 and b == 0)))
        mine_label = "; ".join(sorted(m_classes)) or "none"
        other_label = "; ".join(sorted(o_classes)) or "none"
        rows.append(("naming", prefix + " | reading_class written for rows of the stored table",
                     mine_label, other_label, int(mine_label == other_label)))
    else:
        absent.append(CENSUS_LEADS)

    # leads by cell
    path = os.path.join(directory, CENSUS_LEADS_BY_CELL)
    if os.path.isfile(path):
        theirs = OrderedDict()
        for r in read_plain(path):
            v = as_count(r.get("rows_ahead_after_holm"))
            theirs[r.get("cell_key", "")] = theirs.get(r.get("cell_key", ""), 0) + (v if isinstance(v, int) else 0)
        mine = result["cells"]
        prefix = ("leads by cell: lca_recount_leads_by_cell.csv against " + CENSUS_LEADS_BY_CELL
                  + " | scope: count 1, cells with a row ahead after Holm")
        add("count", prefix + " | number of cells", len(mine), len(theirs))
        add("count", prefix + " | rows ahead after Holm over all cells", sum(mine.values()), sum(theirs.values()))

        def spread(cells):
            c = Counter(cells.values())
            return "; ".join("%d cells with %d rows" % (c[k], k) for k in sorted(c))
        add("count", prefix + " | cells by number of rows", spread(mine), spread(theirs))
        only_mine = [k for k in mine if k not in theirs]
        only_theirs = [k for k in theirs if k not in mine]
        rows.append(("naming", prefix + " | cell key strings of one list that the other lacks",
                     len(only_mine), len(only_theirs), int(not only_mine and not only_theirs)))
        for key in only_mine[:3]:
            details.append("cell key of the recount that the census lacks: " + key)
        for key in only_theirs[:3]:
            details.append("cell key of the census that the recount lacks: " + key)
        differs = sum(1 for k in mine if k in theirs and mine[k] != theirs[k])
        rows.append(("count", prefix + " | cells in both lists whose number of rows differs",
                     differs, 0, int(differs == 0)))
    else:
        absent.append(CENSUS_LEADS_BY_CELL)

    # the means-only block (Amendment 6 point 1)
    path = os.path.join(directory, OUT_MEANS_VERSIONS)
    if os.path.isfile(path):
        theirs = read_plain(path)
        mine = [dict(zip(["block", "version"] + COUNT_COLS, rec)) for rec in result["means_versions"]]
        common = [c for c in COUNT_COLS if theirs and c in theirs[0]]
        compare_keyed(rows, details, "means-only block: " + OUT_MEANS_VERSIONS, mine, theirs,
                      ["block", "version"], common)
    else:
        absent.append(OUT_MEANS_VERSIONS)
    path = os.path.join(directory, OUT_MEANS_CLASSES)
    if os.path.isfile(path):
        theirs = read_plain(path)
        mine = [dict(zip(MEANS_CLASS_HEADER, rec)) for rec in result["means_classes"]]
        common = [c for c in MEANS_CLASS_HEADER[5:] if theirs and c in theirs[0]]
        compare_keyed(rows, details, "means-only block by class: " + OUT_MEANS_CLASSES, mine, theirs,
                      MEANS_CLASS_HEADER[:5], common)
        if len(common) < len(COUNT_COLS):
            details.append("means-only block by class: columns of the recount that the census does not "
                           "have: " + "; ".join(c for c in COUNT_COLS if c not in common))
    else:
        absent.append(OUT_MEANS_CLASSES)

    # the tables of Amendments 5 and 6
    path = os.path.join(directory, OUT_STATUS)
    if os.path.isfile(path):
        compare_keyed(rows_2b, details, "status of the leads: " + OUT_STATUS, result["status"],
                      read_plain(path), ["cell_key"],
                      STATUS_COMPARED + (SELECTION_STATUS_COLUMNS if spec.amendment7 else []))
    else:
        absent.append(OUT_STATUS)
    if spec.amendment7:  # the two tables of Amendment 7
        path = os.path.join(directory, OUT_SELECTION)
        if os.path.isfile(path):
            mine = [dict(zip(SELECTION_HEADER, rec)) for rec in result["selection"]]
            compare_keyed(rows_2b, details, "selection by arm: " + OUT_SELECTION, mine, read_plain(path),
                          SELECTION_KEYS, SELECTION_COMPARED)
        else:
            absent.append(OUT_SELECTION)
        path = os.path.join(directory, OUT_CLASS_CHANGES)
        if os.path.isfile(path):
            mine = [dict(zip(CLASS_CHANGE_HEADER, rec)) for rec in result["class_changes"]]
            compare_keyed(rows_2b, details, "class changes: " + OUT_CLASS_CHANGES, mine, read_plain(path),
                          CLASS_CHANGE_KEYS, CLASS_CHANGE_COMPARED)
        else:
            absent.append(OUT_CLASS_CHANGES)
    if spec.amendment9:  # the tables of Amendment 9: what the repeat rule moves, the other class
        path = os.path.join(directory, OUT_REPEAT_MOVES)
        if os.path.isfile(path):
            mine = [dict(zip(REPEAT_HEADER, rec)) for rec in repeat_changes(result["inp"])]
            compare_keyed(rows_2b, details, "repeat rule: " + OUT_REPEAT_MOVES, mine, read_plain(path),
                          ["reader"], REPEAT_HEADER[1:])
        else:
            absent.append(OUT_REPEAT_MOVES)
        path = os.path.join(directory, OUT_CLASS_OTHER)
        if os.path.isfile(path):
            mine = [dict(zip(CLASS_OTHER_HEADER, rec)) for rec in result["class_other"]]
            compare_keyed(rows_2b, details, "class under the other reading: " + OUT_CLASS_OTHER, mine,
                          read_plain(path), ["source_file", "comparator", "block"],
                          ["class_counted", "class_under_the_other_reading"] + COUNT_COLS)
        else:
            absent.append(OUT_CLASS_OTHER)
    path = os.path.join(directory, OUT_RELATED)
    if os.path.isfile(path):
        compare_keyed(rows_2b, details, "related readings: " + OUT_RELATED, result["related"],
                      read_plain(path), RELATED_KEYS, RELATED_COMPARED)
    else:
        absent.append(OUT_RELATED)
    path = os.path.join(directory, OUT_CANDIDATES)
    if os.path.isfile(path):
        compare_keyed(rows_2b, details, "candidates: " + OUT_CANDIDATES, result["candidates"],
                      read_plain(path), ["cell_key"], ["replication_status", "standing_against_it"]
                      + (["selection_status", "selection_flag"] if spec.amendment7 else []))
    else:
        absent.append(OUT_CANDIDATES)
    path = os.path.join(directory, OUT_SETTINGS)
    if os.path.isfile(path):
        theirs = read_plain(path)
        mine = result["settings"]
        mine_columns = [c for c in (mine[0].keys() if mine else []) if c not in SETTING_KEYS]
        their_columns = set(theirs[0].keys()) if theirs else set()
        common = [c for c in mine_columns if c in their_columns]
        compare_keyed(rows_2b, details, "settings: " + OUT_SETTINGS, mine, theirs, list(SETTING_KEYS), common)
        mine_only = [c for c in mine_columns if c not in their_columns]
        their_only = [c for c in sorted(their_columns) if c not in mine_columns and c not in SETTING_KEYS]
        rows_2b.append(("naming", "settings: " + OUT_SETTINGS + " | columns of one table that the other "
                        "does not have under that name", "; ".join(mine_only) or "none",
                        "; ".join(their_only) or "none", int(not mine_only and not their_only)))
    else:
        absent.append(OUT_SETTINGS)
    path = os.path.join(directory, OUT_BALANCE)
    if os.path.isfile(path):
        mine = [dict(zip(BALANCE_HEADER, rec)) for rec in result["balance"]]
        compare_keyed(rows_2b, details, "mirror image: " + OUT_BALANCE, mine, read_plain(path),
                      ["version", "label_class", "kernel_kind", "line"], GROUP_COMPARED + MEANS_COLUMNS)
    else:
        absent.append(OUT_BALANCE)
    path = os.path.join(directory, OUT_PARAGRAPH)
    if os.path.isfile(path):
        mine = [dict(zip(PARAGRAPH_HEADER, rec)) for rec in result["paragraph"]]
        compare_keyed(rows_2b, details, "paragraph: " + OUT_PARAGRAPH, mine, read_plain(path),
                      ["scope", "version", "comparator_group", "label_class", "kernel_kind"], GROUP_COMPARED)
    else:
        absent.append(OUT_PARAGRAPH)

    for name in absent:
        target = rows_2b if name in FILES_2B else rows
        target.append(("count", "file of the census: " + name + " | present in the compared folder",
                       "expected", "missing", 0))
    return rows, rows_2b, absent, details


def run_compare(result, spec, directory, out):
    """lca_recount_check.csv: totals, files, folders, left-out rows, leads (as in stage 2).
    lca_recount_check_2b.csv: the four tables of Amendment 5."""
    rows, rows_2b, absent, details = compare(result, spec, directory)
    for name in absent:
        print("Comparison: file not found in " + directory + ": " + name)
    if all(name in absent for name in CENSUS_FILES):
        print("Comparison: nothing to compare, no check file written.")
        return
    for file_name, items in (("lca_recount_check.csv", rows), ("lca_recount_check_2b.csv", rows_2b)):
        write_csv(os.path.join(out, file_name), ["item", "recount", "census", "agree"],
                  [["[" + kind + "] " + item, mine, other, agree] for kind, item, mine, other, agree in items])
        by_kind = OrderedDict()
        for kind in ("count", "naming"):
            of_kind = [r for r in items if r[0] == kind]
            by_kind[kind] = (len(of_kind), sum(1 for r in of_kind if not r[4]))
        print("Comparison, %s: %d items compared, %d disagree (count items: %d compared, %d disagree; "
              "naming items: %d compared, %d differ)"
              % (file_name, len(items), sum(1 for r in items if not r[4]), by_kind["count"][0],
                 by_kind["count"][1], by_kind["naming"][0], by_kind["naming"][1]))
    shown = 0
    for kind, item, mine, other, agree in rows + rows_2b:
        if not agree:
            if shown < 60:
                print("  " + ("DISAGREE" if kind == "count" else "NAMING") + " " + item + ": recount "
                      + str(mine) + ", census " + str(other))
            shown += 1
    if shown > 60:
        print("  (%d further items that disagree are in the two check files)" % (shown - 60))
    for text in details[:40]:
        print("  DETAIL " + text)
    if len(details) > 40:
        print("  (%d further details)" % (len(details) - 40))


# --------------------------------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(description="Independent recount of the census of stored contrasts.")
    parser.add_argument("--results", required=True, help="folder that holds the result folders")
    parser.add_argument("--out", default=None, help="folder for the outputs (not needed with --check-only)")
    parser.add_argument("--spec", default=None,
                        help="folder with the JSON files of the specification (default: the folder of "
                             "this script)")
    parser.add_argument("--compare", default=None, help="folder with the files of the census (optional)")
    parser.add_argument("--check-only", action="store_true",
                        help="structure alone: rows per reader, duplicates, rows set aside; no file")
    parser.add_argument("--one-sided", choices=["exact", "stored", "letter"], default="exact")
    parser.add_argument("--overlap", choices=["duplicate-first", "pooled-first"],
                        default="duplicate-first")
    parser.add_argument("--noise-model", choices=["level-mode-proj", "level-mode"],
                        default="level-mode-proj")
    parser.add_argument("--best-sets", choices=["one-role", "separate"], default="one-role")
    parser.add_argument("--version-readings", choices=["fixed", "per-version"], default="fixed")
    parser.add_argument("--untested-standing", choices=["no-test", "tie"], default="no-test",
                        help="standing of a related reading that stores no p: no test (default, the "
                             "fourth value the census records as a deviation), or tie (the three "
                             "standings of amendment 6)")
    parser.add_argument("--status-rows", choices=["paired", "all"], default="paired",
                        help="rows behind the status table of the leads: the paired block (default, "
                             "amendment 6 point 1), or also the pairings stored as means only")
    parser.add_argument("--test-rule", choices=["tested-row-kept", "p", "means-only"],
                        default="tested-row-kept",
                        help="same fits stored with and without a test: the row without the p is the "
                             "duplicate (default, amendment 6 point 2); p: a row with a p is never a "
                             "duplicate of one without (letter of amendment 5); means-only: the same "
                             "for means-only rows alone")
    parser.add_argument("--float", dest="float_mode", choices=["exact", "stored-reader"], default="exact",
                        help="the two means of a means-only row: the stored strings parsed exactly "
                             "(default), or as the default converter of pandas reads them")
    parser.add_argument("--pair-order", choices=["file", "list"], default="file",
                        help="pairs inside a cell of a long table: in the order of the rows of the "
                             "file (default, amendment 6 point 3), or of the two lists of the reader")
    parser.add_argument("--selection-arm", choices=["same", "named"], default="same",
                        help="arm of a row against the arms of lca_selection_facts.csv: the same text "
                             "(default, amendment 7 point 1), or also an arm of the facts that the arm "
                             "text of the row names, as in 'selected kernel (rule_A)'")
    parser.add_argument("--leave-out-later-rows", default=None, metavar="FILE",
                        help="sensitivity table only (no rule and no other output changes): FILE lists "
                             "pairs of equal rows inside a reader, identified as in lca_repeat_facts.csv; "
                             "count 1 and count 2 of V1 are given with and without the counted later "
                             "rows of these pairs, in lca_recount_leave_out.csv and in the report")
    parser.add_argument("--repeat-rule", choices=["auto", "one-rule", "declared"], default="auto",
                        help="repeats: one-rule (amendment 9 point 6: inside every reader, with the seed "
                             "set of the protocol and the picks of lca_repeat_facts.csv; across readers "
                             "only where the protocols do not name different seed sets), or declared "
                             "(amendments 3 to 8: only where a reader declares them, without seeds and "
                             "picks). auto (default): one-rule when lca_repeat_facts.csv is in the "
                             "specification folder, else declared")
    parser.add_argument("--weighting-flag", choices=["by-kind", "as-amendment-7"], default="by-kind",
                        help="a weighting arm whose weights a tracked table already stored under "
                             "amendment 7, with no quantum weight in some fits: the flag of a weighting "
                             "arm, as for the rows resolved from the picks table (default), or the "
                             "flag of amendment 7 (selection picked a classical member)")
    parser.add_argument("--finding-rbf-role", choices=["own-name", "band-line"], default="own-name",
                        help="role of svm_rbf_cv in the stage 1 rows of the finding-label line: its own "
                             "name (default: section 4 names no role for it, and the readers of the "
                             "line write this string), or 'tuned RBF SVM' as in the band line (the "
                             "wording of this script up to stage 2d; it fails a structural check once "
                             "a reader list writes the line)")
    parser.add_argument("--stored-rows-classes", choices=["name-rule", "what-it-is"], default="name-rule",
                        help="comparator classes in the paragraph numbers of the stored rows read with "
                             "the setting of --one-sided: the rule of the names, as in every scope of "
                             "the stored rows alone (default), or what the comparator is; the "
                             "reproduction with the stored expression always keeps the rule of the names")
    parser.add_argument("--class-change-rows", choices=["pair", "changed"], default="pair",
                        help="rows behind a line of lca_class_changes.csv: every row of the source file "
                             "and comparator with a changed entry (default), or only the rows whose "
                             "class changes")
    args = parser.parse_args(argv)
    if not args.check_only and not args.out:
        parser.error("--out is required unless --check-only is given")

    res = os.path.abspath(args.results)
    spec_dir = os.path.abspath(args.spec) if args.spec else os.path.dirname(os.path.abspath(__file__))
    spec = Spec(spec_dir)
    inp = Inputs(res, spec)
    inp.float_mode = args.float_mode
    inp.pair_order = args.pair_order
    inp.best_sets = args.best_sets
    stored = read_stored(inp)
    stage1 = read_stage1(inp, args.best_sets, args.finding_rbf_role)
    annotate_stage1(inp, stage1)
    stage2, stats = read_reader_list(inp, spec.readers, 2)
    stage2b, stats_2b = read_reader_list(inp, spec.readers_2b, 3)
    # reader lists after stage 2b: read as the stage 2b list is, in the order of the files; the
    # rows of each list carry a stage number of their own
    later, stats_later = [], OrderedDict()
    for name, number, label, readers in spec.later_lists:
        rows_of_list, stats_of_list = read_reader_list(inp, readers, number)
        later += rows_of_list
        stats_later.update(stats_of_list)
    if args.repeat_rule == "auto":  # Amendment 9 point 6 is the rule once its facts file is there
        args.repeat_rule = "one-rule" if spec.amendment9 else "declared"
    if spec.amendment9 and spec.amendment7:
        inp.load_picks()
    apply_classes(inp, stored + stage1 + stage2 + stage2b + later)
    apply_selection(inp, stored, stage1 + stage2 + stage2b + later, args.selection_arm, args.weighting_flag)
    structural_checks(inp, stored, stage1, stage2, stage2b, stats, stats_2b, later, stats_later)
    amendment7_checks(inp, stored, stage1 + stage2 + stage2b + later)
    amendment9_checks(inp, stored, stage1 + stage2 + stage2b + later)
    stats_2b = OrderedDict(list(stats_2b.items()) + list(stats_later.items()))
    n_2b = len(stage2b)
    stage2b = stage2b + later  # from here on the later rows travel with the rows of stage 2b

    print("Specification: " + spec_dir)
    for name, value in spec.md5.items():
        print("  " + name + " md5 " + value)
    print("Rows read: stored %d, stage 1 %d, stage 2 %d from %d readers over %d files, stage 2b %d from "
          "%d readers over %d files"
          % (len(stored), len(stage1), len(stage2), len(spec.readers),
             len(set(r["file"] for r in spec.readers)), n_2b, len(spec.readers_2b),
             len(set(r["file"] for r in spec.readers_2b))))
    if spec.later_files:
        print("Later reader lists (%s): %d rows from %d readers over %d files"
              % (", ".join(spec.later_files), len(later), len(spec.readers_later),
                 len(set(r["file"] for r in spec.readers_later))))
    if args.check_only:
        new = classify(inp, stored, stage1, stage2, stage2b, args.noise_model, args.overlap, args.test_rule,
                       args.repeat_rule)
        expectation_checks(inp, stage2b, stats_2b)
        print_stages(status_table(stage1, stage2, stage2b))
        print_blocks(block_table(stored, stage1 + stage2 + stage2b))
        if spec.amendment7:
            print_selection(selection_summary(stored, new, inp))
        print_repeat_moves(inp)
        print_pooled(pooled_table(spec, new))
        print("Rows without a p that are duplicates of a row that stores their test: %d" % len(inp.turned))
        n_bad = print_checks(inp)
        print("Check only: structure alone. No p value, no Holm value and no row ahead or behind was "
              "computed and no file was written.")
        return 1 if n_bad else 0

    out = os.path.abspath(args.out)
    result = recount(inp, stored, stage1, stage2, stage2b, args)
    expectation_checks(inp, stage2b, stats_2b)
    write_outputs(result, spec, out)
    for name in ("lca_recount_check.csv", "lca_recount_check_2b.csv"):
        stale = os.path.join(out, name)
        if os.path.isfile(stale):
            os.remove(stale)  # a check file of an earlier run does not belong to the counts just written

    # count 1 and count 2 of V1 (paired block) under every setting of the two switches that change
    # a count
    new = stage1 + stage2 + stage2b
    counted = [r for r in new if r.status == COUNTED and not r.means_only]
    alternatives = []
    used_totals = OrderedDict((scope, result["totals"][(scope, "V1")]) for scope in ALTERNATIVE_SCOPES)
    for one_sided in ("exact", "stored", "letter"):
        totals = used_totals if one_sided == args.one_sided else headline(stored, counted, one_sided)
        alternatives.append(("one-sided", one_sided, one_sided == args.one_sided, totals))
    for noise_model in ("level-mode-proj", "level-mode"):
        if noise_model == args.noise_model:
            totals = used_totals
        else:
            other_new = classify(inp, stored, stage1, stage2, stage2b, noise_model, args.overlap,
                                 args.test_rule, args.repeat_rule)
            totals = headline(stored, [r for r in other_new if r.status == COUNTED and not r.means_only],
                              args.one_sided)
        alternatives.append(("noise-model", noise_model, noise_model == args.noise_model, totals))
    write_alternatives(alternatives, out)

    print("")
    print_report(result, args)
    print("")
    print("Other settings (switch, setting: count 1 ahead and behind after Holm; count 2 contrasts, "
          "families, ahead and behind after Holm)")
    for switch, setting, used, totals in alternatives:
        c1, c2 = totals[S_COUNT1], totals[S_COUNT2]
        print("  --%s %s%s: %d, %d; %d, %d, %d, %d"
              % (switch, setting, " (used)" if used else "", c1["ahead_after_holm"],
                 c1["behind_after_holm"], c2["contrasts"], c2["families"], c2["ahead_after_holm"],
                 c2["behind_after_holm"]))
    print("")
    n_bad = print_checks(inp)
    print("")
    print("Written to " + out)
    if args.compare:
        print("")
        run_compare(result, spec, os.path.abspath(args.compare), out)
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
