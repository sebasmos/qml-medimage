#!/usr/bin/env python
"""es_run.py -- results/2026-11_echo_new_splits: the four full-pool echocardiography cells of
results/2026-11_round8_followups/F4 on new patient-level splits, with the F4 grid frozen.
Design and fixed readings: RUNBOOK.md of this folder.

Nothing of F4 or S9 is rewritten.  f4_run_v3c.py is imported unchanged from the F4 folder (it imports
f4_run_v3b.py, f4_run_v3.py and the S9 code s9_run.py, s9_lib.py).  This file only
  (1) sends every file the F4 modules write to a store outside git, one sub-folder per split
      (Gram matrices, inner folds, tuning cache, claims, per-row test scores, per-task part files);
  (2) gives the seed of the held-out patient draw as a parameter: echo_split below is s9_run.echo_split with
      RandomState(seed) in place of RandomState(2026), and one added assertion that no patient is on both
      sides.  Seed 2026 is the stored split (used for the smoke reproduction only);
  (3) keeps only the full-pool tasks (N = full): 2 labels x 2 encoders x 2 feature sizes = 8 tasks per split;
  (4) reads the frozen grid from grids_frozen_F4.json of this folder, which must be byte-identical to
      F4/grids_v3.json (checked at every start).  No pilot, no grid extension, no retuning of the ranges.

  ES_SPLIT=<seed> python es_run.py kernels      GPU: self-test gate of F4, inner folds stored once, tuning Gram matrices
  ES_SPLIT=<seed> python es_run.py fits I       CPU: inner-CV fits of task I (0 to 7) from the stored Gram matrices
  ES_SPLIT=<seed> python es_run.py worker       GPU: self-test gate, final Gram matrices, final fits, test scoring (S9 run_task)
  ES_SPLIT=<seed> python es_run.py status       counts only
  python es_run.py splitcheck <out.csv>         CPU: counts per split (patients per side, patients on both sides)
Environment: ES_TAG (sub-folder name, default split_<seed>), ES_ONLY=label,encoder (one cell only, smoke),
QSEC_ES_BASE (store root).  Per-row files never leave the store; only counts and aggregates are printed.
"""
import hashlib, json, os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
F4 = os.path.abspath(os.path.join(HERE, "..", "2026-11_round8_followups", "F4"))
BASE = os.environ.get("QSEC_ES_BASE", "/orcd/pool/005/sebasmos/qsec_runs/echo_new_splits")
STORED_SPLIT = 2026
NEW_SPLITS = list(range(2027, 2037))
SPLIT = int(os.environ.get("ES_SPLIT", "0"))
TAG = os.environ.get("ES_TAG") or f"split_{SPLIT}"
STORE = os.path.join(BASE, TAG)
os.environ["F4_STORE"] = STORE                 # read by f4_run_v3b (kernels, claims, scores) and f4_run_v3c (folds) at import
sys.path.insert(0, F4)
import numpy as np
import f4_run_v3c as C
B, V, R = C.B, C.V, C.R
L = B.L
assert B.STORE == STORE and B.KDIR == os.path.join(STORE, "kernels") and C.FDIR == os.path.join(STORE, "folds")
# every location the F4 modules place inside the F4 folder is replaced by a location in the store
R.HERE = HERE
R.PARTS = os.path.join(STORE, "parts"); R.CACHE = os.path.join(STORE, "cache")
R.CLAIMS = os.path.join(STORE, "claims"); R.SCORES = os.path.join(STORE, "scores")
for _p in (R.PARTS, R.CACHE, R.CLAIMS, R.SCORES, B.KDIR, C.FDIR):
    assert _p.startswith(BASE + os.sep) and "2026-11_round8_followups" not in _p, _p


def _md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


GRIDS = os.path.join(HERE, "grids_frozen_F4.json")
assert _md5(GRIDS) == _md5(os.path.join(F4, "grids_v3.json")), "the frozen grid of this folder is not the grid F4 stored"
R.GRIDS = GRIDS
ALL_LABELS, ALL_MODELS = list(R.ECHO_LABELS), list(R.ECHO_MODELS)
R.ECHO_NS = ["full"]                           # the four cells of the rule are full-pool cells
if os.environ.get("ES_ONLY"):
    _lab, _enc = os.environ["ES_ONLY"].split(",")
    assert _lab in ALL_LABELS and _enc in ALL_MODELS
    R.ECHO_LABELS = [_lab]; R.ECHO_MODELS = [_enc]
_stored_echo_split = R.echo_split


def echo_split(subject, y, seed=None):
    """s9_run.echo_split with the seed as a parameter (S9 and F4: 2026): 20 percent of the patients of each class,
    drawn without replacement, are held out with all their rows; every other row is training data."""
    seed = SPLIT if seed is None else seed
    pats, first = np.unique(subject, return_index=True)
    py = y[first]; rs = np.random.RandomState(seed); te_p = []
    for c in (0, 1):
        pc = pats[py == c]; te_p += list(rs.choice(pc, int(round(0.2 * len(pc))), replace=False))
    te = np.where(np.isin(subject, te_p))[0]
    tr = np.setdiff1d(np.arange(len(y)), te)
    assert len(np.intersect1d(subject[tr], subject[te])) == 0, "a patient is on both sides of the split"
    return tr, te


R.echo_split = echo_split


def echo_tasks():
    return [t for t in R.tasks() if t[0] == "echo"]


def node_line():
    flags = open("/proc/cpuinfo").read().split("flags")[1].split("\n")[0].split() if os.path.exists("/proc/cpuinfo") else []
    return f"host {os.uname().nodename} avx2 {'avx2' in flags} avx512f {'avx512f' in flags}"


def splitcheck(out_csv):
    """Counts only.  The split code with seed 2026 must return the stored split exactly; for every seed the number of
    patients on both sides must be 0."""
    import pandas as pd
    rows = []
    for enc in ALL_MODELS:
        P = np.load(f"{L.ECHO}/echo_{enc}.npz"); sub = P["subject"]
        for lab in ALL_LABELS:
            ys = P["ins"] if lab == "ins" else P["gender"]; y = P[lab]
            tr0, te0 = _stored_echo_split(sub, ys); tr1, te1 = echo_split(sub, ys, STORED_SPLIT)
            same = bool(np.array_equal(tr0, tr1) and np.array_equal(te0, te1))
            stored_test = set(sub[te0].tolist())
            for s in [STORED_SPLIT] + NEW_SPLITS:
                tr, te = echo_split(sub, ys, s); ptr, pte = set(sub[tr].tolist()), set(sub[te].tolist())
                rows.append(dict(split_seed=s, label=lab, encoder=enc, rows_train=len(tr), rows_test=len(te), patients_train=len(ptr), patients_test=len(pte),
                                 patients_on_both_sides=len(ptr & pte), test_patients_also_held_out_in_stored_split=len(pte & stored_test),
                                 share_of_test_patients_also_held_out_in_stored_split=round(len(pte & stored_test) / len(pte), 4),
                                 positives_train=int(y[tr].sum()), positives_test=int(y[te].sum()),
                                 seed_2026_equals_stored_split_code=(same if s == STORED_SPLIT else "")))
    D = pd.DataFrame(rows); D.to_csv(out_csv, index=False)
    print(D.to_string(index=False), flush=True)
    ok = bool((D.patients_on_both_sides == 0).all() and all(r["seed_2026_equals_stored_split_code"] is True for r in rows if r["split_seed"] == STORED_SPLIT))
    print(f"splitcheck: {len(D)} rows, patients on both sides in any split: {int(D.patients_on_both_sides.sum())}, seed 2026 equals the stored split code in all 4 cohorts: {ok}", flush=True)
    return ok


if __name__ == "__main__":
    cmd = sys.argv[1]
    print(f"es_run {cmd}: split {SPLIT} store {STORE} only {os.environ.get('ES_ONLY')} tasks {len(echo_tasks())} grid md5 {_md5(GRIDS)} {node_line()}", flush=True)
    if cmd == "splitcheck":
        sys.exit(0 if splitcheck(sys.argv[2]) else 1)
    assert SPLIT in NEW_SPLITS + [STORED_SPLIT], f"split seed {SPLIT} is not one of the seeds of the runbook"
    assert (SPLIT == STORED_SPLIT) == TAG.startswith("smoke"), "seed 2026 is the stored split and is run only as the smoke reproduction"
    if cmd == "kernels":
        V.selftest(); C.kernels("prod")
    elif cmd == "fits":
        C.REQUIRE = True; B.fits("prod", int(sys.argv[2]))
    elif cmd == "status":
        sys.exit(0 if B.status("prod") else 1)
    elif cmd == "worker":
        V.selftest(); C.REQUIRE = True; R.worker(["echo"])
        n = sum(os.path.exists(os.path.join(R.PARTS, R.tid(t) + ".json")) for t in echo_tasks())
        print(f"worker end: parts {n} of {len(echo_tasks())}", flush=True)
        sys.exit(0 if n == len(echo_tasks()) else 1)
    else:
        print(__doc__); sys.exit(2)
