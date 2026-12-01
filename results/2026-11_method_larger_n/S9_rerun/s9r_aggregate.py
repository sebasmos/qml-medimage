#!/usr/bin/env python
"""S9R aggregation: the unchanged S9 aggregation code (../S9/s9_aggregate.py) pointed at the rerun parts and the rerun per-row scores.
Writes the same csv tables as S9 into this folder (aggregates only) and S9R_tables.md (the result tables of the automatic S9 text).  No git, no pilots, no validation part."""
import os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s9r_run as W                      # sets the S9 module paths to the rerun folders
import s9_aggregate as AG
R = W.R
assert not W.SMOKE or os.environ.get("S9R_SMOKE") == "1"
AG.HERE = W.OUT; AG.S9S = R.SCORES
assert os.path.abspath(AG.S7D) == os.path.abspath(os.path.join(W.S9, "..", "S7"))

if __name__ == "__main__":
    AG.main()
    auto = os.path.join(W.OUT, "README_S9.md"); txt = open(auto).read(); os.remove(auto)
    status = [l for l in txt.splitlines() if l.startswith("Status:")][0]
    body = txt.split("## Results by the pre-written readings", 1)[1].split("## Amendments", 1)[0]
    open(os.path.join(W.OUT, "S9R_tables.md"), "w").write("# S9R: tables of the full rerun, written by the unchanged S9 aggregation code\n\n" + status + "\n\nFixed readings are those of `../S9/RUNBOOK_S9.md`; the comparison with the stored S9 and its decision rule are in `RUNBOOK_S9R.md` and `compare_summary.json`. Columns named S7 are the S7 values, as in S9.\n" + body)
    p = os.path.join(W.OUT, "pilot_summary.csv")
    if os.path.exists(p) and os.path.getsize(p) < 5:
        os.remove(p)
    print("wrote S9R_tables.md;", status)
