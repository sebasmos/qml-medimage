#!/usr/bin/env python
"""Runs once after the F3 aggregation of draw 0 (amendment 4 of RUNBOOK_F3.md): brings two texts that still say "draw 0 running" up to date from results_f3.json.
  1. the F3 status and reading in results/tools/make_index.py (and the checksum line of that script),
  2. a dated note in ../../2026-11_method_larger_n/S6/README_S6.md (and its checksum line).
No result file is read except results_f3.json; nothing is written if draw 0 is not finished or if a text to replace is not found exactly once (exit 2)."""
import datetime, hashlib, json, os, re, sys
H = os.path.dirname(os.path.abspath(__file__)); RES = os.path.abspath(os.path.join(H, "..", ".."))
R = {r["draw"]: r for r in json.load(open(H + "/results_f3.json"))}
if not all(R.get(d, {}).get("status") == "finished" for d in (0, 1)): print("draw 0 not finished, nothing written"); sys.exit(2)
r0, r1 = R[0], R[1]; today = datetime.date.today().strftime("%d %b %Y").lstrip("0")
s0, k0, z0, f0 = r0["overlap_share_exact_vs_production"], r0["rows_differing_from_production"], r0.get("rows_differing_exact_vs_fast"), r0.get("overlap_share_fast_cpu_vs_production")
s1, k1, z1 = r1["overlap_share_exact_vs_production"], r1["rows_differing_from_production"], r1.get("rows_differing_exact_vs_fast")
def setsum(folder, name, text):
    c = folder + "/checksums.md5"; t = open(c).read(); pat = r"^[0-9a-f]{32}  %s$" % re.escape(name)
    if len(re.findall(pat, t, flags=re.M)) != 1: print("checksum line not found:", name); sys.exit(2)
    open(c, "w").write(re.sub(pat, hashlib.md5(text.encode()).hexdigest() + "  " + name, t, flags=re.M))
# ---- 1. index script
p = RES + "/tools/make_index.py"; s = open(p).read()
old_status = "'draw 1 final (12 Nov 2026); the row of draw 0 is added to the README by the automatic finalisation job when its chain ends'"
old_read = "on identical gradients the fast and the exact solver select the same rows (draw 1), so the difference to the stored selection arises from rerunning the selection on CPU instead of GPU and not from the change of solver'"
if s.count(old_status) != 1 or s.count(old_read) != 1: print("index text not found exactly once, nothing written"); sys.exit(2)
new_status = "'final, both selection seeds (draw 1 on 12 Nov 2026, draw 0 on %s)'" % today
if z0 == 0 and z1 == 0 and s0 < 0.98 and s1 < 0.98:
    new_read = "on identical gradients the fast and the exact solver select the same rows in both selection seeds, so the difference to the stored selection arises from rerunning the selection on CPU instead of GPU and not from the change of solver'"
else:
    new_read = ("on identical gradients the fast and the exact solver differ in %s rows (draw 0) and %s rows (draw 1); share of the stored selection reproduced by the CPU rerun with the exact solver %.4f (draw 0) and %.4f (draw 1), see the README'" % (z0, z1, s0, s1))
s = s.replace(old_status, new_status).replace(old_read, new_read)
# ---- 2. S6 note
S6 = os.path.join(RES, "2026-11_method_larger_n", "S6"); q = S6 + "/README_S6.md"; t = open(q).read()
if "Second selection seed of the solver check" in t: print("S6 note already present, nothing written"); sys.exit(2)
both = s0 < 0.98 and s1 < 0.98
note = ["", "## Note of %s (no result file changed)" % today, "",
        "- Second selection seed of the solver check. The check of draw 0 has finished (`../../2026-11_round8_followups/F3/README_F3.md`): a CPU rerun with the",
        "  original solver shares %.4f of its rows with the stored production selection of draw 0 (%s of 16,000 stored rows not selected)." % (s0, format(k0, ",")),
        "  On identical gradients the original and the fast solver differ in %s rows%s." % (z0, ("; the fast solver rerun on CPU shares %.4f" % f0) if f0 is not None else ""),
        "  Draw 1, reported above: %.4f (%s rows not selected, %s rows differ between the two solvers)." % (s1, format(k1, ","), z1),
        ("  Both shares are below the 0.98 fixed in advance, so the label **non-exact solver** of the GradMatch N = 16,000 arm stands." if both else
         "  The share of draw %d is below the 0.98 fixed in advance and that of draw %d is not; the rule asks for every finished draw, so the label **non-exact solver** of the GradMatch N = 16,000 arm stands." % ((1, 0) if s1 < 0.98 else (0, 1))),
        "  This replaces the sentence in the notes of 14 Nov 2026 that the second draw was still running."]
t = t.rstrip("\n") + "\n" + "\n".join(note) + "\n"
open(p, "w").write(s); setsum(RES + "/tools", "make_index.py", s)
open(q, "w").write(t); setsum(S6, "README_S6.md", t)
print("written: index text and S6 note for", today, "draw 0 share %.4f" % s0)
