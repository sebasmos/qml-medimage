#!/usr/bin/env python
"""F4 v3d (RUNBOOK_F4.md Amendment 3d, infrastructure only): pin the inner patient folds of the 80 production tasks before any production Gram matrix exists.
f4_run_v3c.py is imported unchanged.  Step 1 checks the node: the folds computed here for every pilot task must equal the stored pilot folds (the split whose
inner-CV values agree with the stored S9 round, Amendment 3c).  If one differs, nothing is stored and the job fails.  Step 2 stores the folds of each production
task with the same S9 fold code.  The kernels stage of v3c then reads these folds (first definition wins) and writes their signature with the Gram matrices.
Per-row fold files stay under /orcd/pool/005/sebasmos/f4_scale/folds, outside the clone.  Prints counts only.
  python f4_foldpin.py
"""
import os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import f4_run_v3c as C
B = C.B


def same(a, b):
    return len(a) == len(b) and all(np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) for x, y in zip(a, b))


def main():
    T, _ = B.plan("pilot"); ok = 0
    for t, pil, name, bws, Cs in T:
        P = C._Prep(t, pilot=pil)
        ok += int(os.path.exists(C._fp(name)) and same(P.folds, C._load(name, int(P.nt))))
    print(f"foldpin node check, host {os.uname().nodename}: pilot tasks whose folds equal the stored pilot folds: {ok} of {len(T)}", flush=True)
    if ok != len(T):
        print("this node gives another patient split: nothing stored", flush=True); return 1
    T, _ = B.plan("prod"); new = old = 0
    for t, pil, name, bws, Cs in T:
        if os.path.exists(C._fp(name)):
            old += 1; continue
        assert not os.path.exists(os.path.join(B.KDIR, f"{name}.meta.json")), f"{name}: kernels stored without folds"
        C._save(name, C._Prep(t, pilot=pil)); new += 1
    print(f"foldpin prod: {new} stored now, {old} already stored, {new + old} of {len(T)} production tasks have pinned folds", flush=True)
    return 0 if new + old == len(T) else 1


if __name__ == "__main__":
    sys.exit(main())
