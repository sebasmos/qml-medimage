#!/usr/bin/env python3
"""X4: regenerate the R6 equivalence files into a subfolder without touching the tracked ones.

Usage (from anywhere):  python x4_regen.py [OUT_SUBFOLDER]     default: regen_py311
Loads run.py unchanged, redirects only its output folder, and records the software versions.
"""
import sys
sys.dont_write_bytecode = True
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
sub = sys.argv[1] if len(sys.argv) > 1 else "regen_py311"
out = HERE / sub
if out.resolve() == HERE:
    raise SystemExit("refusing to write over the tracked files")
out.mkdir(exist_ok=True)

sys.argv = [str(HERE / "run.py")]          # run.py reads argv[1] as BASE; keep its default (clone root)
spec = importlib.util.spec_from_file_location("r6run", HERE / "run.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.OUT = out
mod.main()

import numpy, pandas, scipy
(out / "versions.txt").write_text(
    "python %s\nnumpy %s\npandas %s\nscipy %s\ninterpreter %s\n"
    % (sys.version.split()[0], numpy.__version__, pandas.__version__, scipy.__version__, sys.executable))
print("written to", out)
