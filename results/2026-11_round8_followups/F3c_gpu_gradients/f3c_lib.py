"""F3c shared paths and helpers.  See RUNBOOK_F3c.md.  The S6 module and the F3 library are imported unchanged (read-only)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
S6 = os.path.abspath(os.path.join(HERE, "..", "..", "2026-11_method_larger_n", "S6")); F3 = os.path.abspath(os.path.join(HERE, "..", "F3"))
sys.path.insert(0, S6); sys.path.insert(0, F3)
import s6_select as S          # unchanged S6 code (omp_fast, ArrayDS, run_method, torch.lstsq mapping)
import f3_lib as F             # unchanged F3 code (omp_exact_ckpt, nnls_stage: the original DeepCore numpy solver with checkpoints)
SMOKE = os.environ.get("F3C_SMOKE") == "1"; N = int(os.environ.get("F3C_N", "16000"))
assert SMOKE or N == 16000
PRIV = os.path.join(S.L.WORK, "f3c_smoke" if SMOKE else "f3c"); os.makedirs(PRIV, exist_ok=True)
OUT = PRIV if SMOKE else HERE
PROD = os.path.join(S.L.WORK, "s6")                     # stored production selections (cluster only)
F3PRIV = os.path.join(F3, "private")                    # gradients F3 captured on CPU (read-only, description only)
save_atomic = F.save_atomic
