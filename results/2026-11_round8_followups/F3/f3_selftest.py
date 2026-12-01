"""F3 gate: the checkpointed copy equals the original DeepCore function bit for bit, uninterrupted and interrupted-then-resumed (random 258 x 700 problem, budget 300)."""
import os, sys, json, numpy as np, torch
import f3_lib as F
sys.path.insert(0, F.S6)
import s6_select as S
orig = S.methods.GradMatch.orthogonal_matching_pursuit_np
rng = np.random.default_rng(3); A = rng.standard_normal((258, 700)).astype(np.float32); b = A[:, :350].mean(1).astype(np.float32)
self_ = types_ns = type("O", (), {})(); self_.args = type("A", (), {"print_freq": 10 ** 9})()
x0 = orig(self_, A, b, 300)
ck = F.PRIV + "/selftest_ckpt.npz"
if os.path.exists(ck): os.remove(ck)
ind = F.omp_exact_ckpt(A, b, 300, ckpt=None); x1 = F.nnls_stage(A, b, ind)
assert F.omp_exact_ckpt(A, b, 300, ckpt=ck, every=25, max_steps=130) is None
ind2 = F.omp_exact_ckpt(A, b, 300, ckpt=ck, every=25); x2 = F.nnls_stage(A, b, ind2)
r = dict(uninterrupted_equal_original=bool(np.array_equal(x0, x1)), resumed_equal_original=bool(np.array_equal(x0, x2)), n_nonzero=int((x0 != 0).sum()), resumed_at=125)
print("SELFTEST", r); json.dump(r, open(F.HERE + "/selftest.json", "w")); os.remove(ck)
sys.exit(0 if all([r["uninterrupted_equal_original"], r["resumed_equal_original"]]) else 1)
