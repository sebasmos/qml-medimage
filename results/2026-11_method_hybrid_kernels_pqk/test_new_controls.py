"""test_new_controls.py -- tests of the code added after the final audit (3 Nov 2026) and of the statistics primitives behind every p-value in the write-up (synthetic data only, no patient data).

1. Median-calibrated kernels of run_c7m.py (control H2): diagonal 1, exp(-1) at the median off-diagonal, positive semi-definite; the Laplacian one equals sklearn's laplacian_kernel at gamma = 1 / median(L1).
2. The search of run_pqk_ext.py (control E1): a later candidate replaces the incumbent only if its score is strictly higher; ties keep the earlier candidate; the incumbent of the original grid survives.
3. The exponential footing of run_b.py is positive semi-definite and the median power K ** t (t < 1) of version 1 is not (on a synthetic fidelity kernel of the BSP circuit).
4. The exact sign-flip p of aggregate_b.py, aggregate_c12.py and aggregate_h2.py against scipy's exact permutation test; Holm against a step-down reference (and statsmodels if installed); coverage of the 90 percent bootstrap interval.
5. The three aggregators give the same sign-flip p and the same Holm adjustment on random, constant, zero and single-pair inputs.
Usage: python test_new_controls.py    (CPU, about a minute)"""
import ast
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
fails = []


def check(name, ok, detail=''):
    print(('PASS ' if ok else 'FAIL ') + name + (': ' + detail if detail else ''))
    if not ok:
        fails.append(name)


# ------------------------------------------------------------------------------------------------ 1. median-calibrated kernels
import run as s1  # noqa: E402
import run_b as RB  # noqa: E402
import run_c7m as R7  # noqa: E402
import run_pqk_ext as EX  # noqa: E402
from sklearn.metrics.pairwise import laplacian_kernel, manhattan_distances  # noqa: E402

rng = np.random.RandomState(1)
Ftr, Fte = rng.rand(300, 6), rng.rand(40, 6)
Kl, Klt = R7.median_laplacian(Ftr, Fte)
Kg, Kgt, _ = s1.pqk_from_bloch(Ftr, Fte, 1.0)
D1 = manhattan_distances(Ftr)
med1 = float(np.median(D1[~np.eye(len(D1), dtype=bool)]))
for name, K, Kt in (('lap_med', Kl, Klt), ('rbf_med', Kg, Kgt)):
    off = K[~np.eye(len(K), dtype=bool)]
    ev = np.linalg.eigvalsh((K + K.T) / 2)
    check(f'{name}: diagonal 1', bool(np.allclose(np.diag(K), 1.0)))
    # the median of an even number of entries averages the two middle ones, so exp(-1) holds to about 1e-11 and not to machine precision
    check(f'{name}: median off-diagonal is exp(-1) to 1e-9', abs(float(np.median(off)) - np.exp(-1)) < 1e-9, f'{np.median(off):.12f}, deviation {abs(float(np.median(off)) - np.exp(-1)):.1e}')
    check(f'{name}: positive semi-definite', float(ev.min()) / float(np.trace(K)) > -1e-10, f'min eigenvalue / trace {ev.min() / np.trace(K):.2e}')
    check(f'{name}: test block shape and range', Kt.shape == (40, 300) and float(Kt.min()) >= 0 and float(Kt.max()) <= 1.0 + 1e-12)
check('lap_med equals sklearn laplacian_kernel at gamma = 1 / median(L1)', bool(np.allclose(Kl, laplacian_kernel(Ftr, gamma=1.0 / med1), atol=1e-12)),
      f'max |diff| {np.abs(Kl - laplacian_kernel(Ftr, gamma=1.0 / med1)).max():.1e}')
check('lap_med test block equals sklearn laplacian_kernel(Fte, Ftr)', bool(np.allclose(Klt, laplacian_kernel(Fte, Ftr, gamma=1.0 / med1), atol=1e-12)))

# ------------------------------------------------------------------------------------------------ 2. strict-improvement search of E1
class Fake:
    """stand-ins for s1.pqk_from_bloch and RB.cv_auc so that the search can be tested on scores we choose"""
    scores = {}

    @staticmethod
    def pqk(Rtr, Rte, mult):
        return (Rtr, mult), (Rte, mult), 1.0

    @staticmethod
    def cv(K, ytr, folds):
        return Fake.scores[K[0] if isinstance(K, tuple) else K]


orig_pqk, orig_cv = EX.s1.pqk_from_bloch, EX.RB.cv_auc
try:
    EX.s1.pqk_from_bloch = Fake.pqk
    EX.RB.cv_auc = lambda K, y, f: Fake.scores[K]
    mults = [1.0, 2.0]
    BL = [(0.5, ('a', 'a')), (0.25, ('b', 'b')), (0.125, ('c', 'c'))]
    # pqk returns ((Rtr, mult), (Rte, mult), g); the fake cv looks up (Rtr, mult) -> score
    Fake.scores = {('a', 1.0): 0.70, ('a', 2.0): 0.72, ('b', 1.0): 0.72, ('b', 2.0): 0.71, ('c', 1.0): 0.72, ('c', 2.0): 0.60}
    best, n = EX.search(BL, mults, None, None)
    check('search: the first of equal best scores wins (0.72 at scale 0.5, multiplier 2)', best[1] == 0.5 and best[2] == 2.0 and abs(best[0] - 0.72) < 1e-15 and n == 6, f'pick {best[1]}, {best[2]}, score {best[0]}, candidates {n}')
    extra = [(0.0625, ('d', 'd')), (0.03125, ('e', 'e'))]
    Fake.scores.update({('d', 1.0): 0.72, ('d', 2.0): 0.65, ('e', 1.0): 0.60, ('e', 2.0): 0.61})
    best2, n2 = EX.search(extra, mults, None, None, start=best)
    check('search: an added candidate with an equal score does not replace the incumbent', best2[1] == 0.5 and best2[2] == 2.0 and n2 == 4)
    Fake.scores.update({('e', 2.0): 0.7201})
    best3, _ = EX.search(extra, mults, None, None, start=best)
    check('search: a strictly better added candidate replaces the incumbent', best3[1] == 0.03125 and best3[2] == 2.0 and abs(best3[0] - 0.7201) < 1e-15, f'pick {best3[1]}, {best3[2]}')
finally:
    EX.s1.pqk_from_bloch, EX.RB.cv_auc = orig_pqk, orig_cv

# ------------------------------------------------------------------------------------------------ 3. exponential footing versus median power
rs = np.random.RandomState(3)
Fq = rs.uniform(-np.pi, np.pi, size=(300, 8))
Ktr, Kte = RB.bsp_kernel(Fq, Fq[:20], 1.0, 8)
Ke, Ket, g = RB.exp_footing(Ktr, Kte)
evE = np.linalg.eigvalsh((Ke + Ke.T) / 2)
offE = Ke[~np.eye(len(Ke), dtype=bool)]
check('exponential footing exp(-g (1 - K)) is positive semi-definite', float(evE.min()) / float(np.trace(Ke)) > -1e-10, f'min eigenvalue / trace {evE.min() / np.trace(Ke):.2e}')
check('exponential footing has exp(-1) at the median off-diagonal', abs(float(np.median(offE)) - np.exp(-1)) < 1e-9, f'{np.median(offE):.9f}')
negs = []
for t in (0.1, 0.2, 0.3, 0.5):
    Kt_ = Ktr ** t
    negs.append(float(np.linalg.eigvalsh((Kt_ + Kt_.T) / 2).min()) / float(np.trace(Kt_)))
check('median power K ** t (t < 1) of version 1 is not positive semi-definite (negative eigenvalue mass for at least one t)', min(negs) < -1e-4, f'min eigenvalue / trace for t = 0.1, 0.2, 0.3, 0.5: {np.round(negs, 5).tolist()}')

# ------------------------------------------------------------------------------------------------ 4. statistics primitives, taken from the aggregators' own source
def functions_from(path, names):
    src = open(os.path.join(HERE, path)).read()
    tree = ast.parse(src)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            out[node.name] = ast.get_source_segment(src, node)
    return out


NAMES = ('signflip', 'holm', 'ci90')
texts = {p: functions_from(p, NAMES) for p in ('aggregate_b.py', 'aggregate_c12.py', 'aggregate_h2.py')}
for p, d in texts.items():
    check(f'{p} defines {", ".join(NAMES)}', set(d) == set(NAMES), str(sorted(d)))
impls = {}
for p_, d_ in texts.items():
    nsp = {'np': np, 'rng': np.random.RandomState(11)}
    exec('\n\n'.join(d_[n] for n in NAMES), nsp)
    impls[p_] = nsp
rs0 = np.random.RandomState(21)
cases = [rs0.normal(0.2, 1.0, size=m) for m in (1, 2, 5, 9, 12)] + [np.zeros(10), np.ones(8), np.array([0.5]), np.array([0.0, 0.0, 1.0, -1.0, 0.0])]
worst_sf = max(abs(impls[p_]['signflip'](c) - impls['aggregate_h2.py']['signflip'](c)) for p_ in impls for c in cases)
check('signflip gives the same p in the three aggregators (random, constant, zero and single-pair inputs)', worst_sf < 1e-15, f'largest difference {worst_sf:.1e}')
pcases = [rs0.uniform(0, 1, size=k) ** 3 for k in (1, 2, 7, 30, 216)]
worst_h = max(float(np.abs(impls[p_]['holm'](c) - impls['aggregate_h2.py']['holm'](c)).max()) for p_ in impls for c in pcases)
check('holm gives the same adjusted p in the three aggregators', worst_h < 1e-15, f'largest difference {worst_h:.1e}')
ns = {'np': np, 'rng': np.random.RandomState(11)}
exec('\n\n'.join(texts['aggregate_h2.py'][n] for n in NAMES), ns)
signflip, holm, ci90 = ns['signflip'], ns['holm'], ns['ci90']
from scipy import stats  # noqa: E402

rs = np.random.RandomState(5)
worst = 0.0
for m in (6, 8, 10, 12, 14):
    for _ in range(3):
        d = rs.normal(0.3, 1.0, size=m)
        mine = signflip(d)
        ref = float(stats.permutation_test((d,), np.mean, permutation_type='samples', n_resamples=np.inf, alternative='two-sided').pvalue)
        worst = max(worst, abs(mine - ref))
check('exact sign-flip p equals scipy exact permutation test (15 random vectors, 6 to 14 pairs)', worst < 1e-12, f'largest difference {worst:.1e}')
d0 = np.zeros(10)
check('sign-flip p of an all-zero difference is 1', signflip(d0) == 1.0)
check('smallest possible p with 12 pairs is 2 / 2^12', abs(signflip(np.ones(12)) - 2 / 2 ** 12) < 1e-15, f'{signflip(np.ones(12)):.6e}')


def holm_ref(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


worst = 0.0
for _ in range(20):
    p = rs.uniform(0, 1, size=rs.randint(3, 40)) ** 3
    worst = max(worst, float(np.abs(holm(p) - holm_ref(p)).max()))
check('Holm equals the step-down reference (20 random vectors)', worst < 1e-12, f'largest difference {worst:.1e}')
try:
    from statsmodels.stats.multitest import multipletests
    worst = 0.0
    for _ in range(20):
        p = rs.uniform(0, 1, size=rs.randint(3, 40)) ** 3
        worst = max(worst, float(np.abs(holm(p) - multipletests(p, method='holm')[1]).max()))
    check('Holm equals statsmodels multipletests(method="holm")', worst < 1e-12, f'largest difference {worst:.1e}')
except ImportError:
    print('SKIP Holm against statsmodels: statsmodels not installed')
mono = all(np.all(np.diff(holm(p)[np.argsort(p)]) >= -1e-15) and np.all(holm(p) >= p - 1e-15) for p in (rs.uniform(0, 1, 30) for _ in range(10)))
check('Holm is monotone in the p order and never below the raw p', bool(mono))

cover, trials = 0, 300
rr = np.random.RandomState(9)
for _ in range(trials):
    lo, hi = ci90(rr.normal(0.3, 1.0, size=20))
    cover += int(lo <= 0.3 <= hi)
check('90 percent bootstrap interval of a mean of 20 covers the true mean in 80 to 96 percent of 300 trials', 0.80 <= cover / trials <= 0.96, f'{100 * cover / trials:.1f} percent')
fp = np.mean([signflip(np.random.RandomState(100 + i).normal(0, 1.0, size=12)) < 0.05 for i in range(400)])
check('under the null (symmetric noise, 12 pairs) the sign-flip test rejects at 0.05 in 3 to 7 percent of 400 trials', 0.03 <= fp <= 0.07, f'{100 * fp:.1f} percent')

print('\n%d failed' % len(fails) if fails else '\nall tests pass')
sys.exit(1 if fails else 0)
