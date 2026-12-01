"""
qml_exact.stats -- paired statistics over seeds.

Validated in: scripts/aggregate_baselines.py::paired_bootstrap (results/2026-11_baselines, job 27390970),
results/2026-11_balanced_qsvm/aggregate_balanced.py (paired_bootstrap copy + signflip_p), also copied in
results/2026-11_tier3_labels/aggregate_tier3_labels.py.  Convention: a = method of interest (e.g. QSVM),
b = baseline, both aligned on the same seeds; bootstrap with RandomState(42), 10,000 resamples.
"""
import itertools

import numpy as np

BOOTSTRAP_ITERS = 10000
BOOTSTRAP_SEED = 42


def paired_wins(a, b):
    """(wins, ties, losses) of a over b, elementwise."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return int((a > b).sum()), int((a == b).sum()), int((a < b).sum())


def paired_bootstrap(a, b, n_iters=BOOTSTRAP_ITERS, rng=None):
    """Bootstrap of the mean paired delta a - b: delta_mean, delta_std (ddof=1), 95 % percentile CI,
    p_value = fraction of bootstrap means <= 0 (one-sided, a > b).  [scripts/aggregate_baselines.py]"""
    if rng is None:
        rng = np.random.RandomState(BOOTSTRAP_SEED)
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    deltas = a - b
    boot = np.array([np.mean(a[idx] - b[idx]) for idx in (rng.randint(0, n, size=n) for _ in range(n_iters))])
    return {
        'delta_mean': float(np.mean(deltas)),
        'delta_std': float(np.std(deltas, ddof=1)) if n > 1 else float('nan'),
        'ci_low_95': float(np.percentile(boot, 2.5)),
        'ci_high_95': float(np.percentile(boot, 97.5)),
        'p_value': float(np.mean(boot <= 0)),
    }


def signflip_p(a, b):
    """Exact paired sign-flip test on mean(a - b): all 2^n sign assignments (n = 10 -> 1024).
    Returns (p_one_sided a > b, p_two_sided).  [aggregate_balanced.py::signflip_p]"""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    obs = d.mean()
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    null = (signs * d[None, :]).mean(axis=1)
    p_one = float(np.mean(null >= obs - 1e-12))            # H1: a > b
    p_two = float(np.mean(np.abs(null) >= abs(obs) - 1e-12))
    return p_one, p_two


def paired_summary(a, b, n_iters=BOOTSTRAP_ITERS, rng=None):
    """wins/ties/losses, bootstrap CI and p, sign-flip p in one dict."""
    w, t, l = paired_wins(a, b)
    bs = paired_bootstrap(a, b, n_iters, rng)
    p1, p2 = signflip_p(a, b)
    return {'wins': w, 'ties': t, 'losses': l, **bs, 'p_signflip_one_sided': p1, 'p_signflip_two_sided': p2}
