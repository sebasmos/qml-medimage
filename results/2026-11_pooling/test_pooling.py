#!/usr/bin/env python3
"""Unit test of pooling.dl_hk against hand-computed examples.  Usage: python test_pooling.py

Example 1: y = (0, 1, 5), v = (1, 1, 1).
  w = 1 each, mu_FE = 6/3 = 2, Q = 4 + 1 + 9 = 14, df = 2, C = 3 - 3/3 = 2, tau^2 = (14 - 2)/2 = 6.
  w* = 1/7 each, mu = 2, var_DL = 1/(3/7) = 7/3, q = (14/7)/2 = 1, var_HK = 7/3, I^2 = 12/14.
  95% interval: 2 +/- t(0.975, 2) sqrt(7/3) = 2 +/- 4.302653 x 1.527525 = 2 +/- 6.57241.
  Prediction interval: 2 +/- t(0.975, 1) sqrt(6 + 7/3) = 2 +/- 12.706205 x 2.886751 = 2 +/- 36.6797.
Example 2: y = (0, 2), v = (1, 3).
  w = (1, 1/3), mu_FE = (2/3)/(4/3) = 0.5, Q = 0.25 + 2.25/3 = 1 = df, tau^2 = 0.
  mu = 0.5, var_DL = 3/4, q = 1, 95% interval 0.5 +/- 12.706205 x 0.866025 = 0.5 +/- 11.00390.
Example 3: y = (0, 1), v = (1, 1).
  mu_FE = 0.5, Q = 0.5 < df = 1, tau^2 = 0 (truncated), var_DL = 1/2, q = 0.5,
  var_HK = 0.25 (se 0.5), modified var = max(1, q) x 1/2 = 0.5 (se 0.707107), I^2 = 0.
Example 4: y = (0, 4), v = (1, 3).
  w = (1, 1/3), sum 4/3, mu_FE = 1, Q = 1 + 9/3 = 4, C = 4/3 - (10/9)/(4/3) = 1/2, tau^2 = 3/(1/2) = 6.
  w* = (1/7, 1/9), sum 16/63, mu = (4/9)(63/16) = 1.75, var_DL = 63/16 = 3.9375,
  q = 1.75^2/7 + 2.25^2/9 = 0.4375 + 0.5625 = 1, I^2 = 3/4.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from pooling import dl_hk, t_interval, reading


def close(a, b, tol=1e-9):
    assert abs(a - b) <= tol, (a, b)


def test_ex1():
    r = dl_hk([0, 1, 5], [1, 1, 1])
    close(r["mu_fe"], 2); close(r["Q"], 14); close(r["tau2"], 6); close(r["mu"], 2)
    close(r["se_dl"], (7 / 3) ** 0.5); close(r["q_hk"], 1); close(r["se_hk"], (7 / 3) ** 0.5)
    close(r["se_hkm"], (7 / 3) ** 0.5); close(r["I2"], 12 / 14)
    close(r["hi_hk"] - 2, 6.57241, 1e-4); close(2 - r["lo_hk"], 6.57241, 1e-4)
    close(r["pi_hi"] - 2, 36.6797, 1e-3)
    close(r["hi_dl"] - 2, 1.959964 * (7 / 3) ** 0.5, 1e-5)


def test_ex2():
    r = dl_hk([0, 2], [1, 3])
    close(r["mu_fe"], 0.5); close(r["Q"], 1); close(r["tau2"], 0); close(r["mu"], 0.5)
    close(r["se_dl"], 0.75 ** 0.5); close(r["q_hk"], 1)
    close(r["hi_hk"] - 0.5, 11.00390, 1e-4)


def test_ex3():
    r = dl_hk([0, 1], [1, 1])
    close(r["Q"], 0.5); close(r["tau2"], 0); close(r["q_hk"], 0.5); close(r["I2"], 0)
    close(r["se_hk"], 0.5); close(r["se_hkm"], 0.5 ** 0.5)
    assert r["hi_hkm"] > r["hi_hk"]


def test_ex4():
    r = dl_hk([0, 4], [1, 3])
    close(r["mu_fe"], 1); close(r["Q"], 4); close(r["tau2"], 6); close(r["mu"], 1.75)
    close(r["se_dl"], 3.9375 ** 0.5); close(r["q_hk"], 1); close(r["I2"], 0.75)


def test_helpers():
    m, sd, lo, hi = t_interval([1, 2, 3])        # mean 2, sd 1, se 0.57735, t(0.975, 2) = 4.302653
    close(m, 2); close(sd, 1); close(hi - 2, 4.302653 / 3 ** 0.5, 1e-5)
    m, sd, lo, hi = t_interval([1, 2, 3], ratio=2 / 3)   # se = sqrt(1/3 + 2/3) = 1
    close(hi - 2, 4.302653, 1e-5)
    assert reading(-0.01, 0.01) == "inside 0.02"
    assert reading(-0.03, 0.01) == "inside 0.05, not inside 0.02"
    assert reading(-0.06, 0.01) == "not inside 0.05"
    assert reading(0.001, 0.01) == "inside 0.02; interval above zero"
    assert reading(-0.02, 0.0) == "inside 0.05, not inside 0.02"      # a bound on the margin is not inside


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); n += 1; print("ok", name)
    print(f"{n} tests passed")
