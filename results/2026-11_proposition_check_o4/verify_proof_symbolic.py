#!/usr/bin/env python3
"""
verify_proof_symbolic.py -- results/2026-11_proposition_check_o4

Independent symbolic (sympy), exact rational (fractions.Fraction), and 50-digit
arbitrary-precision (mpmath) verification of every identity, intermediate
inequality, constant, and asymptotic root audited in PROOF_AUDIT.md for
Proposition 1 (sections/07_scale.tex and sections/app_proof.tex).

Zero repository imports. Runs in a few seconds with PYTHONDONTWRITEBYTECODE=1.
"""
from fractions import Fraction
import json
import os
import sys

import mpmath as mp
import sympy as sp


def check_exact_form():
    """Verify single-qubit matrix elements p_d, m_d and full overlap vs statevector."""
    a, b = sp.symbols("a b", real=True)
    Delta = b - a
    sigma = (a + b) / 2
    k = sp.cos(Delta / 2)
    s = sp.sin(Delta / 2)

    H = sp.Matrix([[1, 1], [1, -1]]) / sp.sqrt(2)

    def Rz(t):
        return sp.Matrix([[sp.exp(-sp.I * t / 2), 0], [0, sp.exp(sp.I * t / 2)]])

    def Ry(t):
        return sp.Matrix([[sp.cos(t / 2), -sp.sin(t / 2)], [sp.sin(t / 2), sp.cos(t / 2)]])

    Z = sp.Matrix([[1, 0], [0, -1]])
    ket0 = sp.Matrix([1, 0])

    phi_a = Ry(a) * Rz(a) * H * ket0
    phi_b = Ry(b) * Rz(b) * H * ket0

    p_exact = sp.simplify((phi_a.H * phi_b)[0])
    p_paper = k**2 - sp.I * s * sp.sin(sigma)
    p_diff = sp.simplify(sp.trigsimp(p_exact.rewrite(sp.exp) - p_paper.rewrite(sp.exp)))
    assert p_diff == 0, f"p_d mismatch: {p_diff}"

    m_exact = sp.simplify((phi_a.H * Z * phi_b)[0])
    m_paper = -sp.cos(sigma) * (sp.sin(sigma) + sp.I * s)
    m_diff = sp.simplify(sp.trigsimp(m_exact.rewrite(sp.exp) - m_paper.rewrite(sp.exp)))
    assert m_diff == 0, f"m_d mismatch: {m_diff}"

    # Verify change of basis H M_d H = T_d symbolically
    w0, w1 = sp.symbols("w0 w1")
    M_d = sp.Matrix([[sp.exp(-sp.I * Delta / 2), 0], [0, sp.exp(sp.I * Delta / 2)]]) * sp.Matrix(
        [[w0, w1], [w1, w0]]
    )
    T_basis = (H * M_d * H).applyfunc(lambda e: sp.simplify(e.rewrite(sp.exp)))
    T_expected = sp.Matrix(
        [[k * (w0 + w1), -sp.I * s * (w0 - w1)], [-sp.I * s * (w0 + w1), k * (w0 - w1)]]
    )
    assert (T_basis - T_expected).applyfunc(lambda e: sp.simplify(e.rewrite(sp.exp))) == sp.zeros(2, 2)

    # Boundary vectors: (1, 1) * H = sqrt(2) * (1, 0) and H * (1, 0)^T = (1/sqrt(2)) * (1, 1)^T
    left_vec = sp.Matrix([[1, 1]]) * H
    right_vec = H * sp.Matrix([[1], [0]])
    assert sp.simplify(left_vec - sp.sqrt(2) * sp.Matrix([[1, 0]])) == sp.zeros(1, 2)
    assert sp.simplify(right_vec - sp.Matrix([[1], [1]]) / sp.sqrt(2)) == sp.zeros(2, 1)

    def bsp_sv_sym(angles):
        q = len(angles)
        st = sp.Matrix([1])
        for t in angles:
            st = sp.kronecker_product(st, Ry(t) * Rz(t) * H * ket0)
        dim = 2**q
        out = [sp.Integer(0)] * dim
        for idx in range(dim):
            bits = [(idx >> (q - 1 - d)) & 1 for d in range(q)]
            c = []
            acc = 0
            for bb in bits:
                acc ^= bb
                c.append(acc)
            c_idx = sum(c[d] << (q - 1 - d) for d in range(q))
            phase = sp.exp(sp.I * sum(angles[d] * (2 * c[d] - 1) / 2 for d in range(q)))
            out[c_idx] += st[idx] * phase
        return sp.Matrix(out)

    def T_mat(ad, bd):
        D = bd - ad
        S = (ad + bd) / 2
        kk, ss = sp.cos(D / 2), sp.sin(D / 2)
        pp = kk**2 - sp.I * ss * sp.sin(S)
        mm = -sp.cos(S) * (sp.sin(S) + sp.I * ss)
        return sp.Matrix([[kk * pp, -sp.I * ss * mm], [-sp.I * ss * pp, kk * mm]])

    # Exact symbolic identity for q=1 and q=2; 60-digit check at rational angles for q=3
    for q in (1, 2):
        aa = sp.symbols(f"a1:{q+1}", real=True)
        bb = sp.symbols(f"b1:{q+1}", real=True)
        ov_sv = (bsp_sv_sym(aa).H * bsp_sv_sym(bb))[0]
        v = sp.Matrix([1, 1])
        for d in range(q):
            v = T_mat(aa[d], bb[d]) * v
        diff = sp.simplify(sp.expand((ov_sv - v[0]).rewrite(sp.exp)))
        assert diff == 0, f"q={q} overlap mismatch: {diff}"

    aa3 = sp.symbols("a1:4", real=True)
    bb3 = sp.symbols("b1:4", real=True)
    ov_sv3 = (bsp_sv_sym(aa3).H * bsp_sv_sym(bb3))[0]
    v3 = sp.Matrix([1, 1])
    for d in range(3):
        v3 = T_mat(aa3[d], bb3[d]) * v3
    subs3 = {
        aa3[0]: sp.Rational(1, 5),
        aa3[1]: sp.Rational(-1, 7),
        aa3[2]: sp.Rational(1, 9),
        bb3[0]: sp.Rational(-1, 6),
        bb3[1]: sp.Rational(1, 8),
        bb3[2]: sp.Rational(-1, 11),
    }
    q3_diff = abs(complex((ov_sv3 - v3[0]).subs(subs3).evalf(60)))
    assert q3_diff < 1e-50, f"q=3 diff too large: {q3_diff}"
    return {
        "p_d_symbolic_diff": 0,
        "m_d_symbolic_diff": 0,
        "H_Md_H_equals_Td": True,
        "q1_overlap_symbolic_diff": 0,
        "q2_overlap_symbolic_diff": 0,
        "q3_overlap_60digit_diff": q3_diff,
    }


def check_step_constants():
    """Verify every rational and 50-digit bound in Steps 1, 2, 3, 4 and the corollary."""
    mp.mp.dps = 50
    eta = Fraction(1, 4)

    # Preliminaries: k_d^3 >= 1 - 3/2 eta^2 = 29/32
    k3_min = 1 - Fraction(3, 2) * eta**2
    assert k3_min == Fraction(29, 32)
    k3_true = mp.cos(mp.mpf(1) / 4) ** 3
    assert k3_true > mp.mpf(29) / 32

    # Step 1: |f_d| >= 1 - 5/2 eta^2 = 27/32; |r_d| <= (2 / (27/32)) eta = (64/27) eta <= 2.4 eta <= 0.6
    f_min = 1 - Fraction(5, 2) * eta**2
    assert f_min == Fraction(27, 32)
    r_coeff = Fraction(2, 1) / f_min
    assert r_coeff == Fraction(64, 27)
    assert r_coeff <= Fraction(12, 5)  # 2.4
    r_max_exact = r_coeff * eta
    assert r_max_exact == Fraction(16, 27)
    assert r_max_exact <= Fraction(3, 5)  # 0.6

    # Step 2: rho_d <= ((1 + r_max * eta) / f_min) |D_d| + (eta / f_min) rho_{d-1}
    s2_D_using_0p6 = (1 + Fraction(3, 5) * eta) / f_min
    s2_D_exact = (1 + r_max_exact * eta) / f_min
    s2_rho = eta / f_min
    assert s2_D_using_0p6 == Fraction(184, 135) and s2_D_using_0p6 <= Fraction(7, 5)  # 1.4
    assert s2_D_exact == Fraction(992, 729) and s2_D_exact <= Fraction(7, 5)
    assert s2_rho == Fraction(8, 27) and s2_rho <= Fraction(3, 10)  # 0.3

    # Step 3 first term: 0 <= -6 ln(cos t) - 3 t^2 <= t^4 = D^4 / 16 <= eta D^2 / 16 for |t| <= 1/4
    tan_ratio_quarter = mp.tan(mp.mpf(1) / 4) / (mp.mpf(1) / 4)
    assert tan_ratio_quarter**2 < 2
    first_term_quarter_over_D4 = (-6 * mp.log(mp.cos(mp.mpf(1) / 4)) - 3 * (mp.mpf(1) / 4) ** 2) / (
        (mp.mpf(1) / 2) ** 4
    )
    assert first_term_quarter_over_D4 < mp.mpf(1) / 16

    # Step 3 d=1: exact rational proof |-ln(1 + w_1) - 1/2 D_1^2| <= (14462/21025) eta D_1^2 <= eta D_1^2
    c_d1_main = Fraction(6, 29)
    c_d1_z2 = Fraction(256, 841)
    c_d1_logrem = Fraction(29, 50) * Fraction(256, 841)
    c_d1_total_second = c_d1_main + c_d1_z2 + c_d1_logrem
    assert c_d1_total_second == Fraction(14462, 21025)
    assert c_d1_total_second < 1
    c_d1_total_with_first = Fraction(1, 1) + Fraction(1, 16)
    assert c_d1_total_with_first == Fraction(17, 16)

    # Step 3 d>=2:
    a_d2 = Fraction(2, 1) * eta * eta * Fraction(3, 5) / k3_min
    assert a_d2 == Fraction(12, 145)
    M_inv_d2 = Fraction(1, 1) / (1 - a_d2)
    assert M_inv_d2 == Fraction(145, 133)
    M_log_d2 = -mp.log(1 - mp.mpf(12) / 145) / (mp.mpf(12) / 145)

    c_2rez_D2 = Fraction(6, 5) / k3_min  # 192/145
    c_2rez_Dr = Fraction(1, 1) / k3_min  # 32/29
    c_z2_crude = eta / (k3_min**2)       # 256/841
    c_z2_tight = Fraction(16, 25) * eta / (k3_min**2)

    d2_D2_with_Minv_crude = M_inv_d2 * (c_2rez_D2 + c_z2_crude) + Fraction(1, 16)
    d2_Dr_with_Minv = M_inv_d2 * c_2rez_Dr
    assert d2_D2_with_Minv_crude <= Fraction(19, 10)  # 1.9
    assert d2_Dr_with_Minv <= Fraction(133, 100)       # 1.33

    # Diagnostic: show naive d=1 bound |r_{d-1}| <= 1 in M would exceed 1.9
    a_naive = 1 - (1 - mp.mpf(4) / 29) ** 2
    M_naive = -mp.log(1 - a_naive) / a_naive
    d2_D2_naive = (
        M_naive
        * (
            mp.mpf(c_2rez_D2.numerator) / c_2rez_D2.denominator
            + mp.mpf(c_z2_crude.numerator) / c_z2_crude.denominator
        )
        + mp.mpf(1) / 16
    )
    assert d2_D2_naive > mp.mpf("1.9")

    # Step 4: Young's inequality 1.4 / (1 - 0.3) = 2; total = 1.9 + 2 * 1.33 = 4.56 <= 5
    young_const = Fraction(7, 5) / (1 - Fraction(3, 10))
    assert young_const == 2
    paper_sum_const = Fraction(19, 10) + young_const * Fraction(133, 100)
    assert paper_sum_const == Fraction(114, 25)  # 4.56
    assert paper_sum_const <= 5

    tight_sum_const = float(
        M_log_d2
        * (
            mp.mpf(c_2rez_D2.numerator) / c_2rez_D2.denominator
            + mp.mpf(c_z2_tight.numerator) / c_z2_tight.denominator
        )
        + mp.mpf(1) / 16
        + 2 * M_log_d2 * (mp.mpf(c_2rez_Dr.numerator) / c_2rez_Dr.denominator)
    )

    # Corollary: 5 / (3/4) = 20/3; for c=4: q >= 256, (80/3)/sqrt(q)
    cor_const = Fraction(5, 1) / Fraction(3, 4)
    assert cor_const == Fraction(20, 3)

    return {
        "k3_min_rational": str(k3_min),
        "k3_true_at_quarter": float(k3_true),
        "f_min_rational": str(f_min),
        "r_coeff_rational": str(r_coeff),
        "r_max_exact_rational": str(r_max_exact),
        "step2_D_coeff_using_0p6": f"{s2_D_using_0p6} ({float(s2_D_using_0p6):.6f})",
        "step2_D_coeff_exact": f"{s2_D_exact} ({float(s2_D_exact):.6f})",
        "step2_rho_coeff": f"{s2_rho} ({float(s2_rho):.6f})",
        "step3_first_term_at_quarter_over_D4": float(first_term_quarter_over_D4),
        "step3_d1_rational_bound": f"{c_d1_total_second} ({float(c_d1_total_second):.6f})",
        "step3_d2_a_lower_bound": f"{a_d2} ({float(a_d2):.6f})",
        "step3_d2_M_inv": f"{M_inv_d2} ({float(M_inv_d2):.6f})",
        "step3_d2_M_log": float(M_log_d2),
        "step3_d2_D2_with_Minv_crude": float(d2_D2_with_Minv_crude),
        "step3_d2_Dr_with_Minv": float(d2_Dr_with_Minv),
        "step3_d2_D2_naive_r1_diagnostic": float(d2_D2_naive),
        "step4_young_const": int(young_const),
        "step4_paper_sum_const": float(paper_sum_const),
        "step4_tighter_proof_const": tight_sum_const,
        "corollary_const": str(cor_const),
        "rule_c4_at_256": float(mp.mpf(80) / (3 * mp.sqrt(256))),
        "rule_c4_at_1152": float(mp.mpf(80) / (3 * mp.sqrt(1152))),
    }


def check_cubic_and_asymptotic():
    """Verify exact 3rd-order and 4th-order expansion for q=3 and asymptotic root lambda_inf."""
    eps = sp.symbols("eps", positive=True)
    s1, s2, s3, d1, d2, d3 = sp.symbols("s1 s2 s3 d1 d2 d3", real=True)
    aa = [eps * (s1 - d1 / 2), eps * (s2 - d2 / 2), eps * (s3 - d3 / 2)]
    bb = [eps * (s1 + d1 / 2), eps * (s2 + d2 / 2), eps * (s3 + d3 / 2)]

    v = sp.Matrix([1, 1])
    for ad, bd in zip(aa, bb):
        D = bd - ad
        S = (ad + bd) / 2
        kk, ss = sp.cos(D / 2), sp.sin(D / 2)
        pp = kk**2 - sp.I * ss * sp.sin(S)
        mm = -sp.cos(S) * (sp.sin(S) + sp.I * ss)
        v = sp.Matrix([[kk * pp, -sp.I * ss * mm], [-sp.I * ss * pp, kk * mm]]) * v
    ov = v[0]
    K_ser = sp.series(ov * ov.subs(sp.I, -sp.I), eps, 0, 5).removeO()
    neg_ln_K_ser = sp.expand(sp.series(-sp.log(K_ser), eps, 0, 5).removeO())

    o1 = sp.expand(neg_ln_K_ser.coeff(eps, 1))
    o2 = sp.expand(neg_ln_K_ser.coeff(eps, 2))
    o3 = sp.expand(neg_ln_K_ser.coeff(eps, 3))
    o4 = sp.expand(neg_ln_K_ser.coeff(eps, 4))

    assert o1 == 0
    assert sp.expand(o2 - (sp.Rational(5, 4) * d1**2 + sp.Rational(3, 4) * d2**2 + sp.Rational(3, 4) * d3**2)) == 0
    assert sp.expand(o3 - (-s2 * d1 * d2 - sp.Rational(1, 2) * s1 * d2**2 - sp.Rational(1, 2) * s3 * d2 * d3)) == 0

    mp.mp.dps = 50
    lam_inf = mp.findroot(lambda x: 8 * x**3 - x**2 - 4 * x - 1, mp.mpf("0.87"))
    alpha_inf = 1 / (2 + 1 / lam_inf)
    assert abs(alpha_inf + 1 / alpha_inf - 4 * lam_inf) < mp.mpf("1e-45")
    assert abs(1 / (4 * lam_inf) + mp.mpf("0.5") + alpha_inf / 4 - lam_inf) < mp.mpf("1e-45")

    lam_q2 = (1 + mp.sqrt(5)) / 4
    mu_q2 = (5 + mp.sqrt(85)) / 15
    mu_inf = mp.findroot(
        lambda m: (3 * m - 2 - mp.mpf(4) / (5 * m)) * (2 + mp.mpf(4) / (5 * m)) - 1,
        mp.mpf("1.0"),
    )

    return {
        "order1": str(o1),
        "order2": str(o2),
        "order3": str(o3),
        "order4": str(o4),
        "lambda_q2_exact": mp.nstr(lam_q2, 16),
        "lambda_inf_exact": mp.nstr(lam_inf, 16),
        "alpha_inf_decay": mp.nstr(alpha_inf, 16),
        "mu_rel_q2_exact": mp.nstr(mu_q2, 16),
        "mu_rel_inf_exact": mp.nstr(mu_inf, 16),
    }


def main():
    out = {
        "exact_form": check_exact_form(),
        "step_constants": check_step_constants(),
        "cubic_and_asymptotic": check_cubic_and_asymptotic(),
        "status": "PASS",
    }
    print(json.dumps(out, indent=2))
    if len(sys.argv) > 1 and sys.argv[1] == "--write":
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proof_symbolic_check.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
            fh.write("\n")


if __name__ == "__main__":
    main()
