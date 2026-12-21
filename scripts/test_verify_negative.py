#!/usr/bin/env python3
"""36-case adversarial negative-control suite for scripts/verify_luscher_ymqm.py.
Every corruption attack must fail closed with VerificationError under `python3 -B -O`."""
from __future__ import annotations

import copy
import json
import pathlib
import sys
from fractions import Fraction

import flint

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import verify_luscher_ymqm as vy

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main() -> int:
    flint.ctx.dps = vy.ARB_DPS
    cert_path = ROOT / "certs" / "luscher_su2_3mat_R40_cert.json"
    base_cert = json.loads(cert_path.read_text(encoding="utf-8"))

    # Precompute a small real sector (0^+, N<=12) for live operator mutation tests
    basis0, degs0, H0 = vy.build_sector_arb(0, 0, 12, dps=vy.ARB_DPS)
    L0, _, _ = vy.build_bazley_L(H0, degs0, 8, "0+_neg")

    passed = 0

    def run(name: str, fn) -> None:
        nonlocal passed
        try:
            fn()
        except vy.VerificationError:
            passed += 1
            return
        raise AssertionError(f"Negative control {name} FAILED to raise VerificationError!")

    # 1-6: Rump Sylvester congruence structural & soundness attacks
    run("01_rump_empty_matrix", lambda: vy.arb_rump_certify_inertia(flint.arb_mat(0, 0, []), 0, "t1"))
    run("02_rump_nonsquare", lambda: vy.arb_rump_certify_inertia(flint.arb_mat(2, 3, [1, 0, 0, 0, 1, 0]), 0, "t2"))
    run("03_rump_negative_k", lambda: vy.arb_rump_certify_inertia(flint.arb_mat([[1, 0], [0, 1]]), -1, "t3"))
    run("04_rump_k_gt_n", lambda: vy.arb_rump_certify_inertia(flint.arb_mat([[1, 0], [0, 1]]), 3, "t4"))
    run("05_rump_asymmetric_matrix", lambda: vy.arb_rump_certify_inertia(flint.arb_mat([[2, 1], [0, 2]]), 0, "t5"))
    run("06_rump_zero_eigenvalue", lambda: vy.arb_rump_certify_inertia(flint.arb_mat([[1, 0], [0, 0]]), 0, "t6"))

    # 7-12: Rump congruence interval-ball and wrong-inertia attacks
    run("07_rump_wrong_k_on_spd", lambda: vy.arb_rump_certify_inertia(flint.arb_mat([[2, 0], [0, 3]]), 1, "t7"))
    run("08_rump_wrong_k_on_indef", lambda: vy.arb_rump_certify_inertia(flint.arb_mat([[-2, 0], [0, 3]]), 0, "t8"))
    run("09_rump_zero_containing_diag", lambda: vy.arb_rump_certify_inertia(flint.arb_mat([[flint.arb(0, 0.5), 0], [0, 2]]), 0, "t9"))
    run("10_rump_zero_containing_offdiag", lambda: vy.arb_rump_certify_inertia(flint.arb_mat([[1, flint.arb(0, 2)], [flint.arb(0, 2), 1]]), 0, "t10"))
    run("11_rump_wide_ball_breaks_norm_lt_1", lambda: vy.arb_rump_certify_inertia(flint.arb_mat([[flint.arb(1, 1.2), 0], [0, flint.arb(1, 1.2)]]), 0, "t11"))
    run("12_rump_near_singular_wide_rad", lambda: vy.arb_rump_certify_inertia(flint.arb_mat([[flint.arb(1e-6, 1e-5), 0], [0, 1]]), 0, "t12"))

    # 13-18: Real H_3 / Bazley L_R shift-threshold violations on 0^+ (N<=12)
    run("13_H0_false_below_ground", lambda: vy.arb_rump_certify_inertia(vy.shift_matrix(H0, Fraction(40, 10)), 1, "t13"))
    run("14_H0_false_zero_below_5", lambda: vy.arb_rump_certify_inertia(vy.shift_matrix(H0, Fraction(5, 1)), 0, "t14"))
    run("15_H0_false_two_below_5", lambda: vy.arb_rump_certify_inertia(vy.shift_matrix(H0, Fraction(5, 1)), 2, "t15"))
    run("16_L0_false_zero_below_5", lambda: vy.arb_rump_certify_inertia(vy.shift_matrix(L0, Fraction(5, 1)), 0, "t16"))
    run("17_H0_corrupted_asymmetry", lambda: vy.arb_rump_certify_inertia(
        flint.arb_mat(H0.nrows(), H0.ncols(), [H0[i, j] + (flint.arb(1) if (i == 0 and j == 1) else flint.arb(0)) for i in range(H0.nrows()) for j in range(H0.ncols())]),
        0, "t17"))
    run("18_G_not_spd_bad_tail", lambda: vy.arb_rump_certify_inertia(vy.shift_matrix(H0, Fraction(10, 1)), 0, "t18"))

    # 19-24: Invariant calculus & Cartesian cross-check tamper attacks
    def tamper_gamma():
        orig = vy.GAMMA_TABLE[(1, 1)]
        vy.GAMMA_TABLE[(1, 1)] = [((1, 1, 0, 0, 0, 0), 4), ((0, 0, 1, 0, 0, 0), 11)]  # 12 -> 11
        try:
            vy.verify_cartesian_crosscheck()
        finally:
            vy.GAMMA_TABLE[(1, 1)] = orig

    run("19_tamper_gamma_e2_e2", tamper_gamma)

    def tamper_delta_e1():
        orig = vy.delta_gen
        vy.delta_gen = lambda idx, eps: [((0, 0, 0, 0, 0, 0), 17 + 12 * eps)] if idx == 0 else orig(idx, eps)
        try:
            vy.verify_cartesian_crosscheck()
        finally:
            vy.delta_gen = orig

    run("20_tamper_delta_e1", tamper_delta_e1)

    def tamper_delta_B():
        orig = vy.delta_gen
        vy.delta_gen = lambda idx, eps: [((0, 0, 0, 1, 0, 0), 21 + 8 * eps)] if idx == 4 else orig(idx, eps)
        try:
            vy.verify_cartesian_crosscheck()
        finally:
            vy.delta_gen = orig

    run("21_tamper_delta_B", tamper_delta_B)

    def tamper_odd_parity_D():
        orig = vy.delta_gen
        vy.delta_gen = lambda idx, eps: [((0, 0, 0, 0, 0, 0), 18 + 10 * eps)] if idx == 0 else orig(idx, eps)
        try:
            vy.verify_cartesian_crosscheck()
        finally:
            vy.delta_gen = orig

    run("22_tamper_odd_parity_D", tamper_odd_parity_D)

    def tamper_gamma_e2_A():
        orig = vy.GAMMA_TABLE[(1, 3)]
        vy.GAMMA_TABLE[(1, 3)] = [((0, 0, 0, 0, 1, 0), -3), ((1, 0, 0, 1, 0, 0), 4)]
        try:
            vy.verify_cartesian_crosscheck()
        finally:
            vy.GAMMA_TABLE[(1, 3)] = orig

    run("23_tamper_gamma_e2_A", tamper_gamma_e2_A)

    def invalid_gen_idx():
        vy.delta_gen(9, 0)

    run("24_invalid_gen_idx", invalid_gen_idx)

    # 25-30: Production stored-certificate validator attacks (calls validate_stored_certificate directly!)
    def cert_tamper_e0():
        c = copy.deepcopy(base_cert)
        c["enclosures"]["E0_0pp"]["lo_scaled_1e8"] += 1
        vy.validate_stored_certificate(c, base_cert)

    run("25_cert_tamper_E0_lo", cert_tamper_e0)

    def cert_tamper_e1():
        c = copy.deepcopy(base_cert)
        c["enclosures"]["E1_2pp"]["hi_scaled_1e8"] -= 1
        vy.validate_stored_certificate(c, base_cert)

    run("26_cert_tamper_E1_hi", cert_tamper_e1)

    def cert_tamper_e6():
        c = copy.deepcopy(base_cert)
        c["enclosures"]["E6_0pp_star"]["lo_scaled_1e8"] += 1
        vy.validate_stored_certificate(c, base_cert)

    run("27_cert_tamper_E6_lo", cert_tamper_e6)

    def cert_tamper_tail_level():
        c = copy.deepcopy(base_cert)
        c["tail_level"] = 8
        vy.validate_stored_certificate(c, base_cert)

    run("28_cert_tamper_tail_level", cert_tamper_tail_level)

    def cert_tamper_total_count():
        c = copy.deepcopy(base_cert)
        c["total_certified_eigenvalues_below_13_2"] = 6
        vy.validate_stored_certificate(c, base_cert)

    run("29_cert_tamper_total_count", cert_tamper_total_count)

    def cert_tamper_sector_count():
        c = copy.deepcopy(base_cert)
        c["sectors"]["4+"]["N_H_below_13_2_ub"] = 1
        vy.validate_stored_certificate(c, base_cert)

    run("30_cert_tamper_sector_4p", cert_tamper_sector_count)

    # 31-36: Outward rounding, Arb precision, and J=1 empty invariant checks
    run("31_outward_bad_digits_neg", lambda: vy.format_outward_interval(100, 200, 8, -1))
    run("32_outward_bad_digits_gt_scale", lambda: vy.format_outward_interval(100, 200, 8, 9))

    def inward_truncation_tamper():
        orig = vy.format_outward_interval

        def bad_trunc(lo_s: int, hi_s: int, scale_exp: int = 8, digits: int = 6):
            step = 10 ** (scale_exp - digits)
            lo_d = lo_s // step
            hi_d = hi_s // step  # inward-truncated upper bound!
            p10 = 10**digits
            return f"{lo_d // p10}.{lo_d % p10:0{digits}d}", f"{hi_d // p10}.{hi_d % p10:0{digits}d}"

        vy.format_outward_interval = bad_trunc
        try:
            vy.verify_figure_outward_enclosures(base_cert)
        finally:
            vy.format_outward_interval = orig

    run("33_figure_inward_truncation_tamper", inward_truncation_tamper)

    def low_arb_dps():
        old = vy.ARB_DPS
        vy.ARB_DPS = 20
        try:
            vy.run_certification(ROOT, write_cert=False)
        finally:
            vy.ARB_DPS = old
            flint.ctx.dps = old

    run("34_low_arb_dps_guard", low_arb_dps)

    # 35. Per-row Rump Arb counterexample (row 0 ball reaches 1, row 1 is strictly < 1)
    def rump_per_row_counterexample():
        flint.ctx.dps = 80
        p = flint.ctx.prec
        h = flint.arb(2) ** (-p)
        r = flint.arb(1, 0.25).rad()
        # Diagonal matrix whose row 0 has residual ball touching 1 and row 1 has residual < 1
        m_bad = flint.arb_mat([[flint.arb(1, float(1 - r + h) + 0.25), 0], [0, flint.arb(1, 0.01)]])
        vy.arb_rump_certify_inertia(m_bad, 0, "t35")

    run("35_rump_per_row_counterexample", rump_per_row_counterexample)

    def non_real_fischer():
        vy._p9_fischer({(0,) * 9: (1, 0)}, {(0,) * 9: (0, 1)})

    run("36_non_real_fischer_guard", non_real_fischer)

    # 37. C^2 syzygy sign-flip mutation caught by verify_cartesian_crosscheck()
    def c2_syzygy_sign_flip():
        orig = vy.C2_SYZYGY[0]
        vy.C2_SYZYGY[0] = (orig[0], -orig[1])
        try:
            vy.verify_cartesian_crosscheck()
        finally:
            vy.C2_SYZYGY[0] = orig

    run("37_c2_syzygy_sign_flip", c2_syzygy_sign_flip)

    print(f"[PASS] All {passed}/37 negative-control corruption attacks rejected with VerificationError.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
