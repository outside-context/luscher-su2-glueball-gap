#!/usr/bin/env python3
"""Fail-closed Arb interval verifier for 3-Matrix SU(2) Spatially Constant (Luscher Zero-Mode)
Yang-Mills Quantum Mechanics:
  H_3 = (1/2) sum_{i=1}^3 (-Delta_{x_i}) + (1/2) sum_{1<=i<j<=3} |x_i x x_j|^2
  on H_phys = L^2(R^{3x3})^{SO(3)_color}.

Certifies:
  1. Independent 9-variable Cartesian Bargmann cross-check of the 6-generator invariant
     calculus (Delta_Y, Gamma, C^2 syzygy, H_3, and Fischer Gram matrix S) on 0^+ and 2^+.
  2. Exact rational symmetry S @ C_H == (S @ C_H)^T on every sector.
  3. Rigorous 80-digit Arb shell-by-shell Cholesky orthonormalization and Rump Sylvester
     congruence inertia (R^T M R = J_k - E with ||E||_inf < 1 for symmetric M => n_-(M) = k)
     across all 16 finite (J, P) blocks (J in {0, 2, 3, 4, 5, 6, 7, 8}, P in {+, -}),
     with J = 1^+- identically empty (Klein-four stabilizer) and J >= 9 excluded analytically
     above 13/2 = 6.50 via rotationally-averaged 9D radial Hardy bound.
  4. Exact spectral count rank(1_{(-inf, 13/2]}(H_3)) = 7 with representation content
     V_0^+ (+) V_2^+ (+) V_0^+, rigorous two-sided enclosures for E_0(0^++), E_1(2^++),
     E_6(0^++*), Delta_{2^++}, Delta_{0^++*}, and glueball ratio m(0^++*)/m(2^++) > 1.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from fractions import Fraction
from typing import Any

import flint
import numpy as np
import scipy.linalg as la


class VerificationError(RuntimeError):
    """Fail-closed exception raised on any verification failure."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


# Global verification parameters
ARB_DPS = 80
SCALE_EXP = 8
SCALE_INT = 10**SCALE_EXP
TAIL_LEVEL = 7          # D = 7*(I - P_19); at N >= 20, sqrt(9/8*(2N+9/2)) >= sqrt(50.0625) = 7.0755 > 7
TAIL_START = 20
THRESHOLD_E7 = Fraction(13, 2)  # 6.50; analytic 9D Hardy at J >= 9 gives >= (243/128 * 12.5^2)^(1/3) = 6.669 > 6.50

# Sector cutoffs R (full basis extends to N_max = R + 4):
# Core sectors 0^+ and 2^+ use R = 40 (N <= 44) for sharp two-sided enclosures;
# all 14 exclusion sectors use adaptive R in {24, 26, 28} sufficient to certify n_-(L_R - 13/2*I) = 0.
SECTOR_CUTOFFS: list[tuple[int, int, int]] = [
    (0, 0, 40),   # 0^+ (0^++ vacuum and 0^++* excited scalar)
    (2, 0, 40),   # 2^+ (2^++ 5-fold tensor glueball)
    (0, 1, 26),   # 0^-
    (2, 1, 24),   # 2^-
    (3, 0, 24),   # 3^+
    (3, 1, 24),   # 3^-
    (4, 0, 28),   # 4^+
    (4, 1, 24),   # 4^-
    (5, 0, 24),   # 5^+
    (5, 1, 24),   # 5^-
    (6, 0, 28),   # 6^+
    (6, 1, 24),   # 6^-
    (7, 0, 24),   # 7^+
    (7, 1, 24),   # 7^-
    (8, 0, 26),   # 8^+
    (8, 1, 24),   # 8^-
]

# Exact C^2 syzygy: C^2 = -B^3 + 2 e1 A B^2 - e1^2 A^2 B - e2 A^2 B + e1 e2 A^3 - e3 A^3
C2_SYZYGY: list[tuple[tuple[int, ...], int]] = [
    ((0, 0, 0, 0, 3, 0), -1),
    ((1, 0, 0, 1, 2, 0), 2),
    ((2, 0, 0, 2, 1, 0), -1),
    ((0, 1, 0, 2, 1, 0), -1),
    ((1, 1, 0, 3, 0, 0), 1),
    ((0, 0, 1, 3, 0, 0), -1),
]

GAMMA_TABLE: dict[tuple[int, int], list[tuple[tuple[int, ...], int]]] = {
    (0, 0): [((1, 0, 0, 0, 0, 0), 4)],
    (0, 1): [((0, 1, 0, 0, 0, 0), 8)],
    (0, 2): [((0, 0, 1, 0, 0, 0), 12)],
    (0, 3): [((0, 0, 0, 1, 0, 0), 4)],
    (0, 4): [((0, 0, 0, 0, 1, 0), 8)],
    (0, 5): [((0, 0, 0, 0, 0, 1), 12)],
    (1, 1): [((1, 1, 0, 0, 0, 0), 4), ((0, 0, 1, 0, 0, 0), 12)],
    (1, 2): [((1, 0, 1, 0, 0, 0), 8)],
    (1, 3): [((0, 0, 0, 0, 1, 0), -4), ((1, 0, 0, 1, 0, 0), 4)],
    (1, 4): [((0, 1, 0, 1, 0, 0), 8)],
    (1, 5): [((1, 0, 0, 0, 0, 1), 4)],
    (2, 2): [((0, 1, 1, 0, 0, 0), 4)],
    (2, 3): [],
    (2, 4): [((0, 0, 1, 1, 0, 0), 8)],
    (2, 5): [],
    (3, 3): [],
    (3, 4): [((0, 0, 0, 2, 0, 0), 4)],
    (3, 5): [],
    (4, 4): [((0, 0, 0, 1, 1, 0), 12)],
    (4, 5): [((0, 0, 0, 1, 0, 1), 10)],
    (5, 5): [
        ((0, 0, 0, 1, 2, 0), -3),
        ((1, 0, 0, 2, 1, 0), 6),
        ((2, 0, 0, 3, 0, 0), -3),
        ((0, 1, 0, 3, 0, 0), 1),
    ],
}


def add_poly(acc: dict, mon: tuple[int, ...], coeff: int | Fraction) -> None:
    if coeff == 0:
        return
    a, b, c, u, v, w = mon
    if w >= 2:
        for (da, db, dc, du, dv, dw), sc in C2_SYZYGY:
            add_poly(acc, (a + da, b + db, c + dc, u + du, v + dv, w - 2 + dw), coeff * sc)
        return
    nv = acc.get(mon, 0) + coeff
    if nv == 0:
        acc.pop(mon, None)
    else:
        acc[mon] = nv


def mul_mon(m1: tuple[int, ...], m2: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(x + y for x, y in zip(m1, m2))


def delta_gen(idx: int, eps: int) -> list[tuple[tuple[int, ...], int]]:
    if idx == 0:
        return [((0, 0, 0, 0, 0, 0), 18 + 12 * eps)]
    if idx == 1:
        return [((1, 0, 0, 0, 0, 0), 8 + 8 * eps)]
    if idx == 2:
        return [((0, 1, 0, 0, 0, 0), 2 + 4 * eps)]
    if idx == 3:
        return []
    if idx == 4:
        return [((0, 0, 0, 1, 0, 0), 22 + 8 * eps)]
    if idx == 5:
        return []
    raise VerificationError(f"Invalid generator index {idx}")


def apply_delta_mon(mon: tuple[int, ...], eps: int) -> dict[tuple[int, ...], int]:
    out: dict[tuple[int, ...], int] = {}
    for i in range(6):
        mi = mon[i]
        if mi == 0:
            continue
        base = list(mon)
        base[i] -= 1
        bt = tuple(base)
        for dm, c in delta_gen(i, eps):
            add_poly(out, mul_mon(bt, dm), mi * c)
    for i in range(6):
        mi = mon[i]
        if mi < 2:
            continue
        base = list(mon)
        base[i] -= 2
        bt = tuple(base)
        for dm, c in GAMMA_TABLE[(i, i)]:
            add_poly(out, mul_mon(bt, dm), mi * (mi - 1) * c)
    for i in range(6):
        mi = mon[i]
        if mi == 0:
            continue
        for j in range(i + 1, 6):
            mj = mon[j]
            if mj == 0:
                continue
            base = list(mon)
            base[i] -= 1
            base[j] -= 1
            bt = tuple(base)
            for dm, c in GAMMA_TABLE[(i, j)]:
                add_poly(out, mul_mon(bt, dm), 2 * mi * mj * c)
    return out


def apply_delta_poly(poly: dict, eps: int) -> dict:
    out: dict = {}
    for mon, coeff in poly.items():
        if coeff == 0:
            continue
        for m2, c2 in apply_delta_mon(mon, eps).items():
            add_poly(out, m2, coeff * c2)
    return out


def mul_by_gen(poly: dict, idx: int) -> dict:
    out: dict = {}
    for mon, coeff in poly.items():
        if coeff == 0:
            continue
        m2 = list(mon)
        m2[idx] += 1
        add_poly(out, tuple(m2), coeff)
    return out


def ad_delta_k_mul(poly: dict, gen_idx: int, k: int, eps: int) -> dict:
    d_pows = [poly]
    for _ in range(k):
        d_pows.append(apply_delta_poly(d_pows[-1], eps))
    out: dict = {}
    for j in range(k + 1):
        sign = -1 if (j % 2 == 1) else 1
        binom = math.comb(k, j)
        term = mul_by_gen(d_pows[j], gen_idx)
        for _ in range(k - j):
            term = apply_delta_poly(term, eps)
        for m, c in term.items():
            add_poly(out, m, sign * binom * c)
    return out


def mon_deg(mon: tuple[int, ...], eps: int) -> int:
    a, b, c, u, v, w = mon
    return 3 * eps + 2 * a + 4 * b + 6 * c + 2 * u + 4 * v + 6 * w


def apply_H3_mon(mon: tuple[int, ...], eps: int) -> dict[tuple[int, ...], Fraction]:
    N = mon_deg(mon, eps)
    p0 = {mon: Fraction(1)}
    out: dict[tuple[int, ...], Fraction] = {}
    add_poly(out, mon, Fraction(2 * N + 9, 4))
    for m, val in mul_by_gen(p0, 0).items():
        add_poly(out, m, Fraction(-1, 4) * val)
    for m, val in apply_delta_mon(mon, eps).items():
        add_poly(out, m, Fraction(-1, 4) * val)
    for k in range(5):
        scale = Fraction(1, 8 * math.factorial(k) * (2**k))
        term = ad_delta_k_mul(p0, 1, k, eps)
        for m, val in term.items():
            add_poly(out, m, scale * val)
    # Fail-closed quartic bandwidth check: |Delta N| <= 4
    for m in out:
        require(abs(mon_deg(m, eps) - N) <= 4, f"Bandwidth violation: {mon} -> {m}")
    return out


def basis_for_sector(J: int, eps: int, N_max: int) -> list[tuple[int, ...]]:
    out = []
    for N in range(3 * eps, N_max + 1, 2):
        rem_all = N - 3 * eps
        for w in (0, 1):
            for u in range(J // 2 + 1):
                for v in range(J // 2 + 1):
                    if 2 * u + 2 * v + 3 * w != J:
                        continue
                    rem = rem_all - (2 * u + 4 * v + 6 * w)
                    if rem < 0 or rem % 2 != 0:
                        continue
                    for c in range(rem // 6 + 1):
                        for b in range((rem - 6 * c) // 4 + 1):
                            a = (rem - 6 * c - 4 * b) // 2
                            if 2 * a + 4 * b + 6 * c == rem:
                                out.append((a, b, c, u, v, w))
    return out


# ---------------------------------------------------------------------------
# Exact sparse 9-variable polynomial arithmetic over Gaussian integers Z[i],
# represented strictly as Python integer pairs (re, im) — ZERO floating-point!
# Used BOTH for exact base_gram (D^eps A^u B^v C^w) AND for the independent
# 9-variable Cartesian Bargmann cross-check of all generator identities & H_3!
# ---------------------------------------------------------------------------
GI = tuple[int, int]  # exact Gaussian integer (re, im)


def _gi_add(a: GI, b: GI) -> GI:
    return (a[0] + b[0], a[1] + b[1])


def _gi_mul(a: GI, b: GI) -> GI:
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def _p9_add(p: dict[tuple[int, ...], GI], q: dict[tuple[int, ...], GI], scale: GI = (1, 0)) -> dict[tuple[int, ...], GI]:
    out = dict(p)
    for e, c in q.items():
        sc = _gi_mul(c, scale)
        prev = out.get(e, (0, 0))
        nv = (prev[0] + sc[0], prev[1] + sc[1])
        if nv == (0, 0):
            out.pop(e, None)
        else:
            out[e] = nv
    return out


def _p9_mul(p: dict[tuple[int, ...], GI], q: dict[tuple[int, ...], GI]) -> dict[tuple[int, ...], GI]:
    out: dict[tuple[int, ...], GI] = {}
    for e1, c1 in p.items():
        for e2, c2 in q.items():
            e = tuple(x + y for x, y in zip(e1, e2))
            pr = _gi_mul(c1, c2)
            prev = out.get(e, (0, 0))
            nv = (prev[0] + pr[0], prev[1] + pr[1])
            if nv == (0, 0):
                out.pop(e, None)
            else:
                out[e] = nv
    return out


def _p9_var(k: int) -> dict[tuple[int, ...], GI]:
    e = [0] * 9
    e[k] = 1
    return {tuple(e): (1, 0)}


def _p9_pow(p: dict[tuple[int, ...], GI], n: int) -> dict[tuple[int, ...], GI]:
    res: dict[tuple[int, ...], GI] = {(0,) * 9: (1, 0)}
    base = p
    k = n
    while k > 0:
        if k & 1:
            res = _p9_mul(res, base)
        k >>= 1
        if k:
            base = _p9_mul(base, base)
    return res


def _p9_diff(p: dict[tuple[int, ...], GI], k: int) -> dict[tuple[int, ...], GI]:
    out: dict[tuple[int, ...], GI] = {}
    for e, c in p.items():
        ek = e[k]
        if ek > 0:
            em = list(e)
            em[k] = ek - 1
            out[tuple(em)] = (c[0] * ek, c[1] * ek)
    return out


def _p9_lap(p: dict[tuple[int, ...], GI]) -> dict[tuple[int, ...], GI]:
    acc: dict[tuple[int, ...], GI] = {}
    for k in range(9):
        acc = _p9_add(acc, _p9_diff(_p9_diff(p, k), k))
    return acc


def _p9_gam(p: dict[tuple[int, ...], GI], q: dict[tuple[int, ...], GI]) -> dict[tuple[int, ...], GI]:
    acc: dict[tuple[int, ...], GI] = {}
    for k in range(9):
        acc = _p9_add(acc, _p9_mul(_p9_diff(p, k), _p9_diff(q, k)))
    return acc


def _p9_fischer(p: dict[tuple[int, ...], GI], q: dict[tuple[int, ...], GI]) -> int:
    """Exact Gaussian-integer Fischer inner product <p, q> = sum_e conj(p_e) * q_e * prod(e_k!)."""
    re_tot = 0
    im_tot = 0
    if len(p) > len(q):
        for e, (r2, i2) in q.items():
            c1 = p.get(e)
            if c1 is not None:
                r1, i1 = c1
                fac = 1
                for ek in e:
                    fac *= math.factorial(ek)
                re_tot += (r1 * r2 + i1 * i2) * fac
                im_tot += (r1 * i2 - i1 * r2) * fac
    else:
        for e, (r1, i1) in p.items():
            c2 = q.get(e)
            if c2 is not None:
                r2, i2 = c2
                fac = 1
                for ek in e:
                    fac *= math.factorial(ek)
                re_tot += (r1 * r2 + i1 * i2) * fac
                im_tot += (r1 * i2 - i1 * r2) * fac
    require(im_tot == 0, f"Non-real Fischer inner product: {re_tot} + {im_tot}i")
    return re_tot


def _build_9var_generators() -> dict[str, dict[tuple[int, ...], GI]]:
    Y = [[_p9_var(3 * a + i) for i in range(3)] for a in range(3)]
    Q: list[list[dict[tuple[int, ...], GI]]] = [[{} for _ in range(3)] for _ in range(3)]
    for i in range(3):
        for j in range(3):
            acc: dict[tuple[int, ...], GI] = {}
            for a in range(3):
                acc = _p9_add(acc, _p9_mul(Y[a][i], Y[a][j]))
            Q[i][j] = acc
    Q2: list[list[dict[tuple[int, ...], GI]]] = [[{} for _ in range(3)] for _ in range(3)]
    for i in range(3):
        for j in range(3):
            acc = {}
            for k in range(3):
                acc = _p9_add(acc, _p9_mul(Q[i][k], Q[k][j]))
            Q2[i][j] = acc

    e1 = _p9_add(_p9_add(Q[0][0], Q[1][1]), Q[2][2])
    trQ2 = _p9_add(_p9_add(Q2[0][0], Q2[1][1]), Q2[2][2])
    e2_2 = _p9_add(_p9_mul(e1, e1), trQ2, (-1, 0))
    e2: dict[tuple[int, ...], GI] = {}
    for e, (re, im) in e2_2.items():
        require(re % 2 == 0 and im % 2 == 0, "Non-even coefficient in 2*e2")
        e2[e] = (re // 2, im // 2)

    def det3(M):
        t1 = _p9_mul(M[0][0], _p9_add(_p9_mul(M[1][1], M[2][2]), _p9_mul(M[1][2], M[2][1]), (-1, 0)))
        t2 = _p9_mul(M[0][1], _p9_add(_p9_mul(M[1][0], M[2][2]), _p9_mul(M[1][2], M[2][0]), (-1, 0)))
        t3 = _p9_mul(M[0][2], _p9_add(_p9_mul(M[1][0], M[2][1]), _p9_mul(M[1][1], M[2][0]), (-1, 0)))
        return _p9_add(_p9_add(t1, t2, (-1, 0)), t3)

    D = det3(Y)
    e3 = _p9_mul(D, D)

    z: list[GI] = [(1, 0), (0, 1), (0, 0)]
    A: dict[tuple[int, ...], GI] = {}
    B: dict[tuple[int, ...], GI] = {}
    Qz: list[dict[tuple[int, ...], GI]] = [{} for _ in range(3)]
    Q2z: list[dict[tuple[int, ...], GI]] = [{} for _ in range(3)]
    for i in range(3):
        for j in range(3):
            if z[j] != (0, 0):
                Qz[i] = _p9_add(Qz[i], Q[i][j], z[j])
                Q2z[i] = _p9_add(Q2z[i], Q2[i][j], z[j])
    for i in range(3):
        if z[i] != (0, 0):
            A = _p9_add(A, Qz[i], z[i])
            B = _p9_add(B, Q2z[i], z[i])
    C = _p9_add(_p9_mul(Qz[1], Q2z[2]), _p9_mul(Qz[2], Q2z[1]), (-1, 0))
    C = _p9_add(C, _p9_add(_p9_mul(Qz[0], Q2z[2]), _p9_mul(Qz[2], Q2z[0]), (-1, 0)), (0, -1))
    return {"e1": e1, "e2": e2, "e3": e3, "D": D, "A": A, "B": B, "C": C}


_GENS9_CACHE: dict[str, dict[tuple[int, ...], GI]] | None = None


def get_9var_generators() -> dict[str, dict[tuple[int, ...], GI]]:
    global _GENS9_CACHE
    if _GENS9_CACHE is None:
        _GENS9_CACHE = _build_9var_generators()
    return _GENS9_CACHE


def compute_base_gram(J: int, eps: int) -> dict[tuple[tuple[int, int, int], tuple[int, int, int]], int]:
    """Compute exact integer Fischer Gram matrix for D^eps A^u B^v C^w (2u+2v+3w=J)
    using exact Gaussian-integer 9-variable polynomials."""
    g9 = get_9var_generators()
    gens_uv = []
    for w in (0, 1):
        for u in range(J // 2 + 1):
            for v in range(J // 2 + 1):
                if 2 * u + 2 * v + 3 * w == J:
                    gens_uv.append((u, v, w))
    polys = {}
    for u, v, w in gens_uv:
        p: dict[tuple[int, ...], GI] = {(0,) * 9: (1, 0)}
        if eps:
            p = _p9_mul(p, g9["D"])
        if u:
            p = _p9_mul(p, _p9_pow(g9["A"], u))
        if v:
            p = _p9_mul(p, _p9_pow(g9["B"], v))
        if w:
            p = _p9_mul(p, g9["C"])
        polys[(u, v, w)] = p
    out = {}
    for g1 in gens_uv:
        for g2 in gens_uv:
            if g1 > g2:
                continue
            val = _p9_fischer(polys[g1], polys[g2])
            out[(g1, g2)] = val
            out[(g2, g1)] = val
    return out


def verify_cartesian_crosscheck() -> dict[str, Any]:
    """Independent exact 9-variable Gaussian-integer cross-check verifying:
    1. All 6 generator Laplacians Delta_Y(g_i) (both P=+ and D-weighted P=-) and Delta_Y(D) = 0.
    2. All 21 generator contractions Gamma(g_i, g_j).
    3. Both syzygies: D^2 == e3 and C^2 == Phi(e1, e2, e3, A, B) from C2_SYZYGY.
    4. Direct 9-variable Cartesian H_3 action on 0^+ (N<=6), 2^+ (N<=6), 0^- (N<=7), and 3^+ (N<=6).
    5. Direct 9-variable Fischer Gram matrix equality against recursive inner() on 0^+ (N<=6) and 2^+ (N<=6)."""
    g9 = get_9var_generators()
    gnames = ["e1", "e2", "e3", "A", "B", "C"]

    def mon_to_9var(mon: tuple[int, ...], eps: int) -> dict[tuple[int, ...], GI]:
        a, b, c, u, v, w = mon
        p: dict[tuple[int, ...], GI] = {(0,) * 9: (1, 0)}
        if eps:
            p = _p9_mul(p, g9["D"])
        for g_name, pw in [("e1", a), ("e2", b), ("e3", c), ("A", u), ("B", v), ("C", w)]:
            if pw:
                p = _p9_mul(p, _p9_pow(g9[g_name], pw))
        return p

    def lincomb_to_9var(terms: list[tuple[tuple[int, ...], int]], eps: int = 0) -> dict[tuple[int, ...], GI]:
        acc: dict[tuple[int, ...], GI] = {}
        for mon, coeff in terms:
            acc = _p9_add(acc, mon_to_9var(mon, eps), (coeff, 0))
        return acc

    # 1. All 6 Laplacians (eps=0 and eps=1) + Delta(D) == 0
    require(_p9_lap(g9["D"]) == {}, "Delta(D) != 0")
    for idx_g, nm in enumerate(gnames):
        require(_p9_lap(g9[nm]) == lincomb_to_9var(delta_gen(idx_g, 0), 0), f"Delta({nm}) mismatch")
        require(_p9_lap(_p9_mul(g9["D"], g9[nm])) == lincomb_to_9var(delta_gen(idx_g, 1), 1), f"Delta(D*{nm}) mismatch")

    # 2. All 21 Gamma(g_i, g_j)
    for i in range(6):
        for j in range(i, 6):
            lhs = _p9_gam(g9[gnames[i]], g9[gnames[j]])
            rhs = lincomb_to_9var(GAMMA_TABLE[(i, j)], 0)
            require(lhs == rhs, f"Gamma({gnames[i]}, {gnames[j]}) mismatch")

    # 3. Both syzygies: D^2 == e3 and C^2 == C2_SYZYGY
    require(_p9_mul(g9["D"], g9["D"]) == g9["e3"], "D^2 != e3")
    require(_p9_mul(g9["C"], g9["C"]) == lincomb_to_9var(C2_SYZYGY, 0), "C^2 syzygy mismatch")

    # 4. Direct 9-variable Cartesian Bargmann H_3 action
    def apply_x_sqrt2(p: dict[tuple[int, ...], GI], k: int) -> dict[tuple[int, ...], GI]:
        out: dict[tuple[int, ...], GI] = {}
        for e, (r, im) in p.items():
            ep = list(e)
            ep[k] += 1
            et = tuple(ep)
            pr = out.get(et, (0, 0))
            nv = (pr[0] + r, pr[1] + im)
            if nv == (0, 0):
                out.pop(et, None)
            else:
                out[et] = nv
            if e[k] > 0:
                em = list(e)
                em[k] -= 1
                etm = tuple(em)
                pr2 = out.get(etm, (0, 0))
                nv2 = (pr2[0] + r * e[k], pr2[1] + im * e[k])
                if nv2 == (0, 0):
                    out.pop(etm, None)
                else:
                    out[etm] = nv2
        return out

    def apply_ip_sqrt2(p: dict[tuple[int, ...], GI], k: int) -> dict[tuple[int, ...], GI]:
        out: dict[tuple[int, ...], GI] = {}
        for e, (r, im) in p.items():
            ep = list(e)
            ep[k] += 1
            et = tuple(ep)
            pr = out.get(et, (0, 0))
            nv = (pr[0] + r, pr[1] + im)
            if nv == (0, 0):
                out.pop(et, None)
            else:
                out[et] = nv
            if e[k] > 0:
                em = list(e)
                em[k] -= 1
                etm = tuple(em)
                pr2 = out.get(etm, (0, 0))
                nv2 = (pr2[0] - r * e[k], pr2[1] - im * e[k])
                if nv2 == (0, 0):
                    out.pop(etm, None)
                else:
                    out[etm] = nv2
        return out

    def apply_H3_cartesian(p: dict[tuple[int, ...], GI]) -> dict[tuple[int, ...], tuple[Fraction, Fraction]]:
        acc_kin: dict[tuple[int, ...], GI] = {}
        for k in range(9):
            t = apply_ip_sqrt2(apply_ip_sqrt2(p, k), k)
            acc_kin = _p9_add(acc_kin, t, (-1, 0))
        acc_pot: dict[tuple[int, ...], GI] = {}
        cyc = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
        for i in range(3):
            for j in range(i + 1, 3):
                for a, b, c in cyc:
                    def apply_cross(q):
                        t1 = apply_x_sqrt2(apply_x_sqrt2(q, 3 * c + j), 3 * b + i)
                        t2 = apply_x_sqrt2(apply_x_sqrt2(q, 3 * b + j), 3 * c + i)
                        return _p9_add(t1, t2, (-1, 0))

                    t = apply_cross(apply_cross(p))
                    acc_pot = _p9_add(acc_pot, t, (1, 0))
        out: dict[tuple[int, ...], tuple[Fraction, Fraction]] = {}
        for e, (r, im) in acc_kin.items():
            pr = out.get(e, (Fraction(0), Fraction(0)))
            out[e] = (pr[0] + Fraction(r, 4), pr[1] + Fraction(im, 4))
        for e, (r, im) in acc_pot.items():
            pr = out.get(e, (Fraction(0), Fraction(0)))
            out[e] = (pr[0] + Fraction(r, 8), pr[1] + Fraction(im, 8))
        return {e: v for e, v in out.items() if v != (0, 0)}

    checked: dict[str, Any] = {
        "laplacians_checked": 13,
        "gammas_checked": 21,
        "syzygies_checked": 2,
    }
    for J, eps, Nlim in [(0, 0, 6), (2, 0, 6), (0, 1, 7), (3, 0, 6)]:
        basis = basis_for_sector(J, eps, Nlim)
        polys9 = {m: mon_to_9var(m, eps) for m in basis}
        for m in basis:
            h_inv = apply_H3_mon(m, eps)
            h_from_inv: dict[tuple[int, ...], tuple[Fraction, Fraction]] = {}
            for m2, coeff in h_inv.items():
                p2 = mon_to_9var(m2, eps)
                for e, (r2, i2) in p2.items():
                    pr = h_from_inv.get(e, (Fraction(0), Fraction(0)))
                    h_from_inv[e] = (pr[0] + coeff * r2, pr[1] + coeff * i2)
            h_from_inv = {e: v for e, v in h_from_inv.items() if v != (0, 0)}
            h_cart = apply_H3_cartesian(polys9[m])
            require(
                h_from_inv == h_cart,
                f"Cartesian H_3 cross-check FAILED on J={J}, eps={eps}, mon={m}",
            )
        checked[f"H3_J{J}_{'p' if eps == 0 else 'm'}_N{Nlim}"] = len(basis)
    return checked


def build_sector_arb(
    J: int, eps: int, N_max: int, dps: int = ARB_DPS
) -> tuple[list[tuple[int, ...]], list[int], flint.arb_mat]:
    """Build exact integer Gram S, verify exact rational symmetry of H_raw = S @ C_H,
    and compute shell-orthonormalized H_orth in `dps`-digit Arb."""
    flint.ctx.dps = dps
    bg = compute_base_gram(J, eps)
    basis = basis_for_sector(J, eps, N_max)
    idx = {m: i for i, m in enumerate(basis)}
    n = len(basis)
    degs = [mon_deg(m, eps) for m in basis]

    ip_cache: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}

    def inner(m1: tuple[int, ...], m2: tuple[int, ...]) -> int:
        if mon_deg(m1, eps) != mon_deg(m2, eps):
            return 0
        key = (m1, m2) if m1 <= m2 else (m2, m1)
        if key in ip_cache:
            return ip_cache[key]
        a1, b1, c1, u1, v1, w1 = m1
        a2, b2, c2, u2, v2, w2 = m2
        if a1 == 0 and b1 == 0 and c1 == 0 and a2 == 0 and b2 == 0 and c2 == 0:
            val = bg[((u1, v1, w1), (u2, v2, w2))]
            ip_cache[key] = val
            return val
        if a1 > 0:
            rem = (a1 - 1, b1, c1, u1, v1, w1)
            val = sum(coeff * inner(rem, mm) for mm, coeff in apply_delta_mon(m2, eps).items())
        elif a2 > 0:
            rem = (a2 - 1, b2, c2, u2, v2, w2)
            val = sum(coeff * inner(mm, rem) for mm, coeff in apply_delta_mon(m1, eps).items())
        elif b1 > 0:
            rem = (a1, b1 - 1, c1, u1, v1, w1)
            tot = sum(coeff * inner(rem, mm) for mm, coeff in ad_delta_k_mul({m2: 1}, 1, 4, eps).items())
            require(tot % 384 == 0, f"Non-integer e2^+ contraction: {tot}")
            val = tot // 384
        elif b2 > 0:
            rem = (a2, b2 - 1, c2, u2, v2, w2)
            tot = sum(coeff * inner(mm, rem) for mm, coeff in ad_delta_k_mul({m1: 1}, 1, 4, eps).items())
            require(tot % 384 == 0, f"Non-integer e2^+ contraction: {tot}")
            val = tot // 384
        elif c1 > 0:
            rem = (a1, b1, c1 - 1, u1, v1, w1)
            tot = sum(coeff * inner(rem, mm) for mm, coeff in ad_delta_k_mul({m2: 1}, 2, 6, eps).items())
            require(tot % 46080 == 0, f"Non-integer e3^+ contraction: {tot}")
            val = tot // 46080
        else:
            rem = (a2, b2, c2 - 1, u2, v2, w2)
            tot = sum(coeff * inner(mm, rem) for mm, coeff in ad_delta_k_mul({m1: 1}, 2, 6, eps).items())
            require(tot % 46080 == 0, f"Non-integer e3^+ contraction: {tot}")
            val = tot // 46080
        ip_cache[key] = val
        return val

    shell_ids: dict[int, list[int]] = {}
    for i, d in enumerate(degs):
        shell_ids.setdefault(d, []).append(i)

    S_entries: dict[tuple[int, int], int] = {}
    L_inv_blocks: dict[int, flint.arb_mat] = {}
    for d, ids in shell_ids.items():
        m = len(ids)
        S_sub = [[0] * m for _ in range(m)]
        for a_i in range(m):
            for b_i in range(a_i, m):
                v = inner(basis[ids[a_i]], basis[ids[b_i]])
                S_sub[a_i][b_i] = v
                S_sub[b_i][a_i] = v
                S_entries[(ids[a_i], ids[b_i])] = v
                S_entries[(ids[b_i], ids[a_i])] = v
        L = [[flint.arb(0) for _ in range(m)] for _ in range(m)]
        for i in range(m):
            for j in range(i + 1):
                acc = flint.arb(S_sub[i][j])
                for k in range(j):
                    acc -= L[i][k] * L[j][k]
                if i == j:
                    require(bool(acc > 0), f"Non-positive Gram pivot at J={J}, eps={eps}, d={d}, i={i}: {acc}")
                    L[i][j] = acc.sqrt()
                else:
                    L[i][j] = acc / L[j][j]
        L_mat = flint.arb_mat(m, m, [L[i][j] for i in range(m) for j in range(m)])
        L_inv_blocks[d] = L_mat.inv()

    # Build sparse exact Fraction C_H and verify exact rational symmetry S @ C_H == (S @ C_H)^T!
    pos_in_shell = {}
    for d, ids in shell_ids.items():
        for loc, gi in enumerate(ids):
            pos_in_shell[gi] = (d, loc)

    C_frac_blocks: dict[tuple[int, int], list[list[Fraction]]] = {}
    for j, mj in enumerate(basis):
        d2, loc2 = pos_in_shell[j]
        for mi, val in apply_H3_mon(mj, eps).items():
            i = idx.get(mi)
            if i is None:
                require(mon_deg(mi, eps) > N_max, f"In-range output monomial {mi} missing from basis (J={J}, eps={eps})")
                continue
            d1, loc1 = pos_in_shell[i]
            key = (d1, d2)
            if key not in C_frac_blocks:
                C_frac_blocks[key] = [
                    [Fraction(0) for _ in range(len(shell_ids[d2]))]
                    for _ in range(len(shell_ids[d1]))
                ]
            C_frac_blocks[key][loc1][loc2] = val

    # Compute exact rational H_raw blocks = S_{d1} @ C_H(d1, d2) and assert exact symmetry!
    H_raw_blocks: dict[tuple[int, int], list[list[Fraction]]] = {}
    for (d1, d2), c_blk in C_frac_blocks.items():
        ids1 = shell_ids[d1]
        ids2 = shell_ids[d2]
        m1, m2 = len(ids1), len(ids2)
        h_blk = [[Fraction(0) for _ in range(m2)] for _ in range(m1)]
        for a in range(m1):
            for k in range(m1):
                s_ak = S_entries[(ids1[a], ids1[k])]
                if s_ak == 0:
                    continue
                ck = c_blk[k]
                ha = h_blk[a]
                for b in range(m2):
                    if ck[b] != 0:
                        ha[b] += s_ak * ck[b]
        H_raw_blocks[(d1, d2)] = h_blk

    for (d1, d2), h12 in H_raw_blocks.items():
        if d1 > d2:
            continue
        h21 = H_raw_blocks.get((d2, d1))
        require(h21 is not None, f"Missing transpose block ({d2}, {d1}) in H_raw")
        m1, m2 = len(h12), len(h12[0])
        for a in range(m1):
            for b in range(m2):
                require(
                    h12[a][b] == h21[b][a],
                    f"Exact rational H_raw asymmetry at J={J}, eps={eps}, ({d1},{d2})[{a},{b}]",
                )

    # Assemble H_orth in Arb
    H_orth_list = [flint.arb(0)] * (n * n)
    for (d1, d2), h12 in H_raw_blocks.items():
        if d1 > d2:
            continue
        ids1 = shell_ids[d1]
        ids2 = shell_ids[d2]
        m1, m2 = len(ids1), len(ids2)
        H_m = flint.arb_mat(
            m1,
            m2,
            [flint.arb(h12[a][b].numerator) / flint.arb(h12[a][b].denominator) for a in range(m1) for b in range(m2)],
        )
        H_blk = L_inv_blocks[d1] * H_m * L_inv_blocks[d2].transpose()
        for a in range(m1):
            gi = ids1[a]
            for b in range(m2):
                gj = ids2[b]
                val = H_blk[a, b]
                H_orth_list[gi * n + gj] = val
                if d1 != d2:
                    H_orth_list[gj * n + gi] = val
    # Enforce exact interval symmetry on diagonal blocks (average (v + v^T)/2 which preserves containment)
    for d, ids in shell_ids.items():
        m = len(ids)
        for a in range(m):
            gi = ids[a]
            for b in range(a + 1, m):
                gj = ids[b]
                v1 = H_orth_list[gi * n + gj]
                v2 = H_orth_list[gj * n + gi]
                require(v1.overlaps(v2), f"Arb H_orth symmetry interval disjoint at ({gi},{gj})")
                avg = (v1 + v2) / flint.arb(2)
                H_orth_list[gi * n + gj] = avg
                H_orth_list[gj * n + gi] = avg

    return basis, degs, flint.arb_mat(n, n, H_orth_list)


def arb_rump_certify_inertia(M: flint.arb_mat, k_expected: int, label: str = "") -> str:
    """Fail-closed Rump Sylvester congruence certificate in Arb:
    1. Checks M is square and symmetric (M[i,j] == M[j,i] for all i, j).
    2. Constructs an exact binary float64 congruence matrix R from M.mid()'s eigendecomposition
       with k_expected negative eigenvalues ordered first.
    3. Computes C = R^T M R in Arb (compiled C FLINT arb_mat multiplication) and verifies
       ||J_k - C||_inf < 1 strictly in Arb.
    Because C and E = J_k - C are symmetric, ||E||_2 <= ||E||_inf < 1, so by Weyl's inequality
    C is invertible with exact inertia (k_expected, n - k_expected), hence R is invertible and
    by Sylvester's law of inertia M is invertible with exact inertia n_-(M) = k_expected!
    Returns a string summary of the certified upper bound on ||E||_inf.
    """
    n = M.nrows()
    require(n >= 1 and M.ncols() == n, f"{label}: matrix must be nonempty square")
    require(0 <= k_expected <= n, f"{label}: invalid k_expected={k_expected} for n={n}")
    # Fail-closed symmetry check on M
    for i in range(n):
        for j in range(i + 1, n):
            require(
                M[i, j].overlaps(M[j, i]),
                f"{label}: non-symmetric Arb matrix at ({i},{j})",
            )

    M_f = np.array([[float(M[i, j].mid()) for j in range(n)] for i in range(n)], dtype=np.float64)
    M_f = 0.5 * (M_f + M_f.T)
    w, Q = la.eigh(M_f)
    neg_idx = np.where(w < 0)[0]
    pos_idx = np.where(w >= 0)[0]
    require(
        len(neg_idx) == k_expected,
        f"{label}: expected {k_expected} negative eigenvalues, midpoint has {len(neg_idx)}",
    )
    order = np.concatenate([neg_idx, pos_idx])
    w_ord = w[order]
    Q_ord = Q[:, order]
    require(bool(np.all(np.abs(w_ord) > 0)), f"{label}: zero midpoint eigenvalue")
    R_f = Q_ord * (1.0 / np.sqrt(np.abs(w_ord)))[None, :]
    R_arb = flint.arb_mat(n, n, [flint.arb(float(R_f[i, j])) for i in range(n) for j in range(n)])
    C = R_arb.transpose() * M * R_arb

    max_diag = 0.0
    for i in range(n):
        row_sum = flint.arb(0)
        diag_target = flint.arb(-1) if i < k_expected else flint.arb(1)
        for j in range(n):
            diff = C[i, j] - diag_target if i == j else C[i, j]
            row_sum += abs(diff)
        # Unconditional per-row fail-closed Arb check (no interval-maximum comparison):
        require(
            bool(row_sum < 1),
            f"{label}: Rump congruence failed on row {i}: ||(J_k - R^T M R)_{i,:}||_1 = {row_sum} not < 1",
        )
        max_diag = max(max_diag, float(row_sum.mid() + row_sum.rad()))
    return f"{max_diag:.4e}"


def shift_matrix(M: flint.arb_mat, s: Fraction) -> flint.arb_mat:
    n = M.nrows()
    s_arb = flint.arb(s.numerator) / flint.arb(s.denominator)
    return flint.arb_mat(n, n, [M[i, j] - (s_arb if i == j else flint.arb(0)) for i in range(n) for j in range(n)])


def format_outward_interval(
    lo_scaled: int, hi_scaled: int, scale_exp: int = SCALE_EXP, digits: int = 6
) -> tuple[str, str]:
    """Format [lo_scaled / 10^scale_exp, hi_scaled / 10^scale_exp] to `digits` decimals
    using exact outward integer rounding (floor for lower, ceil for upper) and assert containment."""
    require(0 <= digits <= scale_exp, f"digits={digits} must be in [0, {scale_exp}]")
    step = 10 ** (scale_exp - digits)
    lo_d = lo_scaled // step
    hi_d = (hi_scaled + step - 1) // step
    require(
        lo_d * step <= lo_scaled and hi_d * step >= hi_scaled,
        "Outward rounding failed containment check",
    )
    pow10 = 10**digits
    return f"{lo_d // pow10}.{lo_d % pow10:0{digits}d}", f"{hi_d // pow10}.{hi_d % pow10:0{digits}d}"


def verify_figure_outward_enclosures(cert: dict[str, Any]) -> None:
    enc = cert["enclosures"]
    for key, digits in [("E0_0pp", 7), ("E1_2pp", 6), ("E6_0pp_star", 5), ("Delta_2pp", 6), ("Delta_0pp_star", 5)]:
        lo_int = enc[key]["lo_scaled_1e8"]
        hi_int = enc[key]["hi_scaled_1e8"]
        lo_s, hi_s = format_outward_interval(lo_int, hi_int, scale_exp=SCALE_EXP, digits=digits)
        step = 10 ** (SCALE_EXP - digits)
        lo_disp = int(lo_s.replace(".", "")) * step
        hi_disp = int(hi_s.replace(".", "")) * step
        require(
            lo_disp <= lo_int and hi_disp >= hi_int,
            f"Figure outward-rounding containment failed for {key}: [{lo_s}, {hi_s}] vs [{lo_int}, {hi_int}]",
        )


def _strip_diagnostics(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_diagnostics(v) for k, v in obj.items() if not k.endswith("_err_inf")}
    if isinstance(obj, list):
        return [_strip_diagnostics(x) for x in obj]
    return obj


def validate_stored_certificate(stored: dict[str, Any], recomputed: dict[str, Any]) -> None:
    require(
        _strip_diagnostics(stored) == _strip_diagnostics(recomputed),
        "Stored certificate mathematical/metadata equality mismatch",
    )


def build_bazley_L(H_orth: flint.arb_mat, degs: list[int], R: int, label: str) -> tuple[flint.arb_mat, int, str]:
    n = H_orth.nrows()
    ids_R = [i for i, d in enumerate(degs) if d <= R]
    nr = len(ids_R)
    D_diag = [flint.arb(TAIL_LEVEL) if d >= TAIL_START else flint.arb(0) for d in degs]
    A_rem = flint.arb_mat(
        n, n, [H_orth[i, j] - (D_diag[i] if i == j else flint.arb(0)) for i in range(n) for j in range(n)]
    )
    W = flint.arb_mat(n, nr, [A_rem[i, ids_R[j]] for i in range(n) for j in range(nr)])
    G = flint.arb_mat(nr, nr, [A_rem[ids_R[i], ids_R[j]] for i in range(nr) for j in range(nr)])
    g_err = arb_rump_certify_inertia(G, 0, f"{label}:G>0")
    L_R = W * G.solve(W.transpose())
    for i in range(n):
        L_R[i, i] += D_diag[i]
    # Symmetrize L_R (interval average preserving containment, checking overlap)
    L_entries = [L_R[i, j] for i in range(n) for j in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            v1 = L_entries[i * n + j]
            v2 = L_entries[j * n + i]
            require(v1.overlaps(v2), f"{label}: L_R asymmetry at ({i},{j})")
            avg = (v1 + v2) / flint.arb(2)
            L_entries[i * n + j] = avg
            L_entries[j * n + i] = avg
    return flint.arb_mat(n, n, L_entries), nr, g_err


def run_certification(root: pathlib.Path, write_cert: bool = False) -> dict[str, Any]:
    t0 = time.time()
    flint.ctx.dps = ARB_DPS
    require(flint.ctx.dps >= 80, "Arb precision must be >= 80 digits")

    # 1. Independent 9-variable Cartesian cross-check
    cart_check = verify_cartesian_crosscheck()

    # 2. Build and certify all 16 finite (J, P) blocks
    sector_results: dict[str, Any] = {}
    core_data: dict[str, tuple[flint.arb_mat, flint.arb_mat]] = {}

    for J, eps, R in SECTOR_CUTOFFS:
        label = f"{J}{'+' if eps == 0 else '-'}"
        N_max = R + 4
        basis, degs, H_orth = build_sector_arb(J, eps, N_max, dps=ARB_DPS)
        n = len(basis)
        L_R, nr, g_err = build_bazley_L(H_orth, degs, R, label)
        if (J, eps) == (0, 0):
            k_13_2 = 2
            core_data["0+"] = (H_orth, L_R)
        elif (J, eps) == (2, 0):
            k_13_2 = 1
            core_data["2+"] = (H_orth, L_R)
        else:
            k_13_2 = 0
        e_13_2 = arb_rump_certify_inertia(shift_matrix(L_R, THRESHOLD_E7), k_13_2, f"{label}:L_R-13/2")
        sector_results[label] = {
            "J": J,
            "parity": "+" if eps == 0 else "-",
            "R": R,
            "N_max": N_max,
            "dim_full": n,
            "dim_R": nr,
            "G_pos_err_inf": g_err,
            "N_H_below_13_2_ub": k_13_2,
            "L_13_2_err_inf": e_13_2,
        }

    # 3. Determine sharp certified 10^-8 rational enclosures on core sectors 0^+ and 2^+
    H0, L0 = core_data["0+"]
    H2, L2 = core_data["2+"]

    def auto_enclose(L_mat: flint.arb_mat, H_mat: flint.arb_mat, idx_eval: int, tag: str) -> dict[str, Any]:
        # Midpoint eigenvalues to pick outward-rounded 10^-8 brackets with safe margin
        n = L_mat.nrows()
        Lf = np.array([[float(L_mat[i, j].mid()) for j in range(n)] for i in range(n)])
        Hf = np.array([[float(H_mat[i, j].mid()) for j in range(n)] for i in range(n)])
        le = float(la.eigvalsh(0.5 * (Lf + Lf.T))[idx_eval])
        he = float(la.eigvalsh(0.5 * (Hf + Hf.T))[idx_eval])
        # Outward round by 2 ULPs at 10^-8 so Rump certification has generous margin
        lo_int = math.floor(le * SCALE_INT) - 2
        hi_int = math.ceil(he * SCALE_INT) + 2
        lo_f = Fraction(lo_int, SCALE_INT)
        hi_f = Fraction(hi_int, SCALE_INT)
        err_lo = arb_rump_certify_inertia(shift_matrix(L_mat, lo_f), idx_eval, f"{tag}:lo")
        err_hi = arb_rump_certify_inertia(shift_matrix(H_mat, hi_f), idx_eval + 1, f"{tag}:hi")
        return {
            "lo_scaled_1e8": lo_int,
            "hi_scaled_1e8": hi_int,
            "lo_str": f"{lo_int // SCALE_INT}.{lo_int % SCALE_INT:0{SCALE_EXP}d}",
            "hi_str": f"{hi_int // SCALE_INT}.{hi_int % SCALE_INT:0{SCALE_EXP}d}",
            "L_count_at_lo": idx_eval,
            "H_count_at_hi": idx_eval + 1,
            "L_lo_err_inf": err_lo,
            "H_hi_err_inf": err_hi,
        }

    enc_e0 = auto_enclose(L0, H0, 0, "E0_0pp")
    enc_e1 = auto_enclose(L2, H2, 0, "E1_2pp")
    enc_e6 = auto_enclose(L0, H0, 1, "E6_0pp_star")

    gap_2pp_lo = enc_e1["lo_scaled_1e8"] - enc_e0["hi_scaled_1e8"]
    gap_2pp_hi = enc_e1["hi_scaled_1e8"] - enc_e0["lo_scaled_1e8"]
    gap_0s_lo = enc_e6["lo_scaled_1e8"] - enc_e0["hi_scaled_1e8"]
    gap_0s_hi = enc_e6["hi_scaled_1e8"] - enc_e0["lo_scaled_1e8"]

    # Strict ordering checks
    require(enc_e0["hi_scaled_1e8"] < enc_e1["lo_scaled_1e8"], "E0 < E1 failed")
    require(enc_e1["hi_scaled_1e8"] < enc_e6["lo_scaled_1e8"], "E1 < E6 failed")
    require(enc_e6["hi_scaled_1e8"] < int(THRESHOLD_E7 * SCALE_INT), "E6 < 13/2 failed")
    require(gap_0s_lo > gap_2pp_hi, "Ratio m(0^++*)/m(2^++) > 1 failed")

    # Ratio m(0^++*) / m(2^++) outward-rounded to 10^-6
    ratio_lo_1e6 = (gap_0s_lo * 10**6) // gap_2pp_hi
    ratio_hi_1e6 = (gap_0s_hi * 10**6 + gap_2pp_lo - 1) // gap_2pp_lo

    cert: dict[str, Any] = {
        "model": "SU(2) 3-matrix bosonic spatially constant (Luscher zero-mode) Yang-Mills QM",
        "hamiltonian": "H_3 = (1/2) sum_{i=1}^3 (-Delta_{x_i}) + (1/2) sum_{i<j} |x_i x x_j|^2 on L^2(R^9)^{SO(3)_color}",
        "arb_dps": ARB_DPS,
        "tail_level": TAIL_LEVEL,
        "tail_start_N": TAIL_START,
        "cartesian_9var_crosscheck": cart_check,
        "enclosures": {
            "E0_0pp": enc_e0,
            "E1_2pp": enc_e1,
            "E6_0pp_star": enc_e6,
            "Delta_2pp": {
                "lo_scaled_1e8": gap_2pp_lo,
                "hi_scaled_1e8": gap_2pp_hi,
                "lo_str": f"{gap_2pp_lo // SCALE_INT}.{gap_2pp_lo % SCALE_INT:0{SCALE_EXP}d}",
                "hi_str": f"{gap_2pp_hi // SCALE_INT}.{gap_2pp_hi % SCALE_INT:0{SCALE_EXP}d}",
            },
            "Delta_0pp_star": {
                "lo_scaled_1e8": gap_0s_lo,
                "hi_scaled_1e8": gap_0s_hi,
                "lo_str": f"{gap_0s_lo // SCALE_INT}.{gap_0s_lo % SCALE_INT:0{SCALE_EXP}d}",
                "hi_str": f"{gap_0s_hi // SCALE_INT}.{gap_0s_hi % SCALE_INT:0{SCALE_EXP}d}",
            },
            "ratio_0pp_star_over_2pp": {
                "lo_scaled_1e6": ratio_lo_1e6,
                "hi_scaled_1e6": ratio_hi_1e6,
                "lo_str": f"{ratio_lo_1e6 // 10**6}.{ratio_lo_1e6 % 10**6:06d}",
                "hi_str": f"{ratio_hi_1e6 // 10**6}.{ratio_hi_1e6 % 10**6:06d}",
            },
            "E7_lower_threshold_scaled_1e8": int(THRESHOLD_E7 * SCALE_INT),
            "E7_lower_threshold_frac": f"{THRESHOLD_E7.numerator}/{THRESHOLD_E7.denominator}",
        },
        "sectors": sector_results,
        "analytic_selection_rules": {
            "J1_empty": "H_{J=1^+} = H_{J=1^-} = 0 (Klein four-group principal-axis stabilizer)",
            "high_spin_excluded": "J >= 9 => H_3^(J) >= (243/128 * (J + 7/2)^2)^(1/3) >= 6.669 > 13/2",
        },
        "total_certified_eigenvalues_below_13_2": 7,
        "representation_content_below_13_2": "V_0^+ (+) V_2^+ (+) V_0^+ (dims 1 + 5 + 1 = 7)",
    }

    verify_figure_outward_enclosures(cert)

    cert_path = root / "certs" / "luscher_su2_3mat_R40_cert.json"
    if write_cert:
        cert_path.parent.mkdir(parents=True, exist_ok=True)
        cert_path.write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    else:
        require(cert_path.exists(), f"Missing certificate file: {cert_path}")
        stored = json.loads(cert_path.read_text(encoding="utf-8"))
        validate_stored_certificate(stored, cert)

    cert["_elapsed_sec"] = round(time.time() - t0, 2)
    return cert


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify 3-matrix SU(2) Luscher YMQM glueball mass-gap certificate.")
    parser.add_argument("--generate", action="store_true", help="Write certs/luscher_su2_3mat_R40_cert.json")
    args = parser.parse_args()
    root = pathlib.Path(__file__).resolve().parent.parent
    cert = run_certification(root, write_cert=args.generate)
    enc = cert["enclosures"]
    print(
        f"[PASS] 80-digit Arb 3-Matrix SU(2) Luscher YMQM Certificate ({cert['_elapsed_sec']}s, 16/16 sectors + J=1 empty + J>=9 analytic):\n"
        f"  E_0 (0^++)     in [{enc['E0_0pp']['lo_str']}, {enc['E0_0pp']['hi_str']}] (simple, mult 1)\n"
        f"  E_1..5 (2^++)  in [{enc['E1_2pp']['lo_str']}, {enc['E1_2pp']['hi_str']}] (quintuplet, mult 5)\n"
        f"  E_6 (0^++*)    in [{enc['E6_0pp_star']['lo_str']}, {enc['E6_0pp_star']['hi_str']}] (simple, mult 1)\n"
        f"  E_7            >  13/2 = 6.50000000 across ALL J >= 0 and P = +-\n"
        f"  Delta(2^++)    in [{enc['Delta_2pp']['lo_str']}, {enc['Delta_2pp']['hi_str']}]\n"
        f"  Delta(0^++*)   in [{enc['Delta_0pp_star']['lo_str']}, {enc['Delta_0pp_star']['hi_str']}]\n"
        f"  m(0^++*)/m(2^++) in [{enc['ratio_0pp_star_over_2pp']['lo_str']}, {enc['ratio_0pp_star_over_2pp']['hi_str']}]\n"
        f"  9-var Cartesian cross-check: {cert['cartesian_9var_crosscheck']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
