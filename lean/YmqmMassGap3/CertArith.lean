/-
  YmqmMassGap3.CertArith
  Integer-ring Bazley/Schur monotonicity identity and scaled-integer (10^8)
  ordering, mass-gap, and glueball mass-ratio arithmetic on externally
  Arb-certified rational spectral enclosures for 3-matrix SU(2) Luscher YMQM.
-/

namespace YmqmMassGap3

/-- Integer-ring quadratic identity underlying Bazley/Schur projection:
    Galerkin orthogonality uAv = vAv implies uAu - vAv = uAu - 2*uAv + vAv. -/
theorem bazley_projection_identity (uAu vAv uAv : Int) (h_gal : uAv = vAv) :
    uAu - vAv = uAu - 2 * uAv + vAv := by
  omega

/-- Monotonicity corollary over Int: if uAu - 2*uAv + vAv >= 0 and uAv = vAv, then vAv <= uAu. -/
theorem bazley_monotonicity (uAu vAv uAv : Int)
    (h_gal : uAv = vAv) (h_pos : 0 ≤ uAu - 2 * uAv + vAv) :
    vAv ≤ uAu := by
  omega

/-- Externally Arb-certified rational endpoints (scaled by 10^8) from
    scripts/verify_luscher_ymqm.py (80-digit Arb, R = 40 on 0^+ and 2^+):
      E_0 (0^++)    in [4.11671970, 4.11671976]
      E_1..5 (2^++) in [6.01449578, 6.01449920]
      E_6 (0^++*)   in [6.38633139, 6.38635830]
      E_7           >  6.50000000 (= 13/2)
    The theorems below check only integer ordering, interval subtraction, and
    cross-multiplied ratio inequalities on these external rational inputs. -/
def E0_lo : Int := 411671970
def E0_hi : Int := 411671976
def E1_lo : Int := 601449578
def E1_hi : Int := 601449920
def E6_lo : Int := 638633139
def E6_hi : Int := 638635830
def E7_lo : Int := 650000000

theorem certified_glueball_ordering_arith :
    400000000 < E0_lo ∧
    E0_lo < E0_hi ∧
    E0_hi < 600000000 ∧
    600000000 < E1_lo ∧
    E1_lo < E1_hi ∧
    E1_hi < E6_lo ∧
    E6_lo < E6_hi ∧
    E6_hi < E7_lo := by
  decide

theorem certified_glueball_gaps_arith :
    E1_lo - E0_hi = 189777602 ∧
    E1_hi - E0_lo = 189777950 ∧
    E6_lo - E0_hi = 226961163 ∧
    E6_hi - E0_lo = 226963860 ∧
    (E1_hi - E0_lo) - (E1_lo - E0_hi) = 348 := by
  decide

/-- Cross-multiplied exact integer proof that the glueball mass ratio
    m(0^++*) / m(2^++) = Delta(0^++*) / Delta(2^++) lies in [1.195930, 1.195947]
    (and in particular strictly exceeds 1). -/
theorem certified_glueball_mass_ratio_arith :
    1195930 * (E1_hi - E0_lo) ≤ 1000000 * (E6_lo - E0_hi) ∧
    1000000 * (E6_hi - E0_lo) ≤ 1195947 * (E1_lo - E0_hi) ∧
    (E1_hi - E0_lo) < (E6_lo - E0_hi) := by
  decide

end YmqmMassGap3
