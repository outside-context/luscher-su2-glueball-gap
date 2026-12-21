# Verification Ledger — `luscher-su2-glueball-gap-v2`

## 1. Machine-Checked Components
1. **Arb Verifier (`scripts/verify_luscher_ymqm.py`, 80-decimal-digit working precision, tested on Python 3.12/3.13 + `python-flint 0.9.0`):**
   - Independent exact Gaussian-integer `(re, im)` 9-variable Cartesian cross-check (`verify_cartesian_crosscheck`) confirming all 13 generator Laplacians (including $D$-weighted odd parity), all 21 $\Gamma(g_i, g_j)$ contractions, both syzygies ($D^2 = e_3$ and $C^2 = \Phi$), and direct 9-variable Cartesian Bargmann $H_3$ action on $0^+$ ($N \le 6$), $2^+$ ($N \le 6$), $0^-$ ($N \le 7$), and $3^+$ ($N \le 6$).
   - Exact integer Fischer Gram matrix $S$ (shell-diagonal) and exact rational symmetry check $H_{\mathrm{raw}} = H_{\mathrm{raw}}^T$ on every one of the 16 finite $(J, P)$ blocks ($J \in \{0, 2, 3, 4, 5, 6, 7, 8\}, P = \pm$), with fatal rejection of any missing in-range output monomial.
   - Rigorous 80-digit Arb shell-by-shell Cholesky orthonormalization and per-row fail-closed Rump Sylvester congruence certification ($C = R^T M R$ via compiled C FLINT `arb_mat` multiplication, asserting every row sum `< 1` individually on symmetric $M$) certifying $G \succ 0$ and all spectral counts on all 16 finite blocks ($R = 40$ on $0^+, 2^+$; $R \in \{24, 26, 28\}$ on the 14 exclusion blocks).
   - Production mathematical/metadata validation (`validate_stored_certificate`) against `certs/luscher_su2_3mat_R40_cert.json` (decoupled from version-dependent diagnostic `*_err_inf` strings) and outward-rounded Figure 1 formatting check (`verify_figure_outward_enclosures`).
2. **Adversarial Negative Controls (`scripts/test_verify_negative.py`):**
   - 37 targeted corruption attacks (Rump symmetry/inertia/interval-ball and per-row counterexample attacks, live `H_3`/`L_R` shift attacks, invariant-calculus and $C^2$ syzygy sign-flip attacks caught by the 9-variable Cartesian cross-check, production `validate_stored_certificate` metadata tampers, outward-rounding inward-truncation tamper, and low-precision guard) verifying fail-closed `VerificationError` rejection under `python3 -B -O`.
3. **Lean 4 Helper Package (`lean/`, `v4.36.0`, zero Mathlib):**
   - `YmqmMassGap3/ConfinementBounds.lean`: `weighted_hardy_d_ge_3`, `tail_wall_clears_7`, `global_A_rem_margin`, `hardy_excludes_J_ge_9`.
   - `YmqmMassGap3/InvariantAlgebra.lean`: `klein_four_kills_spin1`, `no_hw_generator_J1`, `core_sector_dims_verified`.
   - `YmqmMassGap3/CertArith.lean`: `bazley_projection_identity`, `bazley_monotonicity`, `certified_glueball_ordering_arith`, `certified_glueball_gaps_arith`, `certified_glueball_mass_ratio_arith`.
   - `YmqmMassGap3/AxiomAudit.lean`: compiled kernel `example` literal regression checks (`by decide`) and informational `#print axioms` report on all 12 headline declarations confirming strictly `[propext, Classical.choice, Quot.sound]` (`0 sorry`, `0 native_decide`).

## 2. Explicit Scope Boundaries
Lean 4 does not formalize unbounded Hilbert-space functional analysis, essential self-adjointness, $\mathrm{SO}(3)$ Haar averaging, weighted Hardy inequalities, unbounded Löwner–Heinz operator monotonicity, Weyl's invariant theorem, or the 80-digit Arb matrix factorizations; those links rest on the explicit paper proofs in Sections 2–3 and the independent Arb verifier `scripts/verify_luscher_ymqm.py`. The continuum spectral enclosures are external inputs to the Lean arithmetic checks.
