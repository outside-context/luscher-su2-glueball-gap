# Certified Continuum Glueball Spectrum, Representation Ordering, and Mass Gaps for Three-Matrix Bosonic SU(2) Yang–Mills Quantum Mechanics

**Paper:** [paper/main.pdf](paper/main.pdf) · **Verifiers:** Arb (`python-flint 0.9.0`, 80-digit working precision) + Zero-Dep Lean `v4.36.0` (12 audited arithmetic/combinatorial helper decls, `0 sorry`) · **License:** MIT

This archive proves a rigorous, computer-assisted eigenvalue-counting, spatial-rotation and parity (`SO(3)_space x Z_2^P`) representation-ordering, and glueball mass-gap theorem for the untruncated three-matrix bosonic SU(2) spatially constant (Lüscher zero-mode) Yang–Mills Hamiltonian on the color-singlet Hilbert space `L^2(R^{3x3})^{SO(3)_color}`.

While the low-lying numerical glueball spectrum (`0++`, `2++`, `0++*`) was previously computed variationally (notably by Lüscher 1983, Koller–van Baal 1988, Wosiek 2002, and Pavel 2007), our contribution certifies the complete untruncated spectrum below `13/2 = 6.50` across all spatial spins `J >= 0` and both parities `P = +/-`, with rigorous control of the infinite-dimensional remainder.

![Certified glueball spectrum and upgraded 9D confinement wall](assets/overview.png)
**Figure 1** ([paper/main.pdf](paper/main.pdf)): (a) Certified continuum spectrum across spatial spins `J^P` showing `V_0^+ (+) V_2^+ (+) V_0^+` (`1 + 5 + 1 = 7` states) below `13/2 = 6.50`, the empty spin-1 selection rule (`J = 1^+/- = 0`), and the certified tensor glueball mass gap `Delta(2++)` (displayed labels outward-rounded to contain the certified enclosures); (b) rotationally averaged weighted-Hardy confinement wall versus `D = 7(I - P_19)`.

## Main Results

| Result | Summary | Reference |
|---|---|---|
| **Upgraded 9D confinement & Hardy wall** | Spatial `SO(3)` Haar averaging + 9D weighted Hardy (`{p^2, r} >= 0`) prove `H_3 >= sqrt((9/8)(2N_9 + 9/2))`, dropping `N_tail` from `56 -> 14` (`E > 6.04`) and giving `A_rem = H_3 - 7(I - P_19) > 0` globally; averaged 9D radial Hardy excludes all `J >= 9` above `13/2`. | Thm. 2.1, Cor. 2.2 |
| **Uniform `J^P` invariant calculus** | Klein four-group stabilizer proves `J = 1^+/-` vanishes identically; null polarization `z=(1,i,0)` spans all 16 finite blocks (`J in {0,2..8}, P = +/-`) with pure-integer `(Delta_Y, Gamma)` calculus cross-checked directly against exact Gaussian-integer 9-variable Cartesian Bargmann action. | Prop. 3.1 |
| **Bazley–Fox & Rump congruence** | Finite-rank perturbation `L_R` of `7I` yields two-sided finite-dimensional inertia bounds below `7`; Rump Sylvester congruence (`C = R^T M R`, `norm_inf(J_k - C) < 1` verified per row in 80-digit C-FLINT Arb) certifies exact inertia on all 16 finite blocks. | Thm. 3.2 |
| **Certified glueball spectrum & gaps** | Proves `rank 1_{(-inf, 13/2]}(H_3) = 7` with representation content `V_0^+ (+) V_2^+ (+) V_0^+`: `E_0(0++) in [4.11671970, 4.11671976]`, `E_1..5(2++) in [6.01449578, 6.01449920]`, `E_6(0++*) in [6.38633139, 6.38635830]`, `E_7 > 13/2`, `Delta(2++) in [1.89777602, 1.89777950]`, `Delta(0++*) in [2.26961163, 2.26963860]`, and `m(0++*)/m(2++) in [1.195930, 1.195947] > 1`. | Thm. 4.1, Table 2 |

```math
H_3 = \frac{1}{2}\sum_{i=1}^3 (-\Delta_{x_i}) + \frac{1}{2}\sum_{1 \le i < j \le 3}|x_i \times x_j|^2 \succeq \sqrt{\frac{9}{8}\left(2N_9 + \frac{9}{2}\right)}, \qquad \Delta_{2^{++}} \in [1.89777602,\, 1.89777950].
```

## Quick Start / Reproduce

Tested on Python 3.12/3.13 with `python-flint==0.9.0` (Arb), `numpy`, `scipy`, and `elan` / Lean `v4.36.0` (zero external Lean dependencies; optional `matplotlib` and `pillow` for regenerating Figure 1 via `scripts/make_figures.py`).

```bash
# 1. Verify bundle checksums
sha256sum -c SHA256SUMS.txt

# 2. Run 80-digit Arb verifier (16/16 sectors + exact 9-var Cartesian cross-check) & 37 negative controls
python3 -B -O scripts/verify_luscher_ymqm.py
python3 -B -O scripts/test_verify_negative.py

# 3. Build zero-dependency Lean v4.36.0 companion package & compiled literal regression checks
cd lean && lake build
```

## Verification Scope & Trust Boundary

- **Classical analysis on paper (Sections 2–3):** Essential self-adjointness on `C_c^inf(R^9)`, spatial `SO(3)` Haar averaging, 9D weighted Hardy inequality (`{p^2, r} >= 0`), unbounded Löwner–Heinz operator monotonicity, Weyl's invariant theorem, and Sylvester's law of inertia.
- **Arb Python verifier (`scripts/verify_luscher_ymqm.py`):** Independently cross-checks all 13 generator Laplacians, 21 contractions, both syzygies, and direct 9-variable Cartesian Bargmann `H_3` action (`0+, 2+, 0-, 3+`) in exact integer `(re, im)` arithmetic, verifies exact rational symmetry `H_raw = H_raw^T`, and certifies all 16 finite blocks via per-row 80-digit C-FLINT Arb Rump Sylvester congruence (`R = 40` on `0+, 2+`; `R in {24, 26, 28}` on all 14 exclusion blocks).
- **Certificate validation, figure containment & negative controls:** Validates mathematical/metadata equality against `certs/luscher_su2_3mat_R40_cert.json` (decoupled from diagnostic error strings), checks outward-rounded Figure 1 display formatting, and passes 37 fail-closed negative-control corruption attacks in `scripts/test_verify_negative.py`.
- **Lean `v4.36.0` companion (`lean/`, zero Mathlib):** Checks 12 narrow algebraic/arithmetic helper lemmas (`ConfinementBounds`, `InvariantAlgebra`, `CertArith`) plus compiled kernel `example` literal regression checks and an informational `#print axioms` report (`AxiomAudit.lean`) confirming strictly `propext`, `Classical.choice`, and `Quot.sound` (`0 sorry`, `0 native_decide`).
- **Explicit Lean boundary:** Lean does not formalize unbounded Hilbert-space functional analysis, Haar averaging, weighted Hardy inequalities, Löwner–Heinz operator monotonicity, or the Arb matrix factorizations. See [VERIFICATION.md](VERIFICATION.md) and [THEOREM_MAP.json](THEOREM_MAP.json).

## Citation & Provenance

```bibtex
@misc{whetstone2026luschersu2glueballgap,
  author = {Whetstone Math},
  title  = {Certified Continuum Glueball Spectrum, Representation Ordering, and Mass Gaps for Three-Matrix Bosonic SU(2) Yang--Mills Quantum Mechanics},
  year   = {2026},
  month  = dec,
  note   = {Companion archive luscher-su2-glueball-gap-v2}
}
```

**Authorship and AI Assistance:** Analytical derivations, invariant-calculus implementation, 80-digit Arb Rump congruence verification, Lean 4 helper formalization, and manuscript drafting were produced with AI assistance under human problem direction and oversight, supplemented by automated independent multi-model adversarial review and machine verification. A line-by-line human proof check has not yet been performed; the authors take responsibility for addressing any reported errors.

Released under the MIT License.
