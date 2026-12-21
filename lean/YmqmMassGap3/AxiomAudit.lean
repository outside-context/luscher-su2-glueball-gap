import YmqmMassGap3.ConfinementBounds
import YmqmMassGap3.InvariantAlgebra
import YmqmMassGap3.CertArith

/- Compiled literal regression checks (elaborated by Lean's kernel). -/
example : YmqmMassGap3.E0_lo = 411671970 := by decide
example : YmqmMassGap3.E0_hi = 411671976 := by decide
example : YmqmMassGap3.E1_lo = 601449578 := by decide
example : YmqmMassGap3.E1_hi = 601449920 := by decide
example : YmqmMassGap3.E6_lo = 638633139 := by decide
example : YmqmMassGap3.E6_hi = 638635830 := by decide
example : YmqmMassGap3.E7_lo = 650000000 := by decide

/- Informational axiom-dependency report for all 12 headline declarations. -/
#print axioms YmqmMassGap3.weighted_hardy_d_ge_3
#print axioms YmqmMassGap3.tail_wall_clears_7
#print axioms YmqmMassGap3.global_A_rem_margin
#print axioms YmqmMassGap3.hardy_excludes_J_ge_9
#print axioms YmqmMassGap3.klein_four_kills_spin1
#print axioms YmqmMassGap3.no_hw_generator_J1
#print axioms YmqmMassGap3.core_sector_dims_verified
#print axioms YmqmMassGap3.bazley_projection_identity
#print axioms YmqmMassGap3.bazley_monotonicity
#print axioms YmqmMassGap3.certified_glueball_ordering_arith
#print axioms YmqmMassGap3.certified_glueball_gaps_arith
#print axioms YmqmMassGap3.certified_glueball_mass_ratio_arith
