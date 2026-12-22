import DLDS.Compression.ContractionScan.Driver
import DLDS.Instances.Registered.Premises

 

namespace DLDS.Instances.E3
def compressedGraph : Graph := DLDS.Compression.compress tree

/-- The compressed deduction graph for this instance satisfies flow validity. -/
theorem compressed_valid : DLDS.Flow.Valid compressedGraph :=
  (DLDS.Compression.compress_valid tree Guarded.formed Guarded.closed).1
end DLDS.Instances.E3

namespace DLDS.Instances.E4
def compressedGraph : Graph := DLDS.Compression.compress tree

/-- The compressed deduction graph for this instance satisfies flow validity. -/
theorem compressed_valid : DLDS.Flow.Valid compressedGraph :=
  (DLDS.Compression.compress_valid tree Guarded.formed Guarded.closed).1
end DLDS.Instances.E4

namespace DLDS.Instances.K2_2K1
def compressedGraph : Graph := DLDS.Compression.compress tree

/-- The compressed deduction graph for this instance satisfies flow validity. -/
theorem compressed_valid : DLDS.Flow.Valid compressedGraph :=
  (DLDS.Compression.compress_valid tree Guarded.formed Guarded.closed).1
end DLDS.Instances.K2_2K1

namespace DLDS.Instances.K2_K1
def compressedGraph : Graph := DLDS.Compression.compress tree

/-- The compressed deduction graph for this instance satisfies flow validity. -/
theorem compressed_valid : DLDS.Flow.Valid compressedGraph :=
  (DLDS.Compression.compress_valid tree Guarded.formed Guarded.closed).1
end DLDS.Instances.K2_K1

namespace DLDS.Instances.K3_K1
def compressedGraph : Graph := DLDS.Compression.compress tree

/-- The compressed deduction graph for this instance satisfies flow validity. -/
theorem compressed_valid : DLDS.Flow.Valid compressedGraph :=
  (DLDS.Compression.compress_valid tree Guarded.formed Guarded.closed).1
end DLDS.Instances.K3_K1

namespace DLDS.Instances.P3
def compressedGraph : Graph := DLDS.Compression.compress tree

/-- The compressed deduction graph for this instance satisfies flow validity. -/
theorem compressed_valid : DLDS.Flow.Valid compressedGraph :=
  (DLDS.Compression.compress_valid tree Guarded.formed Guarded.closed).1
end DLDS.Instances.P3

namespace DLDS.Instances.P3_K1
def compressedGraph : Graph := DLDS.Compression.compress tree

/-- The compressed deduction graph for this instance satisfies flow validity. -/
theorem compressed_valid : DLDS.Flow.Valid compressedGraph :=
  (DLDS.Compression.compress_valid tree Guarded.formed Guarded.closed).1
end DLDS.Instances.P3_K1

namespace DLDS.Instances.P4
def compressedGraph : Graph := DLDS.Compression.compress tree

/-- The compressed deduction graph for this instance satisfies flow validity. -/
theorem compressed_valid : DLDS.Flow.Valid compressedGraph :=
  (DLDS.Compression.compress_valid tree Guarded.formed Guarded.closed).1
end DLDS.Instances.P4

namespace DLDS.Instances.Paw
def compressedGraph : Graph := DLDS.Compression.compress tree

/-- The compressed deduction graph for this instance satisfies flow validity. -/
theorem compressed_valid : DLDS.Flow.Valid compressedGraph :=
  (DLDS.Compression.compress_valid tree Guarded.formed Guarded.closed).1
end DLDS.Instances.Paw

namespace DLDS.Instances.Star
def compressedGraph : Graph := DLDS.Compression.compress tree

/-- The compressed deduction graph for this instance satisfies flow validity. -/
theorem compressed_valid : DLDS.Flow.Valid compressedGraph :=
  (DLDS.Compression.compress_valid tree Guarded.formed Guarded.closed).1
end DLDS.Instances.Star

namespace DLDS.Instances.TwoK2
def compressedGraph : Graph := DLDS.Compression.compress tree

/-- The compressed deduction graph for this instance satisfies flow validity. -/
theorem compressed_valid : DLDS.Flow.Valid compressedGraph :=
  (DLDS.Compression.compress_valid tree Guarded.formed Guarded.closed).1
end DLDS.Instances.TwoK2

namespace DLDS.NonHamiltonicity
open HamiltonianContext.Positional DLDS.NaturalDeduction

private theorem use_context {Γ : List Formula} (xs : List Formula) (z : Formula)
    (contains : ∀ f ∈ xs, f ∈ Γ) (derivation : Derives Γ (chain xs z)) : Derives Γ z := by
  induction xs with
  | nil => exact derivation
  | cons a as ih =>
    exact ih (fun f hf => contains f (List.mem_cons_of_mem a hf))
      (.elim derivation (.hyp (contains a List.mem_cons_self)))

private theorem abstract_context (xs Γ : List Formula) (z : Formula)
    (proof : Derives (xs.reverse ++ Γ) z) : Derives Γ (chain xs z) := by
  induction xs generalizing Γ with
  | nil => simpa using proof
  | cons a as ih =>
    apply Derives.intro
    apply ih
    simpa [List.reverse_cons,List.append_assoc] using proof

/-- Closed derivations remain valid when their curried list of hypotheses is enlarged. -/
private theorem extend_context (xs ys : List Formula) (z : Formula)
    (covered : xs.all (fun f => ys.any (formulaEqB f)) = true)
    (proof : Derives [] (chain xs z)) : Derives [] (chain ys z) := by
  apply abstract_context
  refine use_context xs z ?_ (proof.mono (by simp))
  intro f hf
  obtain ⟨y,hy,he⟩ := List.any_eq_true.mp (List.all_eq_true.mp covered f hf)
  rw [← (formulaEqB_iff f y).mp he] at hy
  simpa using hy

private theorem no_cycle_of_registered_derivation (source : SourceGraphData) (checked : graphCheckB source=true)
    (xs : List Formula)
    (covered : xs.all (fun f => (schemaContext (fun u v => decide (sourceEdge source u v)) source.n).any (formulaEqB f)) = true)
    (proof : Derives [] (chain xs (q canonicalNames))) : ¬ HasHamiltonianCycle (formalGraph source checked) := by
  letI : DecidableRel (formalGraph source checked).edge := fun u v => inferInstanceAs (Decidable (sourceEdge source u v))
  apply (schema_derivable_iff _).mp
  rw [schemaFormula_eq]
  exact extend_context _ _ _ covered proof

end DLDS.NonHamiltonicity


namespace DLDS.Instances.E3.Guarded
open DLDS.NonHamiltonicity.HamiltonianContext.Positional
theorem _root_.DLDS.Instances.E3.no_hamiltonian_cycle : ¬HasHamiltonianCycle (formalGraph DLDS.Instances.E3.sourceData source_checked) := by
  obtain ⟨v, hr, hf⟩ := (DLDS.Compression.compress_valid DLDS.Instances.E3.tree formed closed).2
  have derivation := (DLDS.Flow.main DLDS.Instances.E3.compressedGraph ⟨DLDS.Instances.E3.compressedGraph,[]⟩).2.2.2.1
    DLDS.Instances.E3.compressed_valid v hr.1 (List.isEmpty_iff.mpr hr.2)
  rw [hf, goal_eq] at derivation
  apply DLDS.NonHamiltonicity.no_cycle_of_registered_derivation _ source_checked DLDS.Instances.E3.context _ derivation
  set_option maxRecDepth 16384 in decide_cbv
end DLDS.Instances.E3.Guarded

namespace DLDS.Instances.E4.Guarded
open DLDS.NonHamiltonicity.HamiltonianContext.Positional
theorem _root_.DLDS.Instances.E4.no_hamiltonian_cycle : ¬HasHamiltonianCycle (formalGraph DLDS.Instances.E4.sourceData source_checked) := by
  obtain ⟨v, hr, hf⟩ := (DLDS.Compression.compress_valid DLDS.Instances.E4.tree formed closed).2
  have derivation := (DLDS.Flow.main DLDS.Instances.E4.compressedGraph ⟨DLDS.Instances.E4.compressedGraph,[]⟩).2.2.2.1
    DLDS.Instances.E4.compressed_valid v hr.1 (List.isEmpty_iff.mpr hr.2)
  rw [hf, goal_eq] at derivation
  apply DLDS.NonHamiltonicity.no_cycle_of_registered_derivation _ source_checked DLDS.Instances.E4.context _ derivation
  set_option maxRecDepth 16384 in decide_cbv
end DLDS.Instances.E4.Guarded

namespace DLDS.Instances.K2_2K1.Guarded
open DLDS.NonHamiltonicity.HamiltonianContext.Positional
theorem _root_.DLDS.Instances.K2_2K1.no_hamiltonian_cycle : ¬HasHamiltonianCycle (formalGraph DLDS.Instances.K2_2K1.sourceData source_checked) := by
  obtain ⟨v, hr, hf⟩ := (DLDS.Compression.compress_valid DLDS.Instances.K2_2K1.tree formed closed).2
  have derivation := (DLDS.Flow.main DLDS.Instances.K2_2K1.compressedGraph ⟨DLDS.Instances.K2_2K1.compressedGraph,[]⟩).2.2.2.1
    DLDS.Instances.K2_2K1.compressed_valid v hr.1 (List.isEmpty_iff.mpr hr.2)
  rw [hf, goal_eq] at derivation
  apply DLDS.NonHamiltonicity.no_cycle_of_registered_derivation _ source_checked DLDS.Instances.K2_2K1.context _ derivation
  set_option maxRecDepth 16384 in decide_cbv
end DLDS.Instances.K2_2K1.Guarded

namespace DLDS.Instances.K2_K1.Guarded
open DLDS.NonHamiltonicity.HamiltonianContext.Positional
theorem _root_.DLDS.Instances.K2_K1.no_hamiltonian_cycle : ¬HasHamiltonianCycle (formalGraph DLDS.Instances.K2_K1.sourceData source_checked) := by
  obtain ⟨v, hr, hf⟩ := (DLDS.Compression.compress_valid DLDS.Instances.K2_K1.tree formed closed).2
  have derivation := (DLDS.Flow.main DLDS.Instances.K2_K1.compressedGraph ⟨DLDS.Instances.K2_K1.compressedGraph,[]⟩).2.2.2.1
    DLDS.Instances.K2_K1.compressed_valid v hr.1 (List.isEmpty_iff.mpr hr.2)
  rw [hf, goal_eq] at derivation
  apply DLDS.NonHamiltonicity.no_cycle_of_registered_derivation _ source_checked DLDS.Instances.K2_K1.context _ derivation
  set_option maxRecDepth 16384 in decide_cbv
end DLDS.Instances.K2_K1.Guarded

namespace DLDS.Instances.K3_K1.Guarded
open DLDS.NonHamiltonicity.HamiltonianContext.Positional
theorem _root_.DLDS.Instances.K3_K1.no_hamiltonian_cycle : ¬HasHamiltonianCycle (formalGraph DLDS.Instances.K3_K1.sourceData source_checked) := by
  obtain ⟨v, hr, hf⟩ := (DLDS.Compression.compress_valid DLDS.Instances.K3_K1.tree formed closed).2
  have derivation := (DLDS.Flow.main DLDS.Instances.K3_K1.compressedGraph ⟨DLDS.Instances.K3_K1.compressedGraph,[]⟩).2.2.2.1
    DLDS.Instances.K3_K1.compressed_valid v hr.1 (List.isEmpty_iff.mpr hr.2)
  rw [hf, goal_eq] at derivation
  apply DLDS.NonHamiltonicity.no_cycle_of_registered_derivation _ source_checked DLDS.Instances.K3_K1.context _ derivation
  set_option maxRecDepth 16384 in decide_cbv
end DLDS.Instances.K3_K1.Guarded

namespace DLDS.Instances.P3.Guarded
open DLDS.NonHamiltonicity.HamiltonianContext.Positional
theorem _root_.DLDS.Instances.P3.no_hamiltonian_cycle : ¬HasHamiltonianCycle (formalGraph DLDS.Instances.P3.sourceData source_checked) := by
  obtain ⟨v, hr, hf⟩ := (DLDS.Compression.compress_valid DLDS.Instances.P3.tree formed closed).2
  have derivation := (DLDS.Flow.main DLDS.Instances.P3.compressedGraph ⟨DLDS.Instances.P3.compressedGraph,[]⟩).2.2.2.1
    DLDS.Instances.P3.compressed_valid v hr.1 (List.isEmpty_iff.mpr hr.2)
  rw [hf, goal_eq] at derivation
  apply DLDS.NonHamiltonicity.no_cycle_of_registered_derivation _ source_checked DLDS.Instances.P3.context _ derivation
  set_option maxRecDepth 16384 in decide_cbv
end DLDS.Instances.P3.Guarded

namespace DLDS.Instances.P3_K1.Guarded
open DLDS.NonHamiltonicity.HamiltonianContext.Positional
theorem _root_.DLDS.Instances.P3_K1.no_hamiltonian_cycle : ¬HasHamiltonianCycle (formalGraph DLDS.Instances.P3_K1.sourceData source_checked) := by
  obtain ⟨v, hr, hf⟩ := (DLDS.Compression.compress_valid DLDS.Instances.P3_K1.tree formed closed).2
  have derivation := (DLDS.Flow.main DLDS.Instances.P3_K1.compressedGraph ⟨DLDS.Instances.P3_K1.compressedGraph,[]⟩).2.2.2.1
    DLDS.Instances.P3_K1.compressed_valid v hr.1 (List.isEmpty_iff.mpr hr.2)
  rw [hf, goal_eq] at derivation
  apply DLDS.NonHamiltonicity.no_cycle_of_registered_derivation _ source_checked DLDS.Instances.P3_K1.context _ derivation
  set_option maxRecDepth 16384 in decide_cbv
end DLDS.Instances.P3_K1.Guarded

namespace DLDS.Instances.P4.Guarded
open DLDS.NonHamiltonicity.HamiltonianContext.Positional
theorem _root_.DLDS.Instances.P4.no_hamiltonian_cycle : ¬HasHamiltonianCycle (formalGraph DLDS.Instances.P4.sourceData source_checked) := by
  obtain ⟨v, hr, hf⟩ := (DLDS.Compression.compress_valid DLDS.Instances.P4.tree formed closed).2
  have derivation := (DLDS.Flow.main DLDS.Instances.P4.compressedGraph ⟨DLDS.Instances.P4.compressedGraph,[]⟩).2.2.2.1
    DLDS.Instances.P4.compressed_valid v hr.1 (List.isEmpty_iff.mpr hr.2)
  rw [hf, goal_eq] at derivation
  apply DLDS.NonHamiltonicity.no_cycle_of_registered_derivation _ source_checked DLDS.Instances.P4.context _ derivation
  set_option maxRecDepth 16384 in decide_cbv
end DLDS.Instances.P4.Guarded

namespace DLDS.Instances.Paw.Guarded
open DLDS.NonHamiltonicity.HamiltonianContext.Positional
theorem _root_.DLDS.Instances.Paw.no_hamiltonian_cycle : ¬HasHamiltonianCycle (formalGraph DLDS.Instances.Paw.sourceData source_checked) := by
  obtain ⟨v, hr, hf⟩ := (DLDS.Compression.compress_valid DLDS.Instances.Paw.tree formed closed).2
  have derivation := (DLDS.Flow.main DLDS.Instances.Paw.compressedGraph ⟨DLDS.Instances.Paw.compressedGraph,[]⟩).2.2.2.1
    DLDS.Instances.Paw.compressed_valid v hr.1 (List.isEmpty_iff.mpr hr.2)
  rw [hf, goal_eq] at derivation
  apply DLDS.NonHamiltonicity.no_cycle_of_registered_derivation _ source_checked DLDS.Instances.Paw.context _ derivation
  set_option maxRecDepth 16384 in decide_cbv
end DLDS.Instances.Paw.Guarded

namespace DLDS.Instances.Star.Guarded
open DLDS.NonHamiltonicity.HamiltonianContext.Positional
theorem _root_.DLDS.Instances.Star.no_hamiltonian_cycle : ¬HasHamiltonianCycle (formalGraph DLDS.Instances.Star.sourceData source_checked) := by
  obtain ⟨v, hr, hf⟩ := (DLDS.Compression.compress_valid DLDS.Instances.Star.tree formed closed).2
  have derivation := (DLDS.Flow.main DLDS.Instances.Star.compressedGraph ⟨DLDS.Instances.Star.compressedGraph,[]⟩).2.2.2.1
    DLDS.Instances.Star.compressed_valid v hr.1 (List.isEmpty_iff.mpr hr.2)
  rw [hf, goal_eq] at derivation
  apply DLDS.NonHamiltonicity.no_cycle_of_registered_derivation _ source_checked DLDS.Instances.Star.context _ derivation
  set_option maxRecDepth 16384 in decide_cbv
end DLDS.Instances.Star.Guarded

namespace DLDS.Instances.TwoK2.Guarded
open DLDS.NonHamiltonicity.HamiltonianContext.Positional
theorem _root_.DLDS.Instances.TwoK2.no_hamiltonian_cycle : ¬HasHamiltonianCycle (formalGraph DLDS.Instances.TwoK2.sourceData source_checked) := by
  obtain ⟨v, hr, hf⟩ := (DLDS.Compression.compress_valid DLDS.Instances.TwoK2.tree formed closed).2
  have derivation := (DLDS.Flow.main DLDS.Instances.TwoK2.compressedGraph ⟨DLDS.Instances.TwoK2.compressedGraph,[]⟩).2.2.2.1
    DLDS.Instances.TwoK2.compressed_valid v hr.1 (List.isEmpty_iff.mpr hr.2)
  rw [hf, goal_eq] at derivation
  apply DLDS.NonHamiltonicity.no_cycle_of_registered_derivation _ source_checked DLDS.Instances.TwoK2.context _ derivation
  set_option maxRecDepth 16384 in decide_cbv
end DLDS.Instances.TwoK2.Guarded
