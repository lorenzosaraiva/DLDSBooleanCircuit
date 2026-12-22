

import DLDS.NonHamiltonicity.GraphFormula.Derivability

 

namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
open DLDS.Compression.HorizontalCompressionInput

/-- Close the generated open proof over the fixed full list of graph hypotheses. -/
def schemaTree (edge : Nat → Nat → Bool) (n : Nat) : DLDS.NaturalDeduction.Tree :=
  closeOver (schemaContext edge n) (body edge n)

theorem schema_tree_proof (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) [DecidableRel g.edge]
    (noCycle : ¬ HasHamiltonianCycle g) :
    let t := schemaTree (adjacency g) g.n
    t.wellFormedB = true ∧ t.dependencies = [] ∧ t.conclusion = schemaFormula g := by
  dsimp only [schemaTree]
  have enough := g.atLeastThree
  have noCycle' := fun has => noCycle ((same_cycles g).mp has)
  refine ⟨closeOver_wellFormed _ _ (body_formed _ _ (by omega)), ?_, ?_⟩
  · apply List.eq_nil_iff_forall_not_mem.mpr
    intro f mem
    obtain ⟨used, absent⟩ := (mem_closeOver_dependencies _ _ f).mp mem
    rw [← graph_body g] at used
    exact absent (schema_contains _ _ (body_context _ _ enough noCycle' f used))
  · rw [closeOver_conclusion, curry_eq_chain, ← graph_body g, body_conclusion, schemaFormula_eq]
    rfl


end DLDS.NonHamiltonicity
