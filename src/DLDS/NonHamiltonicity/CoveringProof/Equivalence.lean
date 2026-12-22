import DLDS.NonHamiltonicity.CoveringProof.Formula
import DLDS.NonHamiltonicity.GraphFormula.Certificates

 

namespace DLDS.NonHamiltonicity.Covering
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.NonHamiltonicity DLDS.Compression.HorizontalCompressionInput DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding

def naiveTree (edge : Nat → Nat → Bool) (n : Nat) : DLDS.NaturalDeduction.Tree := closeOver (context edge n) (body edge n)

theorem naive_checked (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) [DecidableRel g.edge] (noCycle : ¬HasHamiltonianCycle g) :
    let t := naiveTree (adjacency g) g.n
    t.wellFormedB=true ∧ t.dependencies=[] ∧ t.conclusion=graphGoal g := by
  have standard := schema_tree_proof g noCycle
  have used (f) (mem : f∈(body (adjacency g) g.n).dependencies) : f∈schemaContext (adjacency g) g.n := by
    by_contra missing
    have live := (mem_closeOver_dependencies _ _ f).mpr ⟨mem,missing⟩
    change f∈(schemaTree (adjacency g) g.n).dependencies at live
    rw [standard.2.1] at live
    exact List.not_mem_nil live
  refine ⟨closeOver_wellFormed _ _ (body_formed _ _ (by have := g.atLeastThree; omega)),?_,?_⟩
  · apply List.eq_nil_iff_forall_not_mem.mpr
    intro f h
    obtain ⟨a,b⟩ := (mem_closeOver_dependencies _ _ f).mp h
    exact b (List.mem_append_left _ (used _ a))
  · rw [graphGoal_eq,naiveTree,closeOver_conclusion,curry_eq_chain]
    exact congrArg (chain _) (caseTree_conclusion ..)

private theorem cover_true {g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph} (cycle : Cycle g) (v : Nat) (hv : v∈vertices g.n) :
    Truth (valuation canonicalNames cycle) (cover g.n v) := by
  obtain ⟨lo,hi⟩ := (vertices_member ..).mp hv
  obtain ⟨i,ilo,ihi,selected⟩ := cycle.covers v lo hi
  apply chain_true_of_false_member _ _ _ (position i v >> result)
  · exact List.mem_map.mpr ⟨i,(vertices_member ..).mpr ⟨ilo,ihi⟩,rfl⟩
  · intro cont
    exact (valuation_encode canonicalNames cycle .result).mp
      (cont ((valuation_encode canonicalNames cycle (.position i v)).mpr selected))

/-- The covering graph formula has a closed derivation exactly when the graph has no Hamiltonian cycle. -/
theorem derivable_iff (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) :
    DLDS.NaturalDeduction.Derives [] (graphGoal g) ↔ ¬HasHamiltonianCycle g := by
  classical
  constructor
  · intro proof cycle
    obtain ⟨c⟩ := (same_cycles g).mpr cycle
    rw [graphGoal_eq] at proof
    have truth := derives_truth (valuation canonicalNames c) proof (by simp)
    obtain ⟨ws,checks⟩ := schema_context_checked (adjacency g) g.n
    have admissible := contextCheckB_sound (dataOf g) (data_checked g) _ ws checks
    apply (valuation_encode canonicalNames c .result).mp
    apply DLDS.NonHamiltonicity.DerivationToGraph.truth_tail_of_chain _ _ _ truth
    intro f hf
    rcases List.mem_append.mp hf with orig|added
    · exact admissible_true _ c (admissible _ orig)
    · obtain ⟨v,member,rfl⟩ := List.mem_map.mp added
      exact cover_true c v member
  · intro h
    obtain ⟨wf,closed,concl⟩ := naive_checked g h
    exact extracted_certificate_sound wf concl closed


end DLDS.NonHamiltonicity.Covering
