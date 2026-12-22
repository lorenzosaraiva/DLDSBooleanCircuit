import DLDS.Compression.ContractionScan.Driver
import DLDS.NonHamiltonicity.CoveringProof.ShortTrees
import DLDS.NonHamiltonicity.GraphProof.PathChecked
import DLDS.NonHamiltonicity.SchemaWitness.Rows
import DLDS.NonHamiltonicity.SchemaWitness.Counting
import DLDS.NonHamiltonicity.SchemaWitness.Graphs
import DLDS.NonHamiltonicity.SchemaWitness.Weight

 

namespace DLDS.NonHamiltonicity
open DLDS.Flow DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness
open DLDS.Flow.FlowBranchingGridBridge DLDS.Compression.HorizontalCompressionInput
open private every_encoded_node from DLDS.NonHamiltonicity.SchemaWitness.Rows

/-- A vertex without a premise in an encoded tree is an assumption leaf. -/
theorem encoded_sources_marked (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB = true) :
    OnGraph.SourcesMarked (ndTreeToGraph t) := by
  let d := ndTreeToGraph t
  apply every_encoded_node t 0 1 d wf (t.height + 1) (by omega) (fun _ h => h) (fun _ _ => rfl)
  intro s l k _ _ _ inc h
  rw [predsOf_eq,inc _ (encodeNDTreeAt_root_mem_nodes ..),← predsOf_eq] at h
  cases s with
  | hyp => rfl
  | intro a b u =>
    rw [encoded_intro_root_preds] at h
    contradiction
  | elim a b u z =>
    rw [encoded_elim_root_preds] at h
    contradiction


/-- The generated positional proof yields a graph-valid witness with its original dimension bounds. -/
theorem schema_tree_flow_witness (g : HamiltonianContext.Positional.Graph)
    (noCycle : ¬ HamiltonianContext.Positional.HasHamiltonianCycle g) :
    letI : DecidableRel g.edge := fun _ _ => Classical.propDecidable _
    let t := schemaTree (adjacency g) g.n
    let d := ndTreeToGraph t
    let r := (encodeNDTreeAt t 0 1).root
    Valid d ∧ UniqueRootAt d r ∧ r.FORMULA = schemaFormula g ∧
      t.height ≤ (g.n+3)^2+4+(3*g.n^3+3*g.n) ∧
      (DLDS.Compression.CoherentQuotient.vocabulary t).card ≤ 7*(g.n+2)^4+(3*g.n^3+3*g.n) := by
  classical
  have h := schema_tree_proof g noCycle
  exact ⟨tree_valid _ h.1 h.2.1,(schema_tree_flow_witness_with g noCycle).2⟩


open HamiltonianContext.Positional DLDS.NonHamiltonicity.GraphProof

/-- Check every local position using only the graph and the supplied certificate. -/
theorem no_cycle_iff_checks (g : HamiltonianContext.Positional.Graph) :
    ¬ HasHamiltonianCycle g ↔ ∃ (d : _root_.Graph) (r : Vertex) (c : Certificate),
      RootAt d r ∧ r.FORMULA = schemaFormula g ∧
      ∀ i ∈ Positions.positions d, Positions.check (ProductionRows.kernel (productions d)) d c i = true := by
  rw [← schema_derivable_iff,DLDS.Compression.derivable_iff_valid]
  constructor
  · rintro ⟨d,r,valid,root,goal⟩
    exact ⟨d,r,_,root,goal,(Positions.positions_pass_iff ..).mpr (Certificate.generated_formation _ _ valid)⟩
  · rintro ⟨d,r,c,root,goal,checks⟩
    exact ⟨d,r,Certificate.formation_valid _ _ _ ((Positions.positions_pass_iff ..).mp checks),root,goal⟩


theorem valid_root (g : HamiltonianContext.Positional.Graph) :
    ¬ HasHamiltonianCycle g ↔ ∃ (d : _root_.Graph) (r : Vertex), Valid d ∧ RootAt d r ∧ r.FORMULA = schemaFormula g :=
  (schema_derivable_iff g).symm.trans (DLDS.Compression.derivable_iff_valid _)

theorem Covering.valid_root (g : HamiltonianContext.Positional.Graph) :
    ¬ HasHamiltonianCycle g ↔ ∃ (d : _root_.Graph) (r : Vertex), Valid d ∧ RootAt d r ∧ r.FORMULA = Covering.graphGoal g :=
  (Covering.derivable_iff g).symm.trans (DLDS.Compression.derivable_iff_valid _)


end DLDS.NonHamiltonicity
