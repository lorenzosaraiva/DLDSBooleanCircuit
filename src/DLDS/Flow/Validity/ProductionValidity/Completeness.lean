import DLDS.Flow.Validity.ProductionValidity.Root


section
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Flow.Semantic.BranchingGrid
open DLDS.Flow.FlowBranchingGridBridge

namespace DLDS.ProofSearch.GridSearch


end DLDS.ProofSearch.GridSearch

end
section
namespace DLDS.Flow.ProductionValidity
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput
theorem package_root (p : DLDS.ReceiverPackage) (goal : Formula)
    (ok : DLDS.Flow.verifyGoal goal (DLDS.Encoding.encode p)=true) :
    DLDS.Flow.ValidWith p.productionList p.graph ∧ ∃ v, RootAt p.graph v ∧ v.FORMULA=goal := by
  rw [DLDS.Flow.verifyGoal_encode,DLDS.Flow.checkGoal_iff] at ok
  obtain ⟨pass,v,hv,ht,eq⟩ := ok
  exact ⟨(DLDS.Flow.views ..).1.mpr ⟨p.certificate,pass⟩,v,⟨hv,List.isEmpty_iff.mp ht⟩,eq⟩

/-- The production list of a closed, well-formed deduction tree validates its graph encoding, which has a root labelled by the tree conclusion. -/
theorem _root_.DLDS.Flow.encoded_tree_valid_with (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    DLDS.Flow.ValidWith (DLDS.Flow.ProductionRows.treeProductions t) (ndTreeToGraph t) ∧
      ∃v, RootAt (ndTreeToGraph t) v ∧ v.FORMULA=t.conclusion :=
  package_root _ _ (DLDS.Flow.DerivedProductions.encoded_tree_combinedRoutes t wf closed)


set_option cbv.warning false

end DLDS.Flow.ProductionValidity

end
section
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.NonHamiltonicity.HamiltonianContext.Positional
namespace DLDS.Flow.ProductionValidity
/-- If some production list validates a graph, the formula of each listed terminal vertex has a closed derivation. -/
theorem _root_.DLDS.Flow.sound_of_some_productions (d : _root_.Graph) (existsProductions : ∃ productionList,DLDS.Flow.ValidWith productionList d) :
    ∀v∈d.NODES, (Graph.neighborhood.outgoing v d).isEmpty=true → DLDS.NaturalDeduction.Derives [] v.FORMULA := by
  obtain ⟨productionList,valid⟩ := existsProductions
  exact terminal_derivable productionList d valid


end DLDS.Flow.ProductionValidity

end
