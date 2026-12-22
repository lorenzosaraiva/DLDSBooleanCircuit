import DLDS.NonHamiltonicity.CoveringProof.Equivalence

 

namespace DLDS.Flow.DerivedProductions
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.Certificate

theorem same_bits {g bits} (pass : DLDS.Flow.verifyGoal g bits = true) :
    DLDS.Size.Witness.verifyGoal g bits = true := DLDS.Size.Witness.of_combinedRoutes_verifyGoal g bits pass


namespace Identity
set_option cbv.warning false
end Identity

namespace Incompatible
set_option cbv.warning false
set_option maxRecDepth 65536


end Incompatible
end DLDS.Flow.DerivedProductions


section
namespace DLDS.Flow.DerivedProductions
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput

/-- A formula has a closed derivation exactly when it is the conclusion of a well-formed deduction tree with empty dependencies. -/
theorem _root_.DLDS.Flow.derivable_iff_valid_root (g : Formula) : DLDS.NaturalDeduction.Derives [] g ↔
    ∃t : DLDS.NaturalDeduction.Tree, t.wellFormedB=true ∧ t.dependencies=[] ∧ t.conclusion=g := by
  constructor
  · intro h
    obtain ⟨t,wf,eq,support⟩ := BranchingGrid.derives_has_finite_tree h
    exact ⟨t,wf,List.eq_nil_iff_forall_not_mem.mpr (fun f hf => List.not_mem_nil (support f hf)),eq⟩
  · rintro ⟨t,wf,cl,eq⟩
    exact extracted_certificate_sound wf eq cl


end DLDS.Flow.DerivedProductions

end
section
namespace DLDS.Flow.DerivedProductions
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.NonHamiltonicity.HamiltonianContext.Positional


end DLDS.Flow.DerivedProductions

end
section
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Flow.DerivedProductions
theorem encoded_tree_combinedRoutes (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (closed : t.dependencies=[]) :
    DLDS.Flow.verifyGoal t.conclusion (DLDS.Encoding.encode
      ⟨ndTreeToGraph t,DLDS.Flow.ProductionRows.treeProductions t,DLDS.Compression.Output.certificate (DLDS.Compression.initial t)⟩)=true := by
  rw [DLDS.Flow.verifyGoal_encode]
  exact Bool.and_eq_true_iff.mpr ⟨DLDS.Compression.initial_check t wf closed, DLDS.Compression.initial_goal t⟩
end DLDS.Flow.DerivedProductions

end
