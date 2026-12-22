import DLDS.Compression.Driver.ScanState

 

section
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Size.SharingChain


theorem input_exponential (k : Nat) : 2^k ≤ (DLDS.Size.SharingFamily.tree k).nodeCount := by
  have exactCount := DLDS.Size.SharingFamily.tree_nodes k
  have positive : 1 ≤ 2^k := Nat.one_le_pow k 2 (by omega)
  omega

theorem input_height (k : Nat) : (DLDS.Size.SharingFamily.tree k).height ≤ 3*k+1 :=
  le_of_eq (DLDS.Size.SharingFamily.tree_height k)

theorem input_vocabulary (k : Nat) :
    (DLDS.Compression.CoherentQuotient.vocabulary (DLDS.Size.SharingFamily.tree k)).card ≤ 4*k+2 :=
  DLDS.Size.SharingFamily.vocabulary k


end DLDS.Size.SharingChain

end
section
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Size.SharingChain
set_option maxRecDepth 4000

theorem frame_goal {k : Nat} {s : State} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) :
    DLDS.Compression.goalCheck (DLDS.Size.SharingFamily.tree k).conclusion s = true := by
  change DLDS.hasGoal (DLDS.Size.SharingFamily.tree k).conclusion s.graph = true
  apply (DLDS.Flow.Goal.hasRoot_iff _ _).mpr
  exact ⟨DLDS.Compression.SharingFamily.Prefix.originalRoot k,frame.root.1,
    by rw [frame.root.2]; rfl,DLDS.Compression.SharingFamily.Prefix.root_formula k⟩


end DLDS.Size.SharingChain

end
