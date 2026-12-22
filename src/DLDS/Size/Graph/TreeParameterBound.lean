import DLDS.Compression.Driver.ScanState
import DLDS.Flow.OccurrenceCover.Bounds.EncodedVertexHeight
import DLDS.Size.Graph.CombinedRoutesNodeParameters


open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput
open DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Size.GraphSymbolSize
open DLDS.Flow.Size (shapeKey)
namespace DLDS.Compression

theorem initial_parameters (t : DLDS.NaturalDeduction.Tree) :
    h (initial t).graph ≤ t.height ∧
      m (initial t).graph ≤ (DLDS.Compression.CoherentQuotient.vocabulary t).card := by
  constructor
  · apply DLDS.Size.GraphSymbolSize.maximum_le
    intro level member
    obtain ⟨v,hv,rfl⟩ := List.mem_map.mp member
    simpa using DLDS.Flow.AuthorizedRunPayload.encoded_height t 0 1 v hv
  · exact Nat.le_of_eq (DLDS.Compression.CompressionStructure.cardinality_eraseDups _).symm

theorem deduction_shapeKeys (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) :
    (DLDS.Compression.Ancestry.deduction s u v p).graph.NODES.map shapeKey ⊆ s.graph.NODES.map shapeKey :=
  DLDS.Flow.Size.filtered_shapeKeys s.graph.NODES u v (DLDS.Compression.Contraction.replacement u v) rfl

theorem contraction_shapeKeys (phase : Phase) (s : State) (u v : Vertex)
    (a : DLDS.Compression.Adaptive.Action s) (chosen : DLDS.Compression.GuardedContraction.action phase s u v = some a) :
    a.next.graph.NODES.map shapeKey ⊆ s.graph.NODES.map shapeKey := by
  cases phase with
  | mde => exact DLDS.Flow.Size.action_shapeKeys .mde s u v a chosen
  | mue =>
    cases matched : DLDS.Compression.Contraction.plan s.graph u v with
    | error message =>
      simp only [DLDS.Compression.GuardedContraction.action,matched] at chosen
      exact DLDS.Flow.Size.action_shapeKeys .mue s u v a chosen
    | ok p =>
      simp only [DLDS.Compression.GuardedContraction.action,matched] at chosen
      split at chosen
      · exact DLDS.Flow.Size.action_shapeKeys .mue s u v a chosen
      · split at chosen
        · cases chosen; exact deduction_shapeKeys s u v p
        · contradiction

theorem empty_action_shapeKeys (phase : Phase) (s : State) (u v : Vertex)
    (a : DLDS.Compression.Adaptive.Action s) (chosen : DLDS.Compression.EmptyRoute.action phase s u v = some a) :
    a.next.graph.NODES.map shapeKey ⊆ s.graph.NODES.map shapeKey := by
  cases selected : DLDS.Compression.GuardedContraction.action phase s u v with
  | some b =>
    simp only [DLDS.Compression.EmptyRoute.action,selected] at chosen
    cases chosen
    exact contraction_shapeKeys phase s u v _ selected
  | none => cases phase with
    | mde => simp [DLDS.Compression.EmptyRoute.action,selected] at chosen
    | mue =>
      cases matched : DLDS.Compression.EmptyRoute.plan s.graph u v with
      | error message => simp [DLDS.Compression.EmptyRoute.action,selected,matched] at chosen
      | ok p =>
        simp only [DLDS.Compression.EmptyRoute.action,selected,matched] at chosen
        split at chosen
        · cases chosen; exact deduction_shapeKeys s u v p
        · contradiction

theorem parameters_of_shapeKeys (d e : Graph)
    (sub : d.NODES.map shapeKey ⊆ e.NODES.map shapeKey) :
    h d ≤ h e ∧ m d ≤ m e := by
  constructor
  · apply DLDS.Size.GraphSymbolSize.maximum_le
    intro level member
    obtain ⟨v,hv,rfl⟩ := List.mem_map.mp member
    obtain ⟨prior,ho,same⟩ := List.mem_map.mp (sub (List.mem_map.mpr ⟨v,hv,rfl⟩))
    have levels : prior.LEVEL = v.LEVEL := congrArg Prod.fst same
    rw [← levels]
    exact DLDS.Size.GraphSymbolSize.level_le e prior ho
  · simp only [m, ← DLDS.Compression.CompressionStructure.cardinality_eraseDups]
    apply Finset.card_le_card
    intro formula member
    obtain ⟨v,hv,rfl⟩ := List.mem_map.mp (List.mem_toFinset.mp member)
    obtain ⟨prior,ho,same⟩ := List.mem_map.mp (sub (List.mem_map.mpr ⟨v,hv,rfl⟩))
    exact List.mem_toFinset.mpr (List.mem_map.mpr ⟨prior,ho,congrArg Prod.snd same⟩)


end DLDS.Compression
