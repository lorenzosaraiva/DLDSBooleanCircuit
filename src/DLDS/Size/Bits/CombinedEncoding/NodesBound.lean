import DLDS.Compression.SharingFamily.CombinedRoutesComplete
import DLDS.Flow.OccurrenceCover.Bounds.EncodedVertexHeight
import DLDS.Size.Graph.CombinedRoutesNodeParameters

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Flow.Size

theorem hc_node_classes (k : Nat) :
    (DLDS.Compression.Output.execute k).state.graph.NODES.length ≤
      ((DLDS.Size.SharingFamily.tree k).height+1)*(DLDS.Compression.CoherentQuotient.vocabulary (DLDS.Size.SharingFamily.tree k)).card := by
  have frame := DLDS.Compression.Output.execute_frame k
  have unique := normal_shapeKeys_nodup (DLDS.Compression.Output.execute k).state.graph.NODES
    (List.Nodup.of_map Vertex.NUMBER frame.numbers) (DLDS.Compression.Output.execute_phases k).2.1
  have subset : ((DLDS.Compression.Output.execute k).state.graph.NODES.map shapeKey).toFinset ⊆
      (Finset.range ((DLDS.Size.SharingFamily.tree k).height+1)) ×ˢ
        (DLDS.Compression.CoherentQuotient.vocabulary (DLDS.Size.SharingFamily.tree k)) := by
    intro key member
    obtain ⟨x,hx,rfl⟩ := List.mem_map.mp (List.mem_toFinset.mp member)
    have priorKey := execute_shapeKeys k (List.mem_map.mpr ⟨x,hx,rfl⟩)
    obtain ⟨prior,listed,same⟩ := List.mem_map.mp priorKey
    change prior∈(ndTreeToGraph (DLDS.Size.SharingFamily.tree k)).NODES at listed
    have fields : prior.LEVEL=x.LEVEL ∧ prior.FORMULA=x.FORMULA := by
      simpa only [shapeKey,Prod.mk.injEq] using same
    have level := DLDS.Flow.AuthorizedRunPayload.encoded_height (DLDS.Size.SharingFamily.tree k) 0 1 prior listed
    refine Finset.mem_product.mpr ⟨Finset.mem_range.mpr ?_, ?_⟩
    · dsimp only [shapeKey]; omega
    · exact List.mem_toFinset.mpr (List.mem_map.mpr ⟨prior,listed,fields.2⟩)
  have bound := Finset.card_le_card subset
  simpa only [List.toFinset_card_of_nodup unique,List.length_map,
    Finset.card_product,Finset.card_range] using bound

theorem hc_nodes_polynomial (k : Nat) :
    (DLDS.Compression.Output.execute k).state.graph.NODES.length ≤ (3*k+2)*(4*k+2) := by
  apply (hc_node_classes k).trans
  rw [DLDS.Size.SharingFamily.tree_height]
  have vocabulary := DLDS.Size.SharingFamily.vocabulary k
  calc
    _ = (3*k+2)*(DLDS.Compression.CoherentQuotient.vocabulary (DLDS.Size.SharingFamily.tree k)).card := by ring
    _ ≤ (3*k+2)*(4*k+2) := Nat.mul_le_mul_left _ vocabulary


end DLDS.Flow.Size
