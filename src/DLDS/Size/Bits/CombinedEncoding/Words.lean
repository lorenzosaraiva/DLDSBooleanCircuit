import DLDS.Compression.SharingFamily.CombinedRoutesComplete
import DLDS.Flow.OccurrenceCover.Bounds.EncodedVertexHeight
import DLDS.Size.Graph.CombinedRoutesNodeParameters

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Flow.Size

theorem hc_node_level (k : Nat) (x : Vertex)
    (listed : x∈(DLDS.Compression.Output.execute k).state.graph.NODES) : x.LEVEL≤3*k+1 := by
  have member := execute_shapeKeys k (List.mem_map.mpr ⟨x,listed,rfl⟩)
  obtain ⟨prior,ho,same⟩ := List.mem_map.mp member
  change prior∈(ndTreeToGraph (DLDS.Size.SharingFamily.tree k)).NODES at ho
  have level := DLDS.Flow.AuthorizedRunPayload.encoded_height (DLDS.Size.SharingFamily.tree k) 0 1 prior ho
  have equal : prior.LEVEL=x.LEVEL := congrArg Prod.fst same
  rw [DLDS.Size.SharingFamily.tree_height] at level
  omega

theorem hc_path_word_bound (k : Nat) (a : Ancestral)
    (member : a∈(DLDS.Compression.Output.execute k).state.graph.PATHS) :
    a.COLOURS.length≤3*k+1 := by
  have frame := DLDS.Compression.Output.execute_frame k
  have walk := frame.realized a member
  have level := DLDS.Flow.AuthorizedColourWalk.level frame.levels walk
  cases word : a.COLOURS with
  | nil => simp [word]
  | cons colour tail =>
    obtain ⟨e,he,start,_,_⟩ := DLDS.Compression.SharingFamily.WalkImages.walk_cons_view walk word
    have listed : a.END∈(DLDS.Compression.Output.execute k).state.graph.NODES :=
      start ▸ (frame.incidence.attached e he).1
    have bounded := hc_node_level k a.END listed
    simp only [word,List.length_cons] at level ⊢
    omega

theorem hc_route_word_bound (k fuel : Nat) (x : Vertex) (r : _root_.DLDS.Flow.Routes.Route)
    (listed : x∈(DLDS.Compression.Output.execute k).state.graph.NODES)
    (member : r∈DLDS.Compression.Output.evaluate (DLDS.Compression.Output.execute k).state.productionList
      (DLDS.Compression.Output.execute k).state.graph fuel x) : r.2.length≤3*k+1 := by
  have frame := DLDS.Compression.Output.execute_frame k
  exact (DLDS.Flow.ProductionRows.evaluate_word_budget _ _ frame.levels
    (DLDS.Compression.Output.word_frame frame) fuel x r member).trans (hc_node_level k x listed)


end DLDS.Flow.Size
