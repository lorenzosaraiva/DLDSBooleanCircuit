import DLDS.Compression.Rules.MUE

 

namespace DLDS.Compression.ContractionAlgebra


theorem replacement_number (left right : Vertex) :
    (DLDS.Compression.Contraction.replacement left right).NUMBER = left.NUMBER := rfl

theorem endpoint_level (left right vertex : Vertex) (same : left.LEVEL = right.LEVEL) :
    (_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint left right (DLDS.Compression.Contraction.replacement left right) vertex).LEVEL =
      vertex.LEVEL := by
  by_cases first : vertex = left
  · subst vertex; simp [_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint, DLDS.Compression.Contraction.replacement]
  · by_cases second : vertex = right
    · subst vertex; simpa [_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint, DLDS.Compression.Contraction.replacement] using same
    · simp [_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint, first, second]

theorem rewrite_nodes (graph : Graph) (left right : Vertex) (plan : DLDS.Compression.Contraction.Plan) :
    (DLDS.Compression.Contraction.rewrite graph left right plan).NODES =
      (graph.NODES.filter fun vertex => vertex != right).map
        (fun vertex => if vertex == left then DLDS.Compression.Contraction.replacement left right else vertex) := rfl

theorem rewrite_numbers (graph : Graph) (left right : Vertex) (plan : DLDS.Compression.Contraction.Plan) :
    ((DLDS.Compression.Contraction.rewrite graph left right plan).NODES.map Vertex.NUMBER) =
      (graph.NODES.filter fun vertex => vertex != right).map Vertex.NUMBER := by
  rw [rewrite_nodes, List.map_map]
  apply List.map_congr_left
  intro vertex member
  by_cases same : vertex = left
  · subst vertex; simp [DLDS.Compression.Contraction.replacement]
  · simp [same]

theorem rewrite_numbers_nodup (graph : Graph) (left right : Vertex) (plan : DLDS.Compression.Contraction.Plan)
    (unique : (graph.NODES.map Vertex.NUMBER).Nodup) :
    ((DLDS.Compression.Contraction.rewrite graph left right plan).NODES.map Vertex.NUMBER).Nodup := by
  rw [rewrite_numbers]
  exact unique.sublist ((List.filter_sublist).map Vertex.NUMBER)


theorem rewrite_pending_survives (graph : Graph) (left right vertex : Vertex)
    (plan : DLDS.Compression.Contraction.Plan) (listed : vertex ∈ graph.NODES)
    (first : vertex ≠ left) (second : vertex ≠ right) :
    vertex ∈ (DLDS.Compression.Contraction.rewrite graph left right plan).NODES := by
  rw [rewrite_nodes]
  apply List.mem_map.mpr
  exact ⟨vertex, List.mem_filter.mpr ⟨listed, by simpa using second⟩, by simp [first]⟩


end DLDS.Compression.ContractionAlgebra
