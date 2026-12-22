import DLDS.Compression.Export.CompactCounts
import DLDS.Size.Bits.ProductionEncoding.PackageBounds


open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Flow.Compact

theorem filtered_numbers (xs : List Vertex) (u v fresh : Vertex) (same : fresh.NUMBER = u.NUMBER) :
    (((xs.filter fun x => x != v).map fun x => if x == u then fresh else x).map Vertex.NUMBER) ⊆
      xs.map Vertex.NUMBER := by
  intro n hn
  obtain ⟨x,hx,rfl⟩ := List.mem_map.mp hn
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp hx
  refine List.mem_map.mpr ⟨prior,(List.mem_filter.mp ho).1,?_⟩
  by_cases equal : prior=u
  · subst prior; simp [same]
  · simp [equal]

theorem next_numbers (phase : Phase) (s : State) (u v : Vertex) (name : String) (z : State)
    (chosen : DLDS.Compression.Ancestry.AncestrySchedule.next phase s u v = some (name,z)) :
    z.graph.NODES.map Vertex.NUMBER ⊆ s.graph.NODES.map Vertex.NUMBER := by
  have nodes := (DLDS.Compression.Ancestry.AncestrySchedule.next_lists phase s u v name z chosen).1
  cases phase <;> rw [nodes] <;> exact filtered_numbers s.graph.NODES u v _ rfl

theorem action_numbers (phase : Phase) (s : State) (u v : Vertex) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : DLDS.Compression.Ancestry.AncestrySchedule.action phase s u v = some a) :
    a.next.graph.NODES.map Vertex.NUMBER ⊆ s.graph.NODES.map Vertex.NUMBER := by
  unfold DLDS.Compression.Ancestry.AncestrySchedule.action at chosen
  cases h : DLDS.Compression.Ancestry.AncestrySchedule.next phase s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact next_numbers phase s u v name z h
    · contradiction

theorem trace_numbers {phase s z} (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace phase s z) :
    z.graph.NODES.map Vertex.NUMBER ⊆ s.graph.NODES.map Vertex.NUMBER := by
  induction trace with
  | refl => exact List.Subset.refl _
  | @step s z u v rest a head chosen tail ih => exact ih.trans (action_numbers phase s u v a chosen)

theorem number_bound (k : Nat) (v : Vertex) (hv : v ∈ (package k).graph.NODES) :
    v.NUMBER ≤ (DLDS.Size.SharingFamily.tree k).nodeCount := by
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp hv
  have subset := (trace_numbers (DLDS.Compression.Output.execute_phases k).1).trans
    (trace_numbers (DLDS.Compression.Ancestry.AncestrySchedule.mue_output k).1)
  obtain ⟨original,hi,same⟩ := List.mem_map.mp (subset (List.mem_map.mpr ⟨prior,ho,rfl⟩))
  have bound := encodeNDTreeAt_node_number_bounds hi
  change original.NUMBER = prior.NUMBER at same
  change 1 ≤ original.NUMBER ∧ original.NUMBER < 1+(DLDS.Size.SharingFamily.tree k).nodeCount at bound
  change prior.NUMBER ≤ _
  omega

theorem number_bits (k : Nat) (v : Vertex) (hv : v ∈ (package k).graph.NODES) :
    DLDS.Encoding.BitCost.Cost.numeral v.NUMBER ≤ 6*k+5 := by
  have bound := DLDS.Flow.PastErasure.tree_binary_bound (DLDS.Size.SharingFamily.tree k)
  have n := number_bound k v hv
  have width : v.NUMBER.size ≤ (DLDS.Size.SharingFamily.tree k).height+1 := Nat.size_le.mpr (by omega)
  rw [DLDS.Size.SharingFamily.tree_height] at width
  unfold DLDS.Encoding.BitCost.Cost.numeral
  omega

theorem node_level (k : Nat) (v : Vertex) (hv : v ∈ (package k).graph.NODES) : v.LEVEL ≤ 3*k+1 := by
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp hv
  exact DLDS.Flow.Size.hc_node_level k prior ho

theorem formula_origin (k : Nat) (v : Vertex) (hv : v ∈ (package k).graph.NODES) :
    v.FORMULA ∈ DLDS.Compression.CoherentQuotient.vocabulary (DLDS.Size.SharingFamily.tree k) := by
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp hv
  obtain ⟨original,hi,same⟩ := List.mem_map.mp
    (DLDS.Flow.Size.execute_shapeKeys k (List.mem_map.mpr ⟨prior,ho,rfl⟩))
  exact List.mem_toFinset.mpr (List.mem_map.mpr ⟨original,hi,congrArg Prod.snd same⟩)

theorem formula_bits (k : Nat) (v : Vertex) (hv : v ∈ (package k).graph.NODES) :
    DLDS.Encoding.BitCost.Cost.formula v.FORMULA ≤ 68*DLDS.Compression.CoherentQuotient.familyF k :=
  (DLDS.Encoding.BitCost.Bounds.formula_weight _).trans
    (Nat.mul_le_mul_left 68 (DLDS.Compression.CoherentQuotient.family_formula_bound k _ (formula_origin k v hv)))

def vertexBudget (k : Nat) : Nat := 12*k+11+68*DLDS.Compression.CoherentQuotient.familyF k

theorem vertex_bits (k : Nat) (v : Vertex) (hv : v ∈ (package k).graph.NODES) :
    DLDS.Encoding.BitCost.Cost.vertex v ≤ vertexBudget k := by
  have n := number_bits k v hv
  have l := (DLDS.Encoding.BitCost.Bounds.numeral_prefix v.LEVEL).trans
    (Nat.add_le_add_right (Nat.mul_le_mul_left 2 (node_level k v hv)) 1)
  have f := formula_bits k v hv
  simp only [DLDS.Encoding.BitCost.Cost.vertex,DLDS.Encoding.BitCost.Cost.list,past_empty k v hv,
    List.length_nil,List.map_nil,List.sum_nil,vertexBudget]
  norm_num [DLDS.Encoding.BitCost.Cost.numeral] at *
  omega

end DLDS.Flow.Compact
