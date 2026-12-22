import DLDS.Compression.Driver.CombinedRoutesScan

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Flow.Size

/-- Normality identifies horizontal classes regardless of the hypothesis flag. -/
def shapeKey (x : Vertex) : Nat × Formula := (x.LEVEL,x.FORMULA)

theorem filtered_shapeKeys (xs : List Vertex) (u v fresh : Vertex)
    (same : shapeKey fresh = shapeKey u) :
    (((xs.filter fun x => x != v).map fun x => if x == u then fresh else x).map shapeKey) ⊆
      xs.map shapeKey := by
  intro key member
  obtain ⟨x,hx,rfl⟩ := List.mem_map.mp member
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp hx
  have priorListed := (List.mem_filter.mp ho).1
  refine List.mem_map.mpr ⟨prior,priorListed,?_⟩
  by_cases equal : prior=u
  · subst prior; simp [same]
  · simp [equal]

theorem next_shapeKeys (phase : Phase) (s : State) (u v : Vertex) (name : String) (z : State)
    (chosen : DLDS.Compression.Ancestry.AncestrySchedule.next phase s u v = some (name,z)) :
    z.graph.NODES.map shapeKey ⊆ s.graph.NODES.map shapeKey := by
  have nodes := (DLDS.Compression.Ancestry.AncestrySchedule.next_lists phase s u v name z chosen).1
  cases phase with
  | mue =>
    rw [nodes]
    exact filtered_shapeKeys s.graph.NODES u v _ rfl
  | mde =>
    rw [nodes]
    exact filtered_shapeKeys s.graph.NODES u v _ rfl

theorem action_shapeKeys (phase : Phase) (s : State) (u v : Vertex) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : DLDS.Compression.Ancestry.AncestrySchedule.action phase s u v = some a) :
    a.next.graph.NODES.map shapeKey ⊆ s.graph.NODES.map shapeKey := by
  unfold DLDS.Compression.Ancestry.AncestrySchedule.action at chosen
  cases h : DLDS.Compression.Ancestry.AncestrySchedule.next phase s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact next_shapeKeys phase s u v name z h
    · contradiction

theorem trace_shapeKeys {phase s z} (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace phase s z) :
    z.graph.NODES.map shapeKey ⊆ s.graph.NODES.map shapeKey := by
  induction trace with
  | refl => exact List.Subset.refl _
  | @step s z u v rest a head chosen tail ih =>
    exact ih.trans (action_shapeKeys phase s u v a chosen)

theorem execute_shapeKeys (k : Nat) :
    (DLDS.Compression.Output.execute k).state.graph.NODES.map shapeKey ⊆
      (initial k).graph.NODES.map shapeKey :=
  (trace_shapeKeys (DLDS.Compression.Output.execute_phases k).1).trans
    (trace_shapeKeys (DLDS.Compression.Ancestry.AncestrySchedule.mue_output k).1)

theorem normal_shapeKeys_nodup (xs : List Vertex) (unique : xs.Nodup)
    (normal : DLDS.Compression.Adaptive.pairs xs = []) : (xs.map shapeKey).Nodup := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have uniqueParts := List.nodup_cons.mp unique
    have tailNormal : DLDS.Compression.Adaptive.pairs xs = [] := (List.append_eq_nil_iff.mp normal).2
    simp only [List.map_cons,List.nodup_cons]
    constructor
    · intro member
      obtain ⟨y,hy,same⟩ := List.mem_map.mp member
      have fields : x.LEVEL=y.LEVEL ∧ x.FORMULA=y.FORMULA := by
        simpa only [shapeKey,Prod.mk.injEq] using same.symm
      have different : x≠y := by intro eq; subst y; exact uniqueParts.1 hy
      have bad : (x,y)∈DLDS.Compression.Adaptive.pairs (x::xs) := by
        simp [DLDS.Compression.Adaptive.pairs,hy,different,fields.1,fields.2]
      simpa only [normal,List.not_mem_nil] using bad
    · exact ih uniqueParts.2 tailNormal

end DLDS.Flow.Size
