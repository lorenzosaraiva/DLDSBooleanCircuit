import DLDS.Flow.OccurrenceCover.Bounds.ContractionWordBudget

 

section
open DLDS.Flow.Semantic
namespace DLDS.Compression.LeafAncestry.ZeroZone


theorem frontier_mono (d : Graph) (xs ys : List Vertex) (sub : xs ⊆ ys) (colour : Nat) :
    DLDS.Flow.AuthorizedZone.frontier d xs colour ⊆ DLDS.Flow.AuthorizedZone.frontier d ys colour := by
  intro target member
  simp only [DLDS.Flow.AuthorizedZone.frontier,List.mem_eraseDups,List.mem_flatMap,List.mem_filterMap] at *
  obtain ⟨source,hs,e,he,chosen⟩ := member
  exact ⟨source,sub hs,e,he,chosen⟩

theorem word_frontier_mono (d : Graph) (word : List Nat) (xs ys : List Vertex) (sub : xs ⊆ ys) :
    word.foldl (DLDS.Flow.AuthorizedZone.frontier d) xs ⊆ word.foldl (DLDS.Flow.AuthorizedZone.frontier d) ys := by
  induction word generalizing xs ys with
  | nil => exact sub
  | cons colour rest ih => exact ih _ _ (frontier_mono d xs ys sub colour)


end DLDS.Compression.LeafAncestry.ZeroZone

end
section
open DLDS.Flow.Semantic
namespace DLDS.Flow.AuthorizedColourWalk

inductive Walk (d : Graph) : Vertex → List Nat → Vertex → Prop
  | nil (v : Vertex) : Walk d v [] v
  | cons {e : Deduction} {word : List Nat} {target : Vertex}
      (edge : e ∈ d.EDGES) (tail : Walk d e.END word target) : Walk d e.START (e.COLOUR :: word) target

theorem walk_wordEnds {d source word target} (walk : Walk d source word target) :
    target ∈ DLDS.Compression.LeafAncestry.wordEnds d source word := by
  induction walk with
  | nil => simp [DLDS.Compression.LeafAncestry.wordEnds]
  | @cons e word target he tail ih =>
      have edge := mem_outgoing_of_mem_edges_start_eq e.START d he rfl
      have next : [e.END] ⊆ DLDS.Flow.AuthorizedZone.frontier d [e.START] e.COLOUR := by
        intro v hv
        simp only [List.mem_singleton] at hv
        subst v
        simp only [DLDS.Flow.AuthorizedZone.frontier,List.mem_eraseDups,List.mem_flatMap,List.mem_filterMap]
        exact ⟨e.START,by simp,e,edge,by simp⟩
      exact DLDS.Compression.LeafAncestry.ZeroZone.word_frontier_mono d word _ _ next ih


theorem level {d source word target} (levels : _root_.DLDS.Flow.UnitLevels d) (walk : Walk d source word target) :
    target.LEVEL + word.length = source.LEVEL := DLDS.Flow.AuthorizedZone.wordEnds_level d levels source target word (walk_wordEnds walk)


end DLDS.Flow.AuthorizedColourWalk

end
