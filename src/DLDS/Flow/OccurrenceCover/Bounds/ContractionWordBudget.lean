import DLDS.Flow.OccurrenceCover.Leaf.Ancestry
import DLDS.Graph.DLDS

 

open DLDS.Flow.Semantic
namespace DLDS.Flow.AuthorizedZone

def frontier (d : Graph) (vertices : List Vertex) (colour : Nat) : List Vertex :=
  ((vertices.flatMap fun v => (Graph.neighborhood.outgoing v d).filterMap fun e =>
    if e.COLOUR == colour then some e.END else none)).eraseDups

theorem frontier_level (d : Graph) (levels : _root_.DLDS.Flow.UnitLevels d) (vertices : List Vertex)
    (colour offset total : Nat) (budget : ∀ v ∈ vertices, v.LEVEL + offset = total)
    (v : Vertex) (member : v ∈ frontier d vertices colour) : v.LEVEL + (offset + 1) = total := by
  simp only [frontier,List.mem_eraseDups,List.mem_flatMap,List.mem_filterMap] at member
  obtain ⟨source,hs,e,he,selected⟩ := member
  split at selected
  · cases Option.some.inj selected
    have edgeLevel := levels e (mem_outgoing_mem_edges source d he)
    rw [mem_outgoing_start_eq source d he] at edgeLevel
    have sourceLevel := budget source hs
    omega
  · contradiction

theorem word_frontier_level (d : Graph) (levels : _root_.DLDS.Flow.UnitLevels d) (word : List Nat) :
    ∀ vertices offset total, (∀ v ∈ vertices, v.LEVEL + offset = total) →
    ∀ v ∈ word.foldl (frontier d) vertices, v.LEVEL + offset + word.length = total := by
  induction word with
  | nil => intro vertices offset total budget v hv; exact budget v hv
  | cons colour rest ih =>
      intro vertices offset total budget v hv
      have result := ih (frontier d vertices colour) (offset+1) total
        (frontier_level d levels vertices colour offset total budget) v hv
      simp only [List.length_cons]
      omega

/-- Unit levels correction the length of any colour-word path. In particular,
different zero paths between the same endpoints have the same complete
zero word; retaining one such word does not lose a different zero address. -/
theorem wordEnds_level (d : Graph) (levels : _root_.DLDS.Flow.UnitLevels d) (source target : Vertex)
    (word : List Nat) (walk : target ∈ DLDS.Compression.LeafAncestry.wordEnds d source word) :
    target.LEVEL + word.length = source.LEVEL := by
  exact word_frontier_level d levels word [source] 0 source.LEVEL
    (by intro v hv; simp only [List.mem_singleton] at hv; subst v; rfl) target walk


end DLDS.Flow.AuthorizedZone
