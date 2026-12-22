import DLDS.Flow.Certificate.CertificateRobustness
import DLDS.Flow.Certificate.RouteModel

 


open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.Certificate

namespace DLDS.Search.RowAssignments

def rowKeys (c : _root_.DLDS.Flow.Certificate) : Finset Vertex := (c.rows.map Prod.fst).toFinset

/-- The vertices that have a row in the certificate. -/
abbrev RowCoordinate (c : _root_.DLDS.Flow.Certificate) := ↥(rowKeys c)

def rowAlphabet (c : _root_.DLDS.Flow.Certificate) : Finset (List _root_.DLDS.Flow.Routes.Route) :=
  insert [] ((c.rows.map Prod.fst).map (_root_.DLDS.Flow.Certificate.row c)).toFinset

/-- The rows that occur in the certificate, together with the empty row. -/
abbrev RowAlphabet (c : _root_.DLDS.Flow.Certificate) := ↥(rowAlphabet c)
/-- A choice of a row of the alphabet for each vertex of the certificate. -/
abbrev RowAssignment (c : _root_.DLDS.Flow.Certificate) := RowCoordinate c → RowAlphabet c

instance rowAlphabetNonempty (c : _root_.DLDS.Flow.Certificate) : Nonempty (RowAlphabet c) :=
  ⟨⟨[], by simp [rowAlphabet]⟩⟩

/-- The assignment given by the certificate itself. -/
def rowAnchor (c : _root_.DLDS.Flow.Certificate) : RowAssignment c := fun key =>
  ⟨_root_.DLDS.Flow.Certificate.row c key, by
    apply Finset.mem_insert_of_mem
    apply List.mem_toFinset.mpr
    exact List.mem_map.mpr ⟨key, List.mem_toFinset.mp key.2, rfl⟩⟩

def _root_.DLDS.Search.RowAssignments.assignedRow (c : _root_.DLDS.Flow.Certificate) (assignment : RowAssignment c)
    (v : Vertex) : List _root_.DLDS.Flow.Routes.Route :=
  if member : v ∈ rowKeys c then (assignment ⟨v, member⟩).val else []

/-- The certificate with its rows replaced by an assignment. -/
def decodeRows (c : _root_.DLDS.Flow.Certificate) (assignment : RowAssignment c) : _root_.DLDS.Flow.Certificate :=
  ⟨c.graph, (c.rows.map Prod.fst).map fun v => (v, _root_.DLDS.Search.RowAssignments.assignedRow c assignment v)⟩


@[simp] theorem decodeRows_keys (c : _root_.DLDS.Flow.Certificate) (a : RowAssignment c) :
    (decodeRows c a).rows.map Prod.fst = c.rows.map Prod.fst := by
  simp [decodeRows, List.map_map, Function.comp_def]

private theorem lookup_absent (rows : _root_.DLDS.Flow.Routes.Rows) (v : Vertex)
    (absent : v ∉ rows.map Prod.fst) : DLDS.Flow.Kernel.lookup rows v = [] := by
  unfold DLDS.Flow.Kernel.lookup _root_.DLDS.Flow.Routes.Rows.lookup?
  have missing : rows.find? (fun row => row.1 == v) = none := by
    apply List.find?_eq_none.mpr
    intro row member
    have distinct : row.1 ≠ v := by
      intro equal
      exact absent (List.mem_map.mpr ⟨row, member, equal⟩)
    simp [distinct]
  rw [missing]
  rfl

theorem stored_decodeRows (c : _root_.DLDS.Flow.Certificate) (a : RowAssignment c) (v : Vertex) :
    _root_.DLDS.Flow.Certificate.row (decodeRows c a) v = _root_.DLDS.Search.RowAssignments.assignedRow c a v := by
  by_cases member : v ∈ rowKeys c
  · simp only [_root_.DLDS.Flow.Certificate.row, decodeRows, DLDS.Flow.Kernel.lookup]
    rw [CacheCorrectness.flowProductionsLookup?_map_of_mem _ _
      (List.mem_toFinset.mp member)]
    rfl
  · change DLDS.Flow.Kernel.lookup (decodeRows c a).rows v = _root_.DLDS.Search.RowAssignments.assignedRow c a v
    rw [lookup_absent]
    · simp [_root_.DLDS.Search.RowAssignments.assignedRow, member]
    · simpa [rowKeys] using member

theorem assignedProfile_anchor (c : _root_.DLDS.Flow.Certificate) (v : Vertex) :
    _root_.DLDS.Search.RowAssignments.assignedRow c (rowAnchor c) v = _root_.DLDS.Flow.Certificate.row c v := by
  by_cases member : v ∈ rowKeys c
  · simp [_root_.DLDS.Search.RowAssignments.assignedRow, member, rowAnchor]
  · simp only [_root_.DLDS.Search.RowAssignments.assignedRow, member, dite_false]
    exact (lookup_absent c.rows v (by simpa [rowKeys] using member)).symm

@[simp] theorem stored_decodeRows_anchor (c : _root_.DLDS.Flow.Certificate) (v : Vertex) :
    _root_.DLDS.Flow.Certificate.row (decodeRows c (rowAnchor c)) v = _root_.DLDS.Flow.Certificate.row c v := by
  rw [stored_decodeRows, assignedProfile_anchor]

def rowReadSet (c : _root_.DLDS.Flow.Certificate) (vertices : List Vertex) : Finset (RowCoordinate c) :=
  Finset.univ.filter fun key => key.val ∈ vertices

theorem rowReadSet_card_le (c : _root_.DLDS.Flow.Certificate) (vertices : List Vertex) :
    (rowReadSet c vertices).card ≤ vertices.length := by
  have bound : (rowReadSet c vertices).card ≤ vertices.toFinset.card := by
    apply Finset.card_le_card_of_injOn (fun key => key.val)
    · intro key member
      exact List.mem_toFinset.mpr (Finset.mem_filter.mp member).2
    · intro left _ right _ equality
      exact Subtype.ext equality
  exact bound.trans (List.toFinset_card_le _)

theorem stored_decodeRows_agree (c : _root_.DLDS.Flow.Certificate) (vertices : List Vertex)
    (left right : RowAssignment c)
    (agree : DLDS.Search.FailureCylinders.AgreeOn
      (rowReadSet c vertices) left right) :
    ∀ v ∈ vertices, _root_.DLDS.Flow.Certificate.row (decodeRows c left) v = _root_.DLDS.Flow.Certificate.row (decodeRows c right) v := by
  intro v member
  rw [stored_decodeRows, stored_decodeRows]
  by_cases existsKey : v ∈ rowKeys c
  · have equality := agree ⟨v, existsKey⟩ (by simp [rowReadSet, member])
    simp only [_root_.DLDS.Search.RowAssignments.assignedRow, existsKey, dite_true]
    exact congrArg Subtype.val equality.symm
  · simp [_root_.DLDS.Search.RowAssignments.assignedRow, existsKey]

end DLDS.Search.RowAssignments
