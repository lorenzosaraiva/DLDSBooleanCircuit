import DLDS.Flow.Certificate.ProductionsPositions
import DLDS.Flow.Certificate.Mixed
import DLDS.Flow.ProfileBounds.ProfileRowMutation
import DLDS.Flow.Routes.ProductionRows
import DLDS.NaturalDeduction.OccurrenceReplay

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.Certificate
namespace DLDS.Flow.Positions


/-- The check at one position. A production check compares the stored row of the vertex with its expected row. A closure check requires the stored row of the root to be nonempty with every route closed. -/
def check (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate) :
    _root_.DLDS.Search.AuthorizedPositions.Position → Bool
  | .graphIdentity => decide (c.graph = d)
  | .rowKeyOrder => decide (c.rows.map Prod.fst = d.NODES)
  | .structuralDomain => _root_.DLDS.Flow.wellFormedB d
  | .productionRow _ vertex => decide (_root_.DLDS.Flow.Certificate.row c vertex = _root_.DLDS.Flow.Certificate.expectedRow k c vertex)
  | .rootDischarge _ vertex => _root_.DLDS.Flow.Positions.rootDischargeAtProfileB c vertex

/-- The positions of a graph: the three global checks, one production check per listed vertex, and one closure check per listed vertex without consumers. -/
def positions (d : Graph) : List _root_.DLDS.Search.AuthorizedPositions.Position :=
  [.graphIdentity, .rowKeyOrder, .structuralDomain] ++
    (d.NODES.zipIdx.map fun entry => .productionRow entry.2 entry.1) ++
    ((d.NODES.zipIdx.filter fun entry =>
      (Graph.neighborhood.outgoing entry.1 d).isEmpty).map fun entry =>
        .rootDischarge entry.2 entry.1)

/-- The check at the position fails. -/
def FailedAt (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (position : _root_.DLDS.Search.AuthorizedPositions.Position) : Prop :=
  check k d c position = false

/-- The vertices whose stored rows a check reads: the vertex and its premises for a production check, the root for a closure check, none for the global checks. -/
def readVertices (c : _root_.DLDS.Flow.Certificate) :
    _root_.DLDS.Search.AuthorizedPositions.Position → List Vertex
  | .productionRow _ vertex => vertex :: predsOf c.graph vertex
  | .rootDischarge _ vertex => [vertex]
  | _ => []

theorem domain_iff (d : Graph) :
    _root_.DLDS.Flow.wellFormedB d = true ↔ _root_.DLDS.Flow.WellFormed d ∧ _root_.DLDS.Flow.UnitLevels d :=
  ⟨fun h => ⟨h, DLDS.Flow.domain_levels d h⟩, fun h => h.1⟩


theorem rootDischargeAt_iff (c : _root_.DLDS.Flow.Certificate) (v : Vertex) :
    _root_.DLDS.Flow.Positions.rootDischargeAtProfileB c v = true ↔
      _root_.DLDS.Flow.Certificate.row c v ≠ [] ∧ ∀ route ∈ _root_.DLDS.Flow.Certificate.row c v, route.1 = [] ∧ route.2 = [] := by
  simp [_root_.DLDS.Flow.Positions.rootDischargeAtProfileB]

theorem _root_.DLDS.Flow.Positions.forall_zipIdx_fst_iff {α : Type} (values : List α)
    (predicate : α → Prop) :
    (∀ entry ∈ values.zipIdx, predicate entry.1) ↔
      ∀ value ∈ values, predicate value := by
  have equal := congrArg (fun xs : List α => ∀ x ∈ xs, predicate x)
    (List.zipIdx_map_fst 0 values)
  simpa only [List.forall_mem_map] using Iff.of_eq equal

theorem positions_pass_iff (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate) :
    (∀ position ∈ positions d, check k d c position = true) ↔
      _root_.DLDS.Flow.Certificate.Accepted k d c := by
  simp only [positions, List.forall_mem_append, List.forall_mem_cons,
    List.forall_mem_nil, List.forall_mem_map, List.mem_filter,
    and_imp, check, decide_eq_true_eq]
  rw [_root_.DLDS.Flow.Positions.forall_zipIdx_fst_iff d.NODES (fun v => _root_.DLDS.Flow.Certificate.row c v = _root_.DLDS.Flow.Certificate.expectedRow k c v)]
  rw [_root_.DLDS.Flow.Positions.forall_zipIdx_fst_iff d.NODES (fun v =>
    (Graph.neighborhood.outgoing v d).isEmpty = true → _root_.DLDS.Flow.Positions.rootDischargeAtProfileB c v = true)]
  simp only [rootDischargeAt_iff, domain_iff]
  unfold _root_.DLDS.Flow.Certificate.Accepted
    _root_.DLDS.Flow.Certificate.Formed DLDS.Flow.Certificate.LocalChecks _root_.DLDS.Flow.Certificate.RootsClosed
  simp only [List.not_mem_nil, false_implies, forall_const, and_true]
  tauto

theorem formation_iff_no_failed_position (k : _root_.DLDS.Flow.Kernel) (d : Graph)
    (c : _root_.DLDS.Flow.Certificate) :
    _root_.DLDS.Flow.Certificate.Accepted k d c ↔
      ∀ position ∈ positions d, ¬ FailedAt k d c position := by
  rw [← positions_pass_iff]
  simp only [FailedAt, Bool.not_eq_false]

theorem invalid_has_failed_position (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (invalid : ¬ _root_.DLDS.Flow.Certificate.Accepted k d c) :
    ∃ position ∈ positions d, FailedAt k d c position := by
  classical
  by_contra none
  apply invalid
  apply (formation_iff_no_failed_position k d c).mpr
  intro position member failed
  exact none ⟨position, member, failed⟩


/-- Equality of exactly the declared payload reads suffices, provided graph
and row-key metadata agree. This applies to malformed certificates too. -/
theorem check_congr (k : _root_.DLDS.Flow.Kernel) (d : Graph) (left right : _root_.DLDS.Flow.Certificate)
    (position : _root_.DLDS.Search.AuthorizedPositions.Position)
    (graph : left.graph = right.graph)
    (keys : left.rows.map Prod.fst = right.rows.map Prod.fst)
    (reads : ∀ v ∈ readVertices left position,
      _root_.DLDS.Flow.Certificate.row left v = _root_.DLDS.Flow.Certificate.row right v) :
    check k d left position = check k d right position := by
  cases position with
  | graphIdentity => simp only [check, graph]
  | rowKeyOrder => simp only [check, keys]
  | structuralDomain => rfl
  | productionRow slot node =>
      have own := reads node (by simp [readVertices])
      have production : _root_.DLDS.Flow.Certificate.expectedRow k left node = _root_.DLDS.Flow.Certificate.expectedRow k right node := by
        unfold _root_.DLDS.Flow.Certificate.expectedRow
        rw [← graph]
        apply k.congr
        intro v member
        exact reads v (by simp [readVertices, member])
      simp only [check, own, production]
  | rootDischarge slot node =>
      have own := reads node (by simp [readVertices])
      simp only [check, _root_.DLDS.Flow.Positions.rootDischargeAtProfileB, own]


/-- The rows of the certificate that a position reads. -/
def readSet (c : _root_.DLDS.Flow.Certificate) (position : _root_.DLDS.Search.AuthorizedPositions.Position) :=
  DLDS.Search.RowAssignments.rowReadSet c (readVertices c position)

/-- The number of rows of the certificate that a position reads. -/
def readBound (c : _root_.DLDS.Flow.Certificate) (position : _root_.DLDS.Search.AuthorizedPositions.Position) : Nat :=
  (readSet c position).card

theorem read_bound_le (c : _root_.DLDS.Flow.Certificate) (position : _root_.DLDS.Search.AuthorizedPositions.Position) :
    readBound c position ≤ (readVertices c position).length :=
  DLDS.Search.RowAssignments.rowReadSet_card_le c _

theorem production_read_bound (c : _root_.DLDS.Flow.Certificate) (slot : Nat) (v : Vertex) :
    readBound c (.productionRow slot v) ≤ 1 + (predsOf c.graph v).length := by
  simpa [readVertices, Nat.add_comm] using read_bound_le c (.productionRow slot v)

theorem position_count (d : Graph) :
    (positions d).length = d.NODES.length +
      (d.NODES.filter fun v => (Graph.neighborhood.outgoing v d).isEmpty).length + 3 := by
  have filtered : ((d.NODES.zipIdx.filter fun entry =>
      (Graph.neighborhood.outgoing entry.1 d).isEmpty).map Prod.fst) =
      d.NODES.filter (fun v => (Graph.neighborhood.outgoing v d).isEmpty) := by
    change List.map Prod.fst (List.filter
      ((fun v : Vertex => (Graph.neighborhood.outgoing v d).isEmpty) ∘ Prod.fst) d.NODES.zipIdx) = _
    rw [← List.filter_map]
    simp only [List.zipIdx_map_fst]
  have lengths := congrArg List.length filtered
  simp only [List.length_map] at lengths
  simp only [positions, List.length_append, List.length_cons, List.length_nil,
    List.length_map, List.length_zipIdx]
  omega

end DLDS.Flow.Positions

end
section
open DLDS.Flow.Routes DLDS.Flow.Certificate
namespace DLDS.Search.Circuit.MixedDomain


theorem production_position_mem (graph : Graph) (slot : Nat) (v : Vertex)
    (member : (.productionRow slot v : _root_.DLDS.Search.AuthorizedPositions.Position) ∈ DLDS.Flow.Positions.positions graph) :
    v ∈ graph.NODES := by
  simp only [DLDS.Flow.Positions.positions,List.mem_append,List.mem_cons,List.not_mem_nil,
    List.mem_map] at member
  rcases member with (h | h) | h
  · simp at h
  · obtain ⟨e,he,h⟩ := h
    cases h
    have projected : e.1 ∈ graph.NODES.zipIdx.map Prod.fst := List.mem_map.mpr ⟨e,he,rfl⟩
    simpa using projected
  · obtain ⟨e,he,h⟩ := h
    cases h


end DLDS.Search.Circuit.MixedDomain

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.Certificate

namespace DLDS.Flow

/-- When all local positions pass, the stored route list at each listed vertex equals evaluation with the production list at the graph’s standard fuel. -/
theorem stored_eq_routes (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph)
    (c : _root_.DLDS.Flow.Certificate)
    (passed : ∀ pos ∈ _root_.DLDS.Flow.Positions.positions d,
      _root_.DLDS.Flow.Positions.check (ProductionRows.kernel productionList) d c pos = true)
    (v : Vertex) (listed : v ∈ d.NODES) :
    _root_.DLDS.Flow.Certificate.row c v = ProductionRows.evaluate productionList d (stdFuel d) v :=
  _root_.DLDS.Flow.Certificate.stored_eq_evaluate _ d c
    ((_root_.DLDS.Flow.Positions.positions_pass_iff _ d c).mp passed) v listed

end DLDS.Flow

end
