import DLDS.Flow.Certificate.Positions
import DLDS.Flow.Certificate.SelfCertifying
import DLDS.Flow.ProfileBounds.ProfileRowMutation




open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Certificate.Local DLDS.Flow.Certificate DLDS.Flow.Positions

namespace DLDS.Search.RowAssignments

theorem decodeRows_injective (c : _root_.DLDS.Flow.Certificate) : Function.Injective (decodeRows c) := by
  intro left right equal
  funext key
  apply Subtype.ext
  have profiles := congrArg (fun certificate => _root_.DLDS.Flow.Certificate.row certificate key.val) equal
  simpa [stored_decodeRows, _root_.DLDS.Search.RowAssignments.assignedRow, key.property] using profiles

/-- Some stored route of the vertex is not closed. -/
def _root_.DLDS.Search.RowAssignments.RootRouteOpen (c : _root_.DLDS.Flow.Certificate) (v : Vertex) : Prop :=
  ∃ route ∈ _root_.DLDS.Flow.Certificate.row c v, route.1 ≠ [] ∨ route.2 ≠ []

/-- The stored row of the vertex is empty. -/
def _root_.DLDS.Search.RowAssignments.RootRowEmpty (c : _root_.DLDS.Flow.Certificate) (v : Vertex) : Prop := _root_.DLDS.Flow.Certificate.row c v = []

theorem root_failure_positive_or_absence (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (slot : Nat) (v : Vertex) :
    FailedAtProfile d c (.rootDischarge slot v) ↔
      _root_.DLDS.Search.RowAssignments.RootRouteOpen c v ∨ _root_.DLDS.Search.RowAssignments.RootRowEmpty c v := by
  simp only [FailedAtProfile, checkPositionProfileB, rootDischargeAtProfileB,
    Bool.and_eq_false_iff, Bool.not_eq_false', List.isEmpty_iff,
    List.all_eq_false, _root_.DLDS.Search.RowAssignments.RootRouteOpen, _root_.DLDS.Search.RowAssignments.RootRowEmpty]
  simpa only [Bool.and_eq_true, List.isEmpty_iff, not_and_or] using
    (or_comm (a := _root_.DLDS.Flow.Certificate.row c v = [])
      (b := ∃ route ∈ _root_.DLDS.Flow.Certificate.row c v, route.1 ≠ [] ∨ route.2 ≠ []))


/-- The exact obstruction to replacing the production trichotomy by the original
extra-versus-missing route-set dichotomy: multiplicity alone changes a list. -/
theorem duplicate_profile_boundary (route : _root_.DLDS.Flow.Routes.Route) :
    [route, route] ≠ [route] ∧ ListSetEq [route, route] [route] ∧
      ¬ (∃ value ∈ [route, route], value ∉ [route]) ∧
      ¬ (∃ value ∈ [route], value ∉ [route, route]) := by
  simp [ListSetEq]


end DLDS.Search.RowAssignments
