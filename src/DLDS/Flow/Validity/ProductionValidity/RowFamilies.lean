import DLDS.Flow.Certificate.MixedPositions
import DLDS.Flow.ProfileBounds.FailureCylinderRobustness
import DLDS.Flow.ProfileBounds.ProfileFailureDefects
import DLDS.Flow.Receiver.PriorityVerification

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.Certificate DLDS.Search.RowAssignments DLDS.Search.FailureCylinders
namespace DLDS.Flow.ProductionValidity
def failureOracle (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (c : _root_.DLDS.Flow.Certificate) (position : _root_.DLDS.Search.AuthorizedPositions.Position)
    (assignment : RowAssignment c) : Bool :=
  !(DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel productionList) d (decodeRows c assignment) position)

theorem check_anchor (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (c : _root_.DLDS.Flow.Certificate) (position : _root_.DLDS.Search.AuthorizedPositions.Position) :
    DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel productionList) d (decodeRows c (rowAnchor c)) position =
      DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel productionList) d c position := by
  apply DLDS.Flow.Positions.check_congr (DLDS.Flow.ProductionRows.kernel productionList)
  · rfl
  · exact decodeRows_keys c _
  · intro v _
    exact stored_decodeRows_anchor c v

theorem check_agreement (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (position : _root_.DLDS.Search.AuthorizedPositions.Position) (left right : RowAssignment c)
    (agree : AgreeOn (DLDS.Flow.Positions.readSet c position) left right) :
    DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel productionList) d (decodeRows c left) position =
      DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel productionList) d (decodeRows c right) position := by
  apply DLDS.Flow.Positions.check_congr (DLDS.Flow.ProductionRows.kernel productionList)
  · rfl
  · rw [decodeRows_keys, decodeRows_keys]
  · have readVertices : DLDS.Flow.Positions.readVertices (decodeRows c left) position =
        DLDS.Flow.Positions.readVertices c position := by cases position <;> rfl
    rw [readVertices]
    exact stored_decodeRows_agree c _ left right agree

/-- Uses the failed local position’s read set as the support of a failure witness anchored at the certificate’s stored rows. -/
def positionFailureWitness (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (position : _root_.DLDS.Search.AuthorizedPositions.Position) (failed : DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position) :
    FailureWitness (failureOracle productionList d c position) (rowAnchor c) where
  support := DLDS.Flow.Positions.readSet c position
  anchorFailure := by
    unfold failureOracle
    rw [check_anchor productionList]
    simp [DLDS.Flow.Positions.FailedAt] at failed
    simp [failed]
  forcesFailure := by
    intro other agree
    unfold failureOracle
    rw [← check_agreement productionList d c position (rowAnchor c) other agree, check_anchor productionList]
    simp [DLDS.Flow.Positions.FailedAt] at failed
    simp [failed]

theorem failure_persists (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (position : _root_.DLDS.Search.AuthorizedPositions.Position) (failed : DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position)
    (other : RowAssignment c)
    (agree : AgreeOn (DLDS.Flow.Positions.readSet c position) (rowAnchor c) other) :
    DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d (decodeRows c other) position := by
  have forced := (positionFailureWitness productionList d c position failed).forcesFailure other agree
  simpa [failureOracle, DLDS.Flow.Positions.FailedAt] using forced

noncomputable def failureDensity (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (position : _root_.DLDS.Search.AuthorizedPositions.Position) : ℚ :=
  oracleFailureDensity (failureOracle productionList d c position)

theorem failed_position_density (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (position : _root_.DLDS.Search.AuthorizedPositions.Position) (failed : DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position) :
    (1 : ℚ) / Fintype.card (RowAlphabet c) ^ DLDS.Flow.Positions.readBound c position ≤
      failureDensity productionList d c position := by
  exact failureDensity_lower_bound (positionFailureWitness productionList d c position failed)

theorem failed_position_cylinder_card (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (position : _root_.DLDS.Search.AuthorizedPositions.Position) (failed : DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position) :
    Fintype.card (FailureCylinder (positionFailureWitness productionList d c position failed)) =
      Fintype.card (RowAlphabet c) ^
        (Fintype.card (RowCoordinate c) - DLDS.Flow.Positions.readBound c position) := by
  exact failureCylinder_card (positionFailureWitness productionList d c position failed)

theorem formation_invalid_semantic_amplification (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (invalid : ¬ _root_.DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) d c) :
    ∃ position ∈ DLDS.Flow.Positions.positions d, DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position ∧
      DLDS.Flow.Positions.readBound c position ≤ (DLDS.Flow.Positions.readVertices c position).length ∧
      (1 : ℚ) / Fintype.card (RowAlphabet c) ^ DLDS.Flow.Positions.readBound c position ≤
        failureDensity productionList d c position := by
  obtain ⟨position, member, failed⟩ := DLDS.Flow.Positions.invalid_has_failed_position (DLDS.Flow.ProductionRows.kernel productionList) d c invalid
  exact ⟨position, member, failed, DLDS.Flow.Positions.read_bound_le c position,
    failed_position_density productionList d c position failed⟩

theorem formation_invalid_has_badCylinder (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (invalid : ¬ _root_.DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) d c) :
    ∃ position ∈ DLDS.Flow.Positions.positions d,
      ∃ witness : FailureWitness (failureOracle productionList d c position) (rowAnchor c),
        witness.support = DLDS.Flow.Positions.readSet c position ∧
        Fintype.card (FailureCylinder witness) =
          Fintype.card (RowAlphabet c) ^
            (Fintype.card (RowCoordinate c) - DLDS.Flow.Positions.readBound c position) ∧
        (1 : ℚ) / Fintype.card (RowAlphabet c) ^ DLDS.Flow.Positions.readBound c position ≤
          failureDensity productionList d c position := by
  obtain ⟨position, member, failed⟩ := DLDS.Flow.Positions.invalid_has_failed_position (DLDS.Flow.ProductionRows.kernel productionList) d c invalid
  exact ⟨position, member, positionFailureWitness productionList d c position failed, rfl,
    failed_position_cylinder_card productionList d c position failed,
    failed_position_density productionList d c position failed⟩


theorem root_failure_positive_or_absence (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (slot : Nat) (v : Vertex) :
    DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c (.rootDischarge slot v) ↔
      _root_.DLDS.Search.RowAssignments.RootRouteOpen c v ∨ _root_.DLDS.Search.RowAssignments.RootRowEmpty c v :=
  DLDS.Search.RowAssignments.root_failure_positive_or_absence d c slot v

def ExtraProductionRoute (productionList : _root_.DLDS.Flow.ProductionList) (c : _root_.DLDS.Flow.Certificate) (v : Vertex) : Prop :=
  ∃ route ∈ _root_.DLDS.Flow.Certificate.row c v, route ∉ _root_.DLDS.Flow.Certificate.expectedRow (DLDS.Flow.ProductionRows.kernel productionList) c v

def MissingProductionRoute (productionList : _root_.DLDS.Flow.ProductionList) (c : _root_.DLDS.Flow.Certificate) (v : Vertex) : Prop :=
  ∃ route ∈ _root_.DLDS.Flow.Certificate.expectedRow (DLDS.Flow.ProductionRows.kernel productionList) c v, route ∉ _root_.DLDS.Flow.Certificate.row c v

def OrderedProductionDefect (productionList : _root_.DLDS.Flow.ProductionList) (c : _root_.DLDS.Flow.Certificate) (v : Vertex) : Prop :=
  _root_.DLDS.Flow.Certificate.row c v ≠ _root_.DLDS.Flow.Certificate.expectedRow (DLDS.Flow.ProductionRows.kernel productionList) c v ∧
    DLDS.Certificate.Local.ListSetEq (_root_.DLDS.Flow.Certificate.row c v) (_root_.DLDS.Flow.Certificate.expectedRow (DLDS.Flow.ProductionRows.kernel productionList) c v)

theorem production_failure_cases (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (slot : Nat) (v : Vertex) :
    DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c (.productionRow slot v) ↔
      ExtraProductionRoute productionList c v ∨ MissingProductionRoute productionList c v ∨ OrderedProductionDefect productionList c v := by
  classical
  change (decide (_root_.DLDS.Flow.Certificate.row c v = _root_.DLDS.Flow.Certificate.expectedRow (DLDS.Flow.ProductionRows.kernel productionList) c v) = false) ↔ _
  rw [decide_eq_false_iff_not]
  constructor
  · intro different
    by_cases extra : ExtraProductionRoute productionList c v
    · exact Or.inl extra
    by_cases missing : MissingProductionRoute productionList c v
    · exact Or.inr (Or.inl missing)
    refine Or.inr (Or.inr ⟨different, ?_⟩)
    intro route
    constructor
    · intro present
      by_contra absent
      exact extra ⟨route, present, absent⟩
    · intro present
      by_contra absent
      exact missing ⟨route, present, absent⟩
  · rintro (⟨route, present, absent⟩ | ⟨route, present, absent⟩ | ⟨different, _⟩)
    · intro equality
      exact absent (equality ▸ present)
    · intro equality
      exact absent (equality.symm ▸ present)
    · exact different

theorem metadata_failure_density_one (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (position : _root_.DLDS.Search.AuthorizedPositions.Position)
    (metadata : DLDS.Flow.Positions.readVertices c position = [])
    (failed : DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position) : (1 : ℚ) ≤ failureDensity productionList d c position := by
  have bound := DLDS.Flow.Positions.read_bound_le c position
  rw [metadata] at bound
  have zero : DLDS.Flow.Positions.readBound c position = 0 := by simpa using bound
  simpa [zero] using failed_position_density productionList d c position failed

theorem root_defect_failure_persists (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (slot : Nat) (v : Vertex)
    (defect : _root_.DLDS.Search.RowAssignments.RootRouteOpen c v ∨ _root_.DLDS.Search.RowAssignments.RootRowEmpty c v)
    (other : RowAssignment c)
    (agree : AgreeOn (DLDS.Flow.Positions.readSet c (.rootDischarge slot v)) (rowAnchor c) other) :
    DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d (decodeRows c other) (.rootDischarge slot v) := by
  exact failure_persists productionList d c _
    ((root_failure_positive_or_absence productionList d c slot v).mpr defect) other agree

end DLDS.Flow.ProductionValidity
