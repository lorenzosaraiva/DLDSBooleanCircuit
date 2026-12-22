import DLDS.Flow.Validity.RootConsequences

namespace DLDS.Flow
open Routes DLDS.Search.RowAssignments DLDS.Search.FailureCylinders

theorem valid_iff_certificate (productionList : ProductionList) (d : Graph) :
    (DLDS.Flow.ValidWith productionList d ↔ ∃ cert,_root_.DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) d cert) ∧
    (∀ cert, Certificate.Accepted (ProductionRows.kernel productionList) d cert →
      ∀ v ∈ d.NODES, (Graph.neighborhood.outgoing v d).isEmpty = true → NaturalDeduction.Derives [] v.FORMULA) := by
  have views := main_with productionList d ⟨d, []⟩
  exact ⟨views.2.1, fun cert accepted => views.2.2.2.1 (views.2.1.mpr ⟨cert, accepted⟩)⟩

theorem valid_iff_grid (productionList : ProductionList) (d : Graph) :
    DLDS.Flow.ValidWith productionList d ↔ DLDS.Flow.Domain d ∧ _root_.DLDS.Flow.UnitLevels d ∧ DLDS.Flow.Grid.acceptedB productionList d=true := by
  exact (main_with productionList d ⟨d, []⟩).1

theorem valid_iff_readings (productionList : ProductionList) (d : Graph) :
    DLDS.Flow.ValidWith productionList d ↔ DLDS.Flow.Domain d ∧ _root_.DLDS.Flow.UnitLevels d ∧ DLDS.Flow.Readings.verdict productionList d := by
  exact (main_with productionList d ⟨d, []⟩).2.2.1

theorem three_views (g : Graph) :
    (Valid g ↔ ∃ cert,_root_.DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel (productions g)) g cert) ∧
    (Valid g ↔ DLDS.Flow.Domain g ∧ _root_.DLDS.Flow.UnitLevels g ∧ DLDS.Flow.Grid.acceptedB (productions g) g=true) ∧
    (Valid g ↔ DLDS.Flow.Domain g ∧ _root_.DLDS.Flow.UnitLevels g ∧ DLDS.Flow.Readings.verdict (productions g) g) ∧
    (Valid g → ∀ v ∈ g.NODES,(Graph.neighborhood.outgoing v g).isEmpty=true → DLDS.NaturalDeduction.Derives [] v.FORMULA) := by
  have views := main g ⟨g, []⟩
  exact ⟨views.2.1, views.1, views.2.2.1, views.2.2.2.1⟩

theorem accepted_iff_no_failed_position (productionList : ProductionList) (d : Graph) (c : Certificate) :
    _root_.DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) d c ↔
      ∀ position ∈ DLDS.Flow.Positions.positions d,
        ¬ DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position := by
  exact (main_with productionList d c).2.2.2.2.2.1

theorem failed_check_rows (productionList : ProductionList) (d : Graph) (c : Certificate) :
    (∀ position, DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position →
      ∀ other : RowAssignment c,
        AgreeOn (DLDS.Flow.Positions.readSet c position) (rowAnchor c) other →
        DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d (decodeRows c other) position) ∧
    (∀ slot v, DLDS.Flow.Positions.readBound c (.productionRow slot v) ≤
      1 + (predsOf c.graph v).length) ∧
    (∀ slot v, DLDS.Flow.Positions.readBound c (.rootDischarge slot v) ≤ 1) ∧
    (∀ position (failed : DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position),
      Fintype.card (FailureCylinder (DLDS.Flow.ProductionValidity.positionFailureWitness productionList d c position failed)) =
        Fintype.card (RowAlphabet c) ^
          (Fintype.card (RowCoordinate c) - DLDS.Flow.Positions.readBound c position)) ∧
    (∀ position, DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position →
      (1 : ℚ) / Fintype.card (RowAlphabet c) ^ DLDS.Flow.Positions.readBound c position ≤
        DLDS.Flow.ProductionValidity.failureDensity productionList d c position) := by
  have checks := main_with productionList d c
  exact ⟨checks.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
    checks.2.2.2.2.2.2.2.2.1,
    checks.2.2.2.2.2.2.2.2.2.2.2.2.1,
    checks.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
    checks.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1⟩

end DLDS.Flow
