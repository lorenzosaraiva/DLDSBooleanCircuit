import DLDS.Flow.ProofPredicates.SpaceA
import DLDS.Flow.Validity.ProductionValidity.Root
import DLDS.Flow.Validity.ProductionValidity.RowFamilies


open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.Semantic.BranchingGrid
open DLDS.Flow.FlowBranchingGridBridge DLDS.Flow.Certificate DLDS.Search.RowAssignments DLDS.Search.FailureCylinders
namespace DLDS.Flow.ProductionValidity
theorem root_read_bound (c : _root_.DLDS.Flow.Certificate) (slot : Nat) (v : Vertex) :
    DLDS.Flow.Positions.readBound c (.rootDischarge slot v) ≤ 1 := by
  simpa [DLDS.Flow.Positions.readVertices] using DLDS.Flow.Positions.read_bound_le c (.rootDischarge slot v)

/-- Relates validity for a given production list to grid acceptance, readings and existence of a locally accepted certificate, and derives every listed terminal formula from empty assumptions. It also describes proof-search witnesses at roots and the positions, read sets and failure-density bounds of the local checks. -/
theorem _root_.DLDS.Flow.main_with (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (c : _root_.DLDS.Flow.Certificate) :
    (DLDS.Flow.ValidWith productionList d ↔ DLDS.Flow.Domain d ∧ _root_.DLDS.Flow.UnitLevels d ∧ DLDS.Flow.Grid.acceptedB productionList d=true) ∧
    (DLDS.Flow.ValidWith productionList d ↔ ∃ cert,_root_.DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) d cert) ∧
    (DLDS.Flow.ValidWith productionList d ↔ DLDS.Flow.Domain d ∧ _root_.DLDS.Flow.UnitLevels d ∧ DLDS.Flow.Readings.verdict productionList d) ∧
    (DLDS.Flow.ValidWith productionList d → ∀ v ∈ d.NODES,(Graph.neighborhood.outgoing v d).isEmpty=true → DLDS.NaturalDeduction.Derives [] v.FORMULA) ∧
    (DLDS.Flow.ValidWith productionList d ↔ ∃ cert,DLDS.Flow.check ⟨d,productionList,cert⟩=true) ∧
    (_root_.DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) d c ↔
      ∀ position ∈ DLDS.Flow.Positions.positions d,
        ¬ DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position) ∧
    (DLDS.Flow.ValidWith productionList d →
      ∀ root ∈ d.NODES, (Graph.neighborhood.outgoing root d).isEmpty = true →
        ∃ tree : DLDS.NaturalDeduction.Tree, tree.wellFormedB = true ∧
          tree.conclusion = root.FORMULA ∧ tree.dependencies = [] ∧
          occurrenceMarkedB tree.formulas root.FORMULA tree.nodeCount
            (tree.formulas.length + tree.nodeCount)
            (encodeCertifiedNDTree tree.formulas tree (treeFormulaCoverage tree)) = true) ∧
    (¬ _root_.DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) d c →
      ∃ position ∈ DLDS.Flow.Positions.positions d,
        DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position ∧
        DLDS.Flow.Positions.readBound c position ≤ (DLDS.Flow.Positions.readVertices c position).length ∧
        (1 : ℚ) / Fintype.card (RowAlphabet c) ^ DLDS.Flow.Positions.readBound c position ≤
          DLDS.Flow.ProductionValidity.failureDensity productionList d c position) ∧
    (∀ slot v, DLDS.Flow.Positions.readBound c (.productionRow slot v) ≤
      1 + (predsOf c.graph v).length) ∧
    ((DLDS.Flow.Positions.positions d).length = d.NODES.length +
      (d.NODES.filter fun v => (Graph.neighborhood.outgoing v d).isEmpty).length + 3) ∧
    (¬ _root_.DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) d c →
      ∃ position ∈ DLDS.Flow.Positions.positions d, DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position) ∧
    (∀ position, DLDS.Flow.Positions.readBound c position ≤
      (DLDS.Flow.Positions.readVertices c position).length) ∧
    (∀ slot v, DLDS.Flow.Positions.readBound c (.rootDischarge slot v) ≤ 1) ∧
    (∀ position, DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel productionList) d (decodeRows c (rowAnchor c)) position =
      DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel productionList) d c position) ∧
    (∀ position (left right : RowAssignment c),
      AgreeOn (DLDS.Flow.Positions.readSet c position) left right →
      DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel productionList) d (decodeRows c left) position =
        DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel productionList) d (decodeRows c right) position) ∧
    (∀ position, DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position →
      ∀ other : RowAssignment c,
        AgreeOn (DLDS.Flow.Positions.readSet c position) (rowAnchor c) other →
        DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d (decodeRows c other) position) ∧
    (∀ position, DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position →
      (1 : ℚ) / Fintype.card (RowAlphabet c) ^ DLDS.Flow.Positions.readBound c position ≤
        DLDS.Flow.ProductionValidity.failureDensity productionList d c position) ∧
    (∀ position (failed : DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position),
      Fintype.card (FailureCylinder (DLDS.Flow.ProductionValidity.positionFailureWitness productionList d c position failed)) =
        Fintype.card (RowAlphabet c) ^
          (Fintype.card (RowCoordinate c) - DLDS.Flow.Positions.readBound c position)) ∧
    (¬ _root_.DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) d c →
      ∃ position ∈ DLDS.Flow.Positions.positions d,
        ∃ witness : FailureWitness (DLDS.Flow.ProductionValidity.failureOracle productionList d c position) (rowAnchor c),
          witness.support = DLDS.Flow.Positions.readSet c position ∧
          Fintype.card (FailureCylinder witness) =
            Fintype.card (RowAlphabet c) ^
              (Fintype.card (RowCoordinate c) - DLDS.Flow.Positions.readBound c position) ∧
          (1 : ℚ) / Fintype.card (RowAlphabet c) ^ DLDS.Flow.Positions.readBound c position ≤
            DLDS.Flow.ProductionValidity.failureDensity productionList d c position) ∧
    (∀ slot v, DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c (.rootDischarge slot v) ↔
      _root_.DLDS.Search.RowAssignments.RootRouteOpen c v ∨ _root_.DLDS.Search.RowAssignments.RootRowEmpty c v) ∧
    (∀ slot v, DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c (.productionRow slot v) ↔
      DLDS.Flow.ProductionValidity.ExtraProductionRoute productionList c v ∨ DLDS.Flow.ProductionValidity.MissingProductionRoute productionList c v ∨
        DLDS.Flow.ProductionValidity.OrderedProductionDefect productionList c v) ∧
    (∀ position, DLDS.Flow.Positions.readVertices c position = [] →
      DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position → (1 : ℚ) ≤ DLDS.Flow.ProductionValidity.failureDensity productionList d c position) ∧
    (∀ slot v, _root_.DLDS.Search.RowAssignments.RootRouteOpen c v ∨ _root_.DLDS.Search.RowAssignments.RootRowEmpty c v →
      ∀ other : RowAssignment c,
        AgreeOn (DLDS.Flow.Positions.readSet c (.rootDischarge slot v)) (rowAnchor c) other →
        DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d (decodeRows c other) (.rootDischarge slot v)) ∧
    (∀ (fs : List Formula) (goal : Formula) (height K : Nat)
      (assignment : OccurrenceAssignment fs.length height K),
      occurrenceMarkedB fs goal height K assignment = true → DLDS.NaturalDeduction.Derives [] goal) ∧
    (∀ (fs : List Formula) (goal : Formula) (height K : Nat)
      (assignment : OccurrenceAssignment fs.length height K),
      occurrenceMarkedB fs goal height K assignment = true →
        ∃ tree, extractOccurrenceGoalCone fs goal height K assignment = some tree ∧
          tree.wellFormedB = true ∧ tree.conclusion = goal ∧
          tree.dependencies = [] ∧ tree.height ≤ height) ∧
    (∀ (d₁ d₂ : Graph), buildFormulas d₁ = buildFormulas d₂ →
      DLDS.ProofSearch.GridSearch.LevelAssignments.levelBound d₁ = DLDS.ProofSearch.GridSearch.LevelAssignments.levelBound d₂ → ∀ goal : Formula,
        ¬ ∃ paths : PathInput,
          DLDS.ProofSearch.GridSearch.LevelAssignments.Marked (buildFormulas d₁) goal (DLDS.ProofSearch.GridSearch.LevelAssignments.levelBound d₁) paths ≠
            DLDS.ProofSearch.GridSearch.LevelAssignments.Marked (buildFormulas d₂) goal (DLDS.ProofSearch.GridSearch.LevelAssignments.levelBound d₂) paths) ∧
    Function.Injective (decodeRows c) ∧
    (∀ route : _root_.DLDS.Flow.Routes.Route,
      [route, route] ≠ [route] ∧ DLDS.Certificate.Local.ListSetEq [route, route] [route] ∧
        ¬ (∃ value ∈ [route, route], value ∉ [route]) ∧
        ¬ (∃ value ∈ [route], value ∉ [route, route])) := by
  have views := DLDS.Flow.views productionList d
  refine ⟨?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ,?_ ⟩
  · exact views.2.1
  · exact abstract_certificate productionList d
  · exact views.2.2
  · exact terminal_derivable productionList d
  · exact views.1
  · exact DLDS.Flow.Positions.formation_iff_no_failed_position _ _ _
  · exact terminal_marked_tree productionList d
  · exact formation_invalid_semantic_amplification productionList d c
  · exact DLDS.Flow.Positions.production_read_bound c
  · exact DLDS.Flow.Positions.position_count d
  · exact DLDS.Flow.Positions.invalid_has_failed_position _ d c
  · exact DLDS.Flow.Positions.read_bound_le c
  · exact root_read_bound c
  · exact check_anchor productionList d c
  · exact check_agreement productionList d c
  · exact failure_persists productionList d c
  · exact failed_position_density productionList d c
  · exact failed_position_cylinder_card productionList d c
  · exact formation_invalid_has_badCylinder productionList d c
  · exact root_failure_positive_or_absence productionList d c
  · exact production_failure_cases productionList d c
  · exact metadata_failure_density_one productionList d c
  · exact root_defect_failure_persists productionList d c
  · exact _root_.DLDS.Flow.Semantic.BranchingGrid.occurrenceMarked_sound
  · exact _root_.DLDS.Flow.Semantic.BranchingGrid.occurrenceMarked_extracts
  · exact fun _ _ => _root_.DLDS.ProofSearch.GridSearch.LevelAssignments.no_marked_path_distinguishes
  · exact _root_.DLDS.Search.RowAssignments.decodeRows_injective c
  · exact _root_.DLDS.Search.RowAssignments.duplicate_profile_boundary
end DLDS.Flow.ProductionValidity
