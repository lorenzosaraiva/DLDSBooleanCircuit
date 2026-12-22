import Verso
import VersoManual
import VersoBlueprint
import DLDS.Flow.Validity.ProductionValidity.Completeness
import DLDS.Flow.Validity.ProductionValidity.Main
import DLDS.Flow.Validity.RootConsequences
import DLDS.Flow.ValidityResults

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "The main theorem" =>

%%%
number := false
%%%

:::theorem "d-c907b42a9d2c4a61" (lean := "DLDS.Flow.three_views")
Theorem 3.16 Flow and its three views

`DLDS.Flow.three_views`

```
DLDS.Flow.three_views : ∀ (g : Graph),
  (DLDS.Flow.Valid g ↔
      ∃ cert, DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g cert) ∧
    (DLDS.Flow.Valid g ↔
        DLDS.Flow.Domain g ∧ DLDS.Flow.UnitLevels g ∧ DLDS.Flow.Grid.acceptedB (DLDS.Flow.productions g) g = true) ∧
      (DLDS.Flow.Valid g ↔
          DLDS.Flow.Domain g ∧ DLDS.Flow.UnitLevels g ∧ DLDS.Flow.Readings.verdict (DLDS.Flow.productions g) g) ∧
        (DLDS.Flow.Valid g →
          ∀ v ∈ g.NODES, (Graph.neighborhood.outgoing v g).isEmpty = true → DLDS.NaturalDeduction.Derives [] v.FORMULA)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/ValidityResults.lean#L21)
:::

:::theorem "d-72eb0e21ff436913" (lean := "DLDS.Flow.sound_of_some_productions")
Section 3.7

`DLDS.Flow.sound_of_some_productions`

```
DLDS.Flow.sound_of_some_productions : ∀ (d : Graph),
  (∃ productionList, DLDS.Flow.ValidWith productionList d) →
    ∀ v ∈ d.NODES, (Graph.neighborhood.outgoing v d).isEmpty = true → DLDS.NaturalDeduction.Derives [] v.FORMULA
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Validity/ProductionValidity/Completeness.lean#L40)
:::

:::theorem "d-8430129b84355b83" (lean := "DLDS.Flow.main")
Theorem 3.16 Flow and its three views

`DLDS.Flow.main`

```
DLDS.Flow.main : ∀ (g : Graph) (c : DLDS.Flow.Certificate),
  (DLDS.Flow.ValidWith (DLDS.Flow.productions g) g ↔
      DLDS.Flow.Domain g ∧ DLDS.Flow.UnitLevels g ∧ DLDS.Flow.Grid.acceptedB (DLDS.Flow.productions g) g = true) ∧
    (DLDS.Flow.ValidWith (DLDS.Flow.productions g) g ↔
        ∃ cert, DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g cert) ∧
      (DLDS.Flow.ValidWith (DLDS.Flow.productions g) g ↔
          DLDS.Flow.Domain g ∧ DLDS.Flow.UnitLevels g ∧ DLDS.Flow.Readings.verdict (DLDS.Flow.productions g) g) ∧
        (DLDS.Flow.ValidWith (DLDS.Flow.productions g) g →
            ∀ v ∈ g.NODES,
              (Graph.neighborhood.outgoing v g).isEmpty = true → DLDS.NaturalDeduction.Derives [] v.FORMULA) ∧
          (DLDS.Flow.ValidWith (DLDS.Flow.productions g) g ↔
              ∃ cert,
                DLDS.Flow.check { graph := g, productionList := DLDS.Flow.productions g, certificate := cert } = true) ∧
            (DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g c ↔
                ∀ position ∈ DLDS.Flow.Positions.positions g,
                  ¬DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g c
                      position) ∧
              (DLDS.Flow.ValidWith (DLDS.Flow.productions g) g →
                  ∀ root ∈ g.NODES,
                    (Graph.neighborhood.outgoing root g).isEmpty = true →
                      ∃ tree,
                        tree.wellFormedB = true ∧
                          tree.conclusion = root.FORMULA ∧
                            tree.dependencies = [] ∧
                              DLDS.Flow.Semantic.BranchingGrid.occurrenceMarkedB tree.formulas root.FORMULA
                                  tree.nodeCount (tree.formulas.length + tree.nodeCount)
                                  (DLDS.Flow.Semantic.BranchingGrid.encodeCertifiedNDTree tree.formulas tree ⋯) =
                                true) ∧
                (¬DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g c →
                    ∃ position ∈ DLDS.Flow.Positions.positions g,
                      DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g c
                          position ∧
                        DLDS.Flow.Positions.readBound c position ≤
                            (DLDS.Flow.Positions.readVertices c position).length ∧
                          1 /
                              ↑(Fintype.card (DLDS.Search.RowAssignments.RowAlphabet c)) ^
                                DLDS.Flow.Positions.readBound c position ≤
                            DLDS.Flow.ProductionValidity.failureDensity (DLDS.Flow.productions g) g c position) ∧
                  (∀ (slot : ℕ) (v : Vertex),
                      DLDS.Flow.Positions.readBound c (DLDS.Flow.Position.productionRow slot v) ≤
                        1 + (DLDS.Flow.Routes.predsOf c.graph v).length) ∧
                    (DLDS.Flow.Positions.positions g).length =
                        g.NODES.length +
                            (List.filter (fun v => (Graph.neighborhood.outgoing v g).isEmpty) g.NODES).length +
                          3 ∧
                      (¬DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g c →
                          ∃ position ∈ DLDS.Flow.Positions.positions g,
                            DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g c
                              position) ∧
                        (∀ (position : DLDS.Search.AuthorizedPositions.Position),
                            DLDS.Flow.Positions.readBound c position ≤
                              (DLDS.Flow.Positions.readVertices c position).length) ∧
                          (∀ (slot : ℕ) (v : Vertex),
                              DLDS.Flow.Positions.readBound c (DLDS.Flow.Position.rootDischarge slot v) ≤ 1) ∧
                            (∀ (position : DLDS.Search.AuthorizedPositions.Position),
                                DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g
                                    (DLDS.Search.RowAssignments.decodeRows c (DLDS.Search.RowAssignments.rowAnchor c))
                                    position =
                                  DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g))
                                    g c position) ∧
                              (∀ (position : DLDS.Search.AuthorizedPositions.Position)
                                  (left right : DLDS.Search.RowAssignments.RowAssignment c),
                                  DLDS.Search.FailureCylinders.AgreeOn (DLDS.Flow.Positions.readSet c position) left
                                      right →
                                    DLDS.Flow.Positions.check
                                        (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g
                                        (DLDS.Search.RowAssignments.decodeRows c left) position =
                                      DLDS.Flow.Positions.check
                                        (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g
                                        (DLDS.Search.RowAssignments.decodeRows c right) position) ∧
                                (∀ (position : DLDS.Search.AuthorizedPositions.Position),
                                    DLDS.Flow.Positions.FailedAt
                                        (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g c position →
                                      ∀ (other : DLDS.Search.RowAssignments.RowAssignment c),
                                        DLDS.Search.FailureCylinders.AgreeOn (DLDS.Flow.Positions.readSet c position)
                                            (DLDS.Search.RowAssignments.rowAnchor c) other →
                                          DLDS.Flow.Positions.FailedAt
                                            (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g
                                            (DLDS.Search.RowAssignments.decodeRows c other) position) ∧
                                  (∀ (position : DLDS.Search.AuthorizedPositions.Position),
                                      DLDS.Flow.Positions.FailedAt
                                          (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g c position →
                                        1 /
                                            ↑(Fintype.card (DLDS.Search.RowAssignments.RowAlphabet c)) ^
                                              DLDS.Flow.Positions.readBound c position ≤
                                          DLDS.Flow.ProductionValidity.failureDensity (DLDS.Flow.productions g) g c
                                            position) ∧
                                    (∀ (position : DLDS.Search.AuthorizedPositions.Position)
                                        (failed :
                                          DLDS.Flow.Positions.FailedAt
                                            (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g c position),
                                        Fintype.card
                                            (DLDS.Search.FailureCylinders.FailureCylinder
                                              (DLDS.Flow.ProductionValidity.positionFailureWitness
                                                (DLDS.Flow.productions g) g c position failed)) =
                                          Fintype.card (DLDS.Search.RowAssignments.RowAlphabet c) ^
                                            (Fintype.card (DLDS.Search.RowAssignments.RowCoordinate c) -
                                              DLDS.Flow.Positions.readBound c position)) ∧
                                      (¬DLDS.Flow.Certificate.Accepted
                                              (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g c →
                                          ∃ position ∈ DLDS.Flow.Positions.positions g,
                                            ∃ witness,
                                              witness.support = DLDS.Flow.Positions.readSet c position ∧
                                                Fintype.card (DLDS.Search.FailureCylinders.FailureCylinder witness) =
                                                    Fintype.card (DLDS.Search.RowAssignments.RowAlphabet c) ^
                                                      (Fintype.card (DLDS.Search.RowAssignments.RowCoordinate c) -
                                                        DLDS.Flow.Positions.readBound c position) ∧
                                                  1 /
                                                      ↑(Fintype.card (DLDS.Search.RowAssignments.RowAlphabet c)) ^
                                                        DLDS.Flow.Positions.readBound c position ≤
                                                    DLDS.Flow.ProductionValidity.failureDensity
                                                      (DLDS.Flow.productions g) g c position) ∧
                                        (∀ (slot : ℕ) (v : Vertex),
                                            DLDS.Flow.Positions.FailedAt
                                                (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g c
                                                (DLDS.Flow.Position.rootDischarge slot v) ↔
                                              DLDS.Search.RowAssignments.RootRouteOpen c v ∨
                                                DLDS.Search.RowAssignments.RootRowEmpty c v) ∧
                                          (∀ (slot : ℕ) (v : Vertex),
                                              DLDS.Flow.Positions.FailedAt
                                                  (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g c
                                                  (DLDS.Flow.Position.productionRow slot v) ↔
                                                DLDS.Flow.ProductionValidity.ExtraProductionRoute
                                                    (DLDS.Flow.productions g) c v ∨
                                                  DLDS.Flow.ProductionValidity.MissingProductionRoute
                                                      (DLDS.Flow.productions g) c v ∨
                                                    DLDS.Flow.ProductionValidity.OrderedProductionDefect
                                                      (DLDS.Flow.productions g) c v) ∧
                                            (∀ (position : DLDS.Search.AuthorizedPositions.Position),
                                                DLDS.Flow.Positions.readVertices c position = [] →
                                                  DLDS.Flow.Positions.FailedAt
                                                      (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g c
                                                      position →
                                                    1 ≤
                                                      DLDS.Flow.ProductionValidity.failureDensity
                                                        (DLDS.Flow.productions g) g c position) ∧
                                              (∀ (slot : ℕ) (v : Vertex),
                                                  DLDS.Search.RowAssignments.RootRouteOpen c v ∨
                                                      DLDS.Search.RowAssignments.RootRowEmpty c v →
                                                    ∀ (other : DLDS.Search.RowAssignments.RowAssignment c),
                                                      DLDS.Search.FailureCylinders.AgreeOn
                                                          (DLDS.Flow.Positions.readSet c
                                                            (DLDS.Flow.Position.rootDischarge slot v))
                                                          (DLDS.Search.RowAssignments.rowAnchor c) other →
                                                        DLDS.Flow.Positions.FailedAt
                                                          (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g
                                                          (DLDS.Search.RowAssignments.decodeRows c other)
                                                          (DLDS.Flow.Position.rootDischarge slot v)) ∧
                                                (∀ (fs : List Formula) (goal : Formula) (height K : ℕ)
                                                    (assignment :
                                                      DLDS.Flow.Semantic.BranchingGrid.OccurrenceAssignment fs.length
                                                        height K),
                                                    DLDS.Flow.Semantic.BranchingGrid.occurrenceMarkedB fs goal height K
                                                          assignment =
                                                        true →
                                                      DLDS.NaturalDeduction.Derives [] goal) ∧
                                                  (∀ (fs : List Formula) (goal : Formula) (height K : ℕ)
                                                      (assignment :
                                                        DLDS.Flow.Semantic.BranchingGrid.OccurrenceAssignment fs.length
                                                          height K),
                                                      DLDS.Flow.Semantic.BranchingGrid.occurrenceMarkedB fs goal height
                                                            K assignment =
                                                          true →
                                                        ∃ tree,
                                                          DLDS.Flow.Semantic.BranchingGrid.extractOccurrenceGoalCone fs
                                                                goal height K assignment =
                                                              some tree ∧
                                                            tree.wellFormedB = true ∧
                                                              tree.conclusion = goal ∧
                                                                tree.dependencies = [] ∧ tree.height ≤ height) ∧
                                                    (∀ (d₁ d₂ : Graph),
                                                        DLDS.Flow.Semantic.buildFormulas d₁ =
                                                            DLDS.Flow.Semantic.buildFormulas d₂ →
                                                          DLDS.ProofSearch.GridSearch.LevelAssignments.levelBound d₁ =
                                                              DLDS.ProofSearch.GridSearch.LevelAssignments.levelBound
                                                                d₂ →
                                                            ∀ (goal : Formula),
                                                              ¬∃ paths,
                                                                  DLDS.ProofSearch.GridSearch.LevelAssignments.Marked
                                                                      (DLDS.Flow.Semantic.buildFormulas d₁) goal
                                                                      (DLDS.ProofSearch.GridSearch.LevelAssignments.levelBound
                                                                        d₁)
                                                                      paths ≠
                                                                    DLDS.ProofSearch.GridSearch.LevelAssignments.Marked
                                                                      (DLDS.Flow.Semantic.buildFormulas d₂) goal
                                                                      (DLDS.ProofSearch.GridSearch.LevelAssignments.levelBound
                                                                        d₂)
                                                                      paths) ∧
                                                      Function.Injective (DLDS.Search.RowAssignments.decodeRows c) ∧
                                                        ∀ (route : DLDS.Flow.Routes.Route),
                                                          [route, route] ≠ [route] ∧
                                                            DLDS.Certificate.Local.ListSetEq [route, route] [route] ∧
                                                              (¬∃ value ∈ [route, route], value ∉ [route]) ∧
                                                                ¬∃ value ∈ [route], value ∉ [route, route]
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Validity/RootConsequences.lean#L13)
:::

:::theorem "d-0786d7b6c9346bac" (lean := "DLDS.Flow.main_with")
Theorem 3.16 Flow and its three views

`DLDS.Flow.main_with`

```
DLDS.Flow.main_with : ∀ (productionList : DLDS.Flow.ProductionList) (d : Graph) (c : DLDS.Flow.Certificate),
  (DLDS.Flow.ValidWith productionList d ↔
      DLDS.Flow.Domain d ∧ DLDS.Flow.UnitLevels d ∧ DLDS.Flow.Grid.acceptedB productionList d = true) ∧
    (DLDS.Flow.ValidWith productionList d ↔
        ∃ cert, DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) d cert) ∧
      (DLDS.Flow.ValidWith productionList d ↔
          DLDS.Flow.Domain d ∧ DLDS.Flow.UnitLevels d ∧ DLDS.Flow.Readings.verdict productionList d) ∧
        (DLDS.Flow.ValidWith productionList d →
            ∀ v ∈ d.NODES,
              (Graph.neighborhood.outgoing v d).isEmpty = true → DLDS.NaturalDeduction.Derives [] v.FORMULA) ∧
          (DLDS.Flow.ValidWith productionList d ↔
              ∃ cert, DLDS.Flow.check { graph := d, productionList := productionList, certificate := cert } = true) ∧
            (DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) d c ↔
                ∀ position ∈ DLDS.Flow.Positions.positions d,
                  ¬DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position) ∧
              (DLDS.Flow.ValidWith productionList d →
                  ∀ root ∈ d.NODES,
                    (Graph.neighborhood.outgoing root d).isEmpty = true →
                      ∃ tree,
                        tree.wellFormedB = true ∧
                          tree.conclusion = root.FORMULA ∧
                            tree.dependencies = [] ∧
                              DLDS.Flow.Semantic.BranchingGrid.occurrenceMarkedB tree.formulas root.FORMULA
                                  tree.nodeCount (tree.formulas.length + tree.nodeCount)
                                  (DLDS.Flow.Semantic.BranchingGrid.encodeCertifiedNDTree tree.formulas tree ⋯) =
                                true) ∧
                (¬DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) d c →
                    ∃ position ∈ DLDS.Flow.Positions.positions d,
                      DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position ∧
                        DLDS.Flow.Positions.readBound c position ≤
                            (DLDS.Flow.Positions.readVertices c position).length ∧
                          1 /
                              ↑(Fintype.card (DLDS.Search.RowAssignments.RowAlphabet c)) ^
                                DLDS.Flow.Positions.readBound c position ≤
                            DLDS.Flow.ProductionValidity.failureDensity productionList d c position) ∧
                  (∀ (slot : ℕ) (v : Vertex),
                      DLDS.Flow.Positions.readBound c (DLDS.Flow.Position.productionRow slot v) ≤
                        1 + (DLDS.Flow.Routes.predsOf c.graph v).length) ∧
                    (DLDS.Flow.Positions.positions d).length =
                        d.NODES.length +
                            (List.filter (fun v => (Graph.neighborhood.outgoing v d).isEmpty) d.NODES).length +
                          3 ∧
                      (¬DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) d c →
                          ∃ position ∈ DLDS.Flow.Positions.positions d,
                            DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c
                              position) ∧
                        (∀ (position : DLDS.Search.AuthorizedPositions.Position),
                            DLDS.Flow.Positions.readBound c position ≤
                              (DLDS.Flow.Positions.readVertices c position).length) ∧
                          (∀ (slot : ℕ) (v : Vertex),
                              DLDS.Flow.Positions.readBound c (DLDS.Flow.Position.rootDischarge slot v) ≤ 1) ∧
                            (∀ (position : DLDS.Search.AuthorizedPositions.Position),
                                DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel productionList) d
                                    (DLDS.Search.RowAssignments.decodeRows c (DLDS.Search.RowAssignments.rowAnchor c))
                                    position =
                                  DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel productionList) d c
                                    position) ∧
                              (∀ (position : DLDS.Search.AuthorizedPositions.Position)
                                  (left right : DLDS.Search.RowAssignments.RowAssignment c),
                                  DLDS.Search.FailureCylinders.AgreeOn (DLDS.Flow.Positions.readSet c position) left
                                      right →
                                    DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel productionList) d
                                        (DLDS.Search.RowAssignments.decodeRows c left) position =
                                      DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel productionList) d
                                        (DLDS.Search.RowAssignments.decodeRows c right) position) ∧
                                (∀ (position : DLDS.Search.AuthorizedPositions.Position),
                                    DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c
                                        position →
                                      ∀ (other : DLDS.Search.RowAssignments.RowAssignment c),
                                        DLDS.Search.FailureCylinders.AgreeOn (DLDS.Flow.Positions.readSet c position)
                                            (DLDS.Search.RowAssignments.rowAnchor c) other →
                                          DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList)
                                            d (DLDS.Search.RowAssignments.decodeRows c other) position) ∧
                                  (∀ (position : DLDS.Search.AuthorizedPositions.Position),
                                      DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c
                                          position →
                                        1 /
                                            ↑(Fintype.card (DLDS.Search.RowAssignments.RowAlphabet c)) ^
                                              DLDS.Flow.Positions.readBound c position ≤
                                          DLDS.Flow.ProductionValidity.failureDensity productionList d c position) ∧
                                    (∀ (position : DLDS.Search.AuthorizedPositions.Position)
                                        (failed :
                                          DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList)
                                            d c position),
                                        Fintype.card
                                            (DLDS.Search.FailureCylinders.FailureCylinder
                                              (DLDS.Flow.ProductionValidity.positionFailureWitness productionList d c
                                                position failed)) =
                                          Fintype.card (DLDS.Search.RowAssignments.RowAlphabet c) ^
                                            (Fintype.card (DLDS.Search.RowAssignments.RowCoordinate c) -
                                              DLDS.Flow.Positions.readBound c position)) ∧
                                      (¬DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList)
                                              d c →
                                          ∃ position ∈ DLDS.Flow.Positions.positions d,
                                            ∃ witness,
                                              witness.support = DLDS.Flow.Positions.readSet c position ∧
                                                Fintype.card (DLDS.Search.FailureCylinders.FailureCylinder witness) =
                                                    Fintype.card (DLDS.Search.RowAssignments.RowAlphabet c) ^
                                                      (Fintype.card (DLDS.Search.RowAssignments.RowCoordinate c) -
                                                        DLDS.Flow.Positions.readBound c position) ∧
                                                  1 /
                                                      ↑(Fintype.card (DLDS.Search.RowAssignments.RowAlphabet c)) ^
                                                        DLDS.Flow.Positions.readBound c position ≤
                                                    DLDS.Flow.ProductionValidity.failureDensity productionList d c
                                                      position) ∧
                                        (∀ (slot : ℕ) (v : Vertex),
                                            DLDS.Flow.Positions.FailedAt
                                                (DLDS.Flow.ProductionRows.kernel productionList) d c
                                                (DLDS.Flow.Position.rootDischarge slot v) ↔
                                              DLDS.Search.RowAssignments.RootRouteOpen c v ∨
                                                DLDS.Search.RowAssignments.RootRowEmpty c v) ∧
                                          (∀ (slot : ℕ) (v : Vertex),
                                              DLDS.Flow.Positions.FailedAt
                                                  (DLDS.Flow.ProductionRows.kernel productionList) d c
                                                  (DLDS.Flow.Position.productionRow slot v) ↔
                                                DLDS.Flow.ProductionValidity.ExtraProductionRoute productionList c v ∨
                                                  DLDS.Flow.ProductionValidity.MissingProductionRoute productionList c
                                                      v ∨
                                                    DLDS.Flow.ProductionValidity.OrderedProductionDefect productionList
                                                      c v) ∧
                                            (∀ (position : DLDS.Search.AuthorizedPositions.Position),
                                                DLDS.Flow.Positions.readVertices c position = [] →
                                                  DLDS.Flow.Positions.FailedAt
                                                      (DLDS.Flow.ProductionRows.kernel productionList) d c position →
                                                    1 ≤
                                                      DLDS.Flow.ProductionValidity.failureDensity productionList d c
                                                        position) ∧
                                              (∀ (slot : ℕ) (v : Vertex),
                                                  DLDS.Search.RowAssignments.RootRouteOpen c v ∨
                                                      DLDS.Search.RowAssignments.RootRowEmpty c v →
                                                    ∀ (other : DLDS.Search.RowAssignments.RowAssignment c),
                                                      DLDS.Search.FailureCylinders.AgreeOn
                                                          (DLDS.Flow.Positions.readSet c
                                                            (DLDS.Flow.Position.rootDischarge slot v))
                                                          (DLDS.Search.RowAssignments.rowAnchor c) other →
                                                        DLDS.Flow.Positions.FailedAt
                                                          (DLDS.Flow.ProductionRows.kernel productionList) d
                                                          (DLDS.Search.RowAssignments.decodeRows c other)
                                                          (DLDS.Flow.Position.rootDischarge slot v)) ∧
                                                (∀ (fs : List Formula) (goal : Formula) (height K : ℕ)
                                                    (assignment :
                                                      DLDS.Flow.Semantic.BranchingGrid.OccurrenceAssignment fs.length
                                                        height K),
                                                    DLDS.Flow.Semantic.BranchingGrid.occurrenceMarkedB fs goal height K
                                                          assignment =
                                                        true →
                                                      DLDS.NaturalDeduction.Derives [] goal) ∧
                                                  (∀ (fs : List Formula) (goal : Formula) (height K : ℕ)
                                                      (assignment :
                                                        DLDS.Flow.Semantic.BranchingGrid.OccurrenceAssignment fs.length
                                                          height K),
                                                      DLDS.Flow.Semantic.BranchingGrid.occurrenceMarkedB fs goal height
                                                            K assignment =
                                                          true →
                                                        ∃ tree,
                                                          DLDS.Flow.Semantic.BranchingGrid.extractOccurrenceGoalCone fs
                                                                goal height K assignment =
                                                              some tree ∧
                                                            tree.wellFormedB = true ∧
                                                              tree.conclusion = goal ∧
                                                                tree.dependencies = [] ∧ tree.height ≤ height) ∧
                                                    (∀ (d₁ d₂ : Graph),
                                                        DLDS.Flow.Semantic.buildFormulas d₁ =
                                                            DLDS.Flow.Semantic.buildFormulas d₂ →
                                                          DLDS.ProofSearch.GridSearch.LevelAssignments.levelBound d₁ =
                                                              DLDS.ProofSearch.GridSearch.LevelAssignments.levelBound
                                                                d₂ →
                                                            ∀ (goal : Formula),
                                                              ¬∃ paths,
                                                                  DLDS.ProofSearch.GridSearch.LevelAssignments.Marked
                                                                      (DLDS.Flow.Semantic.buildFormulas d₁) goal
                                                                      (DLDS.ProofSearch.GridSearch.LevelAssignments.levelBound
                                                                        d₁)
                                                                      paths ≠
                                                                    DLDS.ProofSearch.GridSearch.LevelAssignments.Marked
                                                                      (DLDS.Flow.Semantic.buildFormulas d₂) goal
                                                                      (DLDS.ProofSearch.GridSearch.LevelAssignments.levelBound
                                                                        d₂)
                                                                      paths) ∧
                                                      Function.Injective (DLDS.Search.RowAssignments.decodeRows c) ∧
                                                        ∀ (route : DLDS.Flow.Routes.Route),
                                                          [route, route] ≠ [route] ∧
                                                            DLDS.Certificate.Local.ListSetEq [route, route] [route] ∧
                                                              (¬∃ value ∈ [route, route], value ∉ [route]) ∧
                                                                ¬∃ value ∈ [route], value ∉ [route, route]
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Validity/ProductionValidity/Main.lean#L14)
:::
