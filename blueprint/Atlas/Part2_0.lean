import Verso
import VersoManual
import VersoBlueprint
import DLDS.Flow.Grid.BranchingCompleteness
import DLDS.Flow.ValidityResults
import DLDS.Search.Circuit.CombinedPrograms.Oracle
import DLDS.Search.Circuit.CombinedPrograms.Polynomial
import DLDS.Search.LocalTests
import DLDS.Search.RouteTests
import DLDS.Size.Bits.AssignmentEncoding

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Verification and proof search · 1" =>

:::theorem "d-4f52a1959cee3aff" (lean := "DLDS.Flow.accepted_iff_no_failed_position")
Theorem 5.1 Validity is the absence of a marked position

`DLDS.Flow.accepted_iff_no_failed_position`

```
DLDS.Flow.accepted_iff_no_failed_position : ∀ (productionList : DLDS.Flow.ProductionList) (d : Graph)
  (c : DLDS.Flow.Certificate),
  DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) d c ↔
    ∀ position ∈ DLDS.Flow.Positions.positions d,
      ¬DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/ValidityResults.lean#L29)
:::

:::theorem "d-f329edea4cd21953" (lean := "DLDS.Flow.failed_check_rows")
Proposition 5.2 A failed check depends only on the rows it reads

`DLDS.Flow.failed_check_rows`

```
DLDS.Flow.failed_check_rows : ∀ (productionList : DLDS.Flow.ProductionList) (d : Graph) (c : DLDS.Flow.Certificate),
  (∀ (position : DLDS.Search.AuthorizedPositions.Position),
      DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position →
        ∀ (other : DLDS.Search.RowAssignments.RowAssignment c),
          DLDS.Search.FailureCylinders.AgreeOn (DLDS.Flow.Positions.readSet c position)
              (DLDS.Search.RowAssignments.rowAnchor c) other →
            DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d
              (DLDS.Search.RowAssignments.decodeRows c other) position) ∧
    (∀ (slot : ℕ) (v : Vertex),
        DLDS.Flow.Positions.readBound c (DLDS.Flow.Position.productionRow slot v) ≤
          1 + (DLDS.Flow.Routes.predsOf c.graph v).length) ∧
      (∀ (slot : ℕ) (v : Vertex), DLDS.Flow.Positions.readBound c (DLDS.Flow.Position.rootDischarge slot v) ≤ 1) ∧
        (∀ (position : DLDS.Search.AuthorizedPositions.Position)
            (failed : DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position),
            Fintype.card
                (DLDS.Search.FailureCylinders.FailureCylinder
                  (DLDS.Flow.ProductionValidity.positionFailureWitness productionList d c position failed)) =
              Fintype.card (DLDS.Search.RowAssignments.RowAlphabet c) ^
                (Fintype.card (DLDS.Search.RowAssignments.RowCoordinate c) -
                  DLDS.Flow.Positions.readBound c position)) ∧
          ∀ (position : DLDS.Search.AuthorizedPositions.Position),
            DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position →
              1 /
                  ↑(Fintype.card (DLDS.Search.RowAssignments.RowAlphabet c)) ^
                    DLDS.Flow.Positions.readBound c position ≤
                DLDS.Flow.ProductionValidity.failureDensity productionList d c position
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/ValidityResults.lean#L35)
:::

:::theorem "d-ca888fe61d0766dc" (lean := "DLDS.Flow.Circuit.program_correct")
Theorem 5.3 The verification oracle

`DLDS.Flow.Circuit.program_correct`

```
 @DLDS.Flow.Circuit.program_correct : ∀ {F : ℕ} (l : DLDS.Search.Circuit.Permitted.Layout F) (graph : Graph)
  (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (shape : Fin l.shapes.length)
  (profiles : Fin l.shapes[shape].keys.length → List DLDS.Flow.Routes.Route) (fits : l.Fits shape profiles)
  (index : Fin (2 ^ l.indexBits)),
  l.shapes.length ≤ 2 ^ l.shapeBits →
    (DLDS.Flow.Positions.positions graph).length ≤ 2 ^ l.indexBits →
      ([] :: DLDS.Search.Circuit.graphWords l.shapes[shape].graph).length ≤ 2 ^ l.wordBits →
        (∀ v ∈ graph.NODES, ∃ i, l.basis i = v.FORMULA) →
          (DLDS.Flow.Circuit.program l graph productionList).value (l.encode shape profiles fits index) =
            DLDS.Flow.Circuit.indexedFailure productionList graph
              (DLDS.Search.Circuit.Permitted.certificate l.shapes[shape].graph l.shapes[shape].keys profiles) ↑index
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/Circuit/CombinedPrograms/Oracle.lean#L85)
:::

:::theorem "d-c91afa88b0f733e8" (lean := "DLDS.Flow.Circuit.oracle_xor")
Theorem 5.3 The verification oracle

`DLDS.Flow.Circuit.oracle_xor`

```
 @DLDS.Flow.Circuit.oracle_xor : ∀ {F : ℕ} (l : DLDS.Search.Circuit.Permitted.Layout F) (graph : Graph)
  (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (shape : Fin l.shapes.length)
  (profiles : Fin l.shapes[shape].keys.length → List DLDS.Flow.Routes.Route) (fits : l.Fits shape profiles)
  (index : Fin (2 ^ l.indexBits)) (target : Bool),
  l.shapes.length ≤ 2 ^ l.shapeBits →
    (DLDS.Flow.Positions.positions graph).length ≤ 2 ^ l.indexBits →
      ([] :: DLDS.Search.Circuit.graphWords l.shapes[shape].graph).length ≤ 2 ^ l.wordBits →
        (∀ v ∈ graph.NODES, ∃ i, l.basis i = v.FORMULA) →
          DLDS.Search.Circuit.eval (DLDS.Flow.Circuit.program l graph productionList).oracle
              (DLDS.Search.Circuit.Permitted.inputTarget (DLDS.Flow.Circuit.program l graph productionList)
                (l.encode shape profiles fits index) target) =
            DLDS.Search.Circuit.Permitted.inputTarget (DLDS.Flow.Circuit.program l graph productionList)
              (l.encode shape profiles fits index)
              (target ^^
                DLDS.Flow.Circuit.indexedFailure productionList graph
                  (DLDS.Search.Circuit.Permitted.certificate l.shapes[shape].graph l.shapes[shape].keys profiles)
                  ↑index)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/Circuit/CombinedPrograms/Oracle.lean#L97)
:::

:::theorem "d-05d250fb6c871611" (lean := "DLDS.Flow.Circuit.polynomial_resources")
Theorem 5.3 The verification oracle

`DLDS.Flow.Circuit.polynomial_resources`

```
 @DLDS.Flow.Circuit.polynomial_resources : ∀ {F : ℕ} (l : DLDS.Search.Circuit.Permitted.Layout F) (graph : Graph)
  (productionList : DLDS.Flow.ProductionRows.ProductionEntries),
  have N := DLDS.Flow.Circuit.scale l graph productionList;
  (DLDS.Flow.Circuit.program l graph productionList).code.length ≤ DLDS.Flow.Circuit.polynomial N ∧
    List.length (DLDS.Flow.Circuit.program l graph productionList).oracle ≤ 4 * DLDS.Flow.Circuit.polynomial N + 1 ∧
      (DLDS.Flow.Circuit.program l graph productionList).wires ≤
        2 * N + N ^ 3 * (1 + 2 * N) + DLDS.Flow.Circuit.polynomial N + 1
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/Circuit/CombinedPrograms/Polynomial.lean#L50)
:::

:::theorem "d-c8ccf968a941f100" (lean := "DLDS.ProofSearch.LevelAssignments.readOrbit_card")
Section 5.4 Proof search on the grid

`DLDS.ProofSearch.LevelAssignments.readOrbit_card`

```
DLDS.ProofSearch.LevelAssignments.readOrbit_card : ∀ (fs : List Formula) (goal : Formula) (height : ℕ)
  (assignment : DLDS.ProofSearch.GridSearch.LevelAssignments.Counting.Assignment fs height),
  Fintype.card (DLDS.ProofSearch.GridSearch.LevelAssignments.Counting.ReadOrbit fs goal height assignment) =
    (DLDS.ProofSearch.GridSearch.InstructionAlphabet.alphabetFor fs).length ^
      (fs.length * height - DLDS.ProofSearch.GridSearch.LevelAssignments.Counting.readCount fs goal height assignment)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Size/Bits/AssignmentEncoding.lean#L105)
:::

:::theorem "d-9b35c359f22c4d8d" (lean := "DLDS.ProofSearch.derivable_iff_marked")
Theorem 5.5 Proof search is sound and complete

`DLDS.ProofSearch.derivable_iff_marked`

```
DLDS.ProofSearch.derivable_iff_marked : ∀ (goal : Formula),
  DLDS.NaturalDeduction.Derives [] goal ↔
    ∃ fs height K assignment, DLDS.Flow.Semantic.BranchingGrid.occurrenceMarkedB fs goal height K assignment = true
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Grid/BranchingCompleteness.lean#L573)
:::

:::theorem "d-81f0f59370672093" (lean := "DLDS.Search.LocalTests.elim_bits")
Section 5.5, dependency bits Readings and positions

`DLDS.Search.LocalTests.elim_bits`

```
 @DLDS.Search.LocalTests.elim_bits : ∀ {ι : Type} (s : DLDS.Flow.ProductionFlow.Spec ι)
  (prior : ι → List DLDS.Flow.Routes.Route) (p : ι) {major minor : DLDS.Flow.ProductionFlow.Use ι}
  {seeds : List (DLDS.Flow.ProductionFlow.Seed ι)},
  s.rule p = DLDS.Flow.ProductionFlow.Rule.elim major minor seeds →
    ∀ r ∈ DLDS.Flow.ProductionFlow.step s prior p,
      ∃ rM ∈ prior major.port,
        ∃ rm ∈ prior minor.port,
          (∃ tail,
              DLDS.Flow.ProductionFlow.cross major rM = some tail ∧
                DLDS.Flow.ProductionFlow.cross minor rm = some tail) ∧
            ∀ (H : Formula),
              DLDS.Search.LocalTests.depBit H r.1 =
                (DLDS.Search.LocalTests.depBit H rm.1 || DLDS.Search.LocalTests.depBit H rM.1)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/LocalTests.lean#L142)
:::

:::theorem "d-e663af46d7511dbf" (lean := "DLDS.Search.RouteTests.valid_iff_route_tests")
Section 5.5, route tests Readings and positions

`DLDS.Search.RouteTests.valid_iff_route_tests`

```
DLDS.Search.RouteTests.valid_iff_route_tests : ∀ (productionList : DLDS.Flow.ProductionList) (d : Graph),
  DLDS.Flow.ValidWith productionList d ↔
    ∃ c source target, ∀ t ∈ DLDS.Search.RouteTests.routeTests d productionList c source target, t = true
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/RouteTests.lean#L392)
:::

:::theorem "d-345cffc708a97445" (lean := "DLDS.Search.RouteTests.produced_congr")
Section 5.5, route tests Readings and positions

`DLDS.Search.RouteTests.produced_congr`

```
DLDS.Search.RouteTests.produced_congr : ∀ (productionList : DLDS.Flow.ProductionList) (c c' : DLDS.Flow.Certificate)
  (v : Vertex) (o : DLDS.Search.RouteTests.Origin),
  c.graph = c'.graph →
    (∀ (u : Vertex) (p : DLDS.Flow.ProductionRows.Production),
        productionList[o.entry]? = some (u, p) →
          match p with
          | DLDS.Flow.ProductionFlow.Rule.hyp uses => True
          | DLDS.Flow.ProductionFlow.Rule.intro discharge a reseed =>
            (c.row a.port)[o.major]? = (c'.row a.port)[o.major]?
          | DLDS.Flow.ProductionFlow.Rule.elim a b reseed =>
            (c.row a.port)[o.major]? = (c'.row a.port)[o.major]? ∧
              (c.row b.port)[o.minor]? = (c'.row b.port)[o.minor]?) →
      DLDS.Search.RouteTests.produced productionList c v o = DLDS.Search.RouteTests.produced productionList c' v o
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/RouteTests.lean#L239)
:::

:::theorem "d-e4f097a4817c6310" (lean := "DLDS.Search.LocalTests.intro_bits")
Section 5.5, dependency bits Readings and positions

`DLDS.Search.LocalTests.intro_bits`

```
 @DLDS.Search.LocalTests.intro_bits : ∀ {ι : Type} (s : DLDS.Flow.ProductionFlow.Spec ι)
  (prior : ι → List DLDS.Flow.Routes.Route) (p : ι) {a : Formula} {u : DLDS.Flow.ProductionFlow.Use ι}
  {seeds : List (DLDS.Flow.ProductionFlow.Seed ι)},
  s.rule p = DLDS.Flow.ProductionFlow.Rule.intro a u seeds →
    ∀ r ∈ DLDS.Flow.ProductionFlow.step s prior p,
      ∃ r0 ∈ prior u.port,
        (DLDS.Flow.ProductionFlow.cross u r0).isSome = true ∧
          ∀ (H : Formula),
            DLDS.Search.LocalTests.depBit H r.1 = (DLDS.Search.LocalTests.depBit H r0.1 && decide (H ≠ a))
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/LocalTests.lean#L126)
:::

:::theorem "d-97040bcf588826a5" (lean := "DLDS.Search.LocalTests.passing_row_bits")
Section 5.5, dependency bits Readings and positions

`DLDS.Search.LocalTests.passing_row_bits`

```
DLDS.Search.LocalTests.passing_row_bits : ∀ (productionList : DLDS.Flow.ProductionList) (c : DLDS.Flow.Certificate)
  (v : Vertex),
  c.row v = DLDS.Flow.Certificate.expectedRow (DLDS.Flow.ProductionRows.kernel productionList) c v →
    ∀ r ∈ c.row v,
      ∃ entry ∈ productionList,
        (entry.1 == v) = true ∧
          DLDS.Flow.ProductionRows.authorizedB c.graph v entry.2 = true ∧
            match entry.2 with
            | DLDS.Flow.ProductionFlow.Rule.hyp uses =>
              ∀ (H : Formula), DLDS.Search.LocalTests.depBit H r.1 = decide (H = v.FORMULA)
            | DLDS.Flow.ProductionFlow.Rule.intro a u reseed =>
              ∃ r0 ∈ c.row u.port,
                ∀ (H : Formula),
                  DLDS.Search.LocalTests.depBit H r.1 = (DLDS.Search.LocalTests.depBit H r0.1 && decide (H ≠ a))
            | DLDS.Flow.ProductionFlow.Rule.elim major minor reseed =>
              ∃ rM ∈ c.row major.port,
                ∃ rm ∈ c.row minor.port,
                  ∀ (H : Formula),
                    DLDS.Search.LocalTests.depBit H r.1 =
                      (DLDS.Search.LocalTests.depBit H rm.1 || DLDS.Search.LocalTests.depBit H rM.1)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/LocalTests.lean#L170)
:::
