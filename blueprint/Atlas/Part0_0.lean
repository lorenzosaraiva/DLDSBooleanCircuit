import Verso
import VersoManual
import VersoBlueprint
import DLDS.Flow.Certificate.MixedPositions
import DLDS.Flow.Receiver.CombinedChecks.Views
import DLDS.Flow.Validity.GraphValidity
import DLDS.Flow.Validity.ProductionValidity.Completeness
import DLDS.Flow.ValidityResults
import DLDS.Graph.DLDS

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Validity and its three views · 1" =>

:::theorem "d-94f45747e6fb48f1" (lean := "DLDS.Flow.productions_authorized")
Definition 3.3 Productions of a DLDS

`DLDS.Flow.productions_authorized`

```
DLDS.Flow.productions_authorized : ∀ (g : Graph) (v : Vertex) (p : DLDS.Flow.ProductionRows.Production),
  (v, p) ∈ DLDS.Flow.productions g → DLDS.Flow.ProductionRows.authorizedB g v p = true
```

Axioms: `propext`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Validity/GraphValidity.lean#L29)
:::

:::definition "d-b6507cad7e7689fc" (lean := "DLDS.Flow.ValidWith")
Section 3.3 Flow

`DLDS.Flow.ValidWith`

```
DLDS.Flow.ValidWith : DLDS.Flow.ProductionList → Graph → Prop
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Receiver/CombinedChecks/Views.lean#L12)
:::

:::definition "d-4ccfe98f6217051c" (lean := "DLDS.Flow.Domain")
Definition 3.5 Well-formed structure

`DLDS.Flow.Domain`

```
DLDS.Flow.Domain : Graph → Prop
```

Axioms: `propext`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Receiver/CombinedChecks/Views.lean#L14)
:::

:::definition "d-4f6172f76c1ed83b" (lean := "DLDS.Flow.UnitLevels")
Definition 3.5 Well-formed structure

`DLDS.Flow.UnitLevels`

```
DLDS.Flow.UnitLevels : Graph → Prop
```

Axioms: none.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Graph/DLDS.lean#L544)
:::

:::definition "d-1ed6f53e3074977b" (lean := "DLDS.Flow.Valid")
Definition 3.6 Validity

`DLDS.Flow.Valid`

```
DLDS.Flow.Valid : Graph → Prop
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Validity/GraphValidity.lean#L35)
:::

:::theorem "d-72eb0e21ff436913" (lean := "DLDS.Flow.sound_of_some_productions")
Section 3.7 The main theorem

`DLDS.Flow.sound_of_some_productions`

```
DLDS.Flow.sound_of_some_productions : ∀ (d : Graph),
  (∃ productionList, DLDS.Flow.ValidWith productionList d) →
    ∀ v ∈ d.NODES, (Graph.neighborhood.outgoing v d).isEmpty = true → DLDS.NaturalDeduction.Derives [] v.FORMULA
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Validity/ProductionValidity/Completeness.lean#L40)
:::

:::theorem "d-7250a6bf28b1dce0" (lean := "DLDS.Flow.stored_eq_routes")
Theorem 3.9 Local checks determine the rows

`DLDS.Flow.stored_eq_routes`

```
DLDS.Flow.stored_eq_routes : ∀ (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph)
  (c : DLDS.Flow.Certificate),
  (∀ pos ∈ DLDS.Flow.Positions.positions d,
      DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel productionList) d c pos = true) →
    ∀ v ∈ d.NODES, c.row v = DLDS.Flow.ProductionRows.evaluate productionList d (DLDS.Flow.Routes.stdFuel d) v
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Certificate/MixedPositions.lean#L185)
:::

:::theorem "d-f951d4d6d1af7ab0" (lean := "DLDS.Flow.valid_iff_certificate")
Theorem 3.10 Validity and certificates

`DLDS.Flow.valid_iff_certificate`

```
DLDS.Flow.valid_iff_certificate : ∀ (productionList : DLDS.Flow.ProductionList) (d : Graph),
  (DLDS.Flow.ValidWith productionList d ↔
      ∃ cert, DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) d cert) ∧
    ∀ (cert : DLDS.Flow.Certificate),
      DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) d cert →
        ∀ v ∈ d.NODES, (Graph.neighborhood.outgoing v d).isEmpty = true → DLDS.NaturalDeduction.Derives [] v.FORMULA
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/ValidityResults.lean#L6)
:::

:::theorem "d-faa961242fdc92c8" (lean := "DLDS.Flow.valid_iff_grid")
Theorem 3.12 Validity and the grid

`DLDS.Flow.valid_iff_grid`

```
DLDS.Flow.valid_iff_grid : ∀ (productionList : DLDS.Flow.ProductionList) (d : Graph),
  DLDS.Flow.ValidWith productionList d ↔
    DLDS.Flow.Domain d ∧ DLDS.Flow.UnitLevels d ∧ DLDS.Flow.Grid.acceptedB productionList d = true
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/ValidityResults.lean#L13)
:::

:::theorem "d-fc569977fd63030a" (lean := "DLDS.Flow.valid_iff_readings")
Theorem 3.14 Validity and readings

`DLDS.Flow.valid_iff_readings`

```
DLDS.Flow.valid_iff_readings : ∀ (productionList : DLDS.Flow.ProductionList) (d : Graph),
  DLDS.Flow.ValidWith productionList d ↔
    DLDS.Flow.Domain d ∧ DLDS.Flow.UnitLevels d ∧ DLDS.Flow.Readings.verdict productionList d
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/ValidityResults.lean#L17)
:::

:::theorem "d-9aa4ddebae5f40d9" (lean := "DLDS.Flow.Readings.occurrence_iff")
Proposition 3.15 Readings and routes

`DLDS.Flow.Readings.occurrence_iff`

```
DLDS.Flow.Readings.occurrence_iff : ∀ (productionList : DLDS.Flow.ProductionList) (graph : Graph),
  DLDS.Flow.Domain graph →
    ∀ v ∈ graph.NODES,
      ∀ (r : DLDS.Flow.Routes.Route),
        (∃ key, DLDS.Flow.ReadingTrees.vertex key = v ∧ DLDS.Flow.Readings.Payload productionList graph key r) ↔
          r ∈ DLDS.Compression.Output.evaluate productionList graph (DLDS.Flow.Routes.stdFuel graph) v
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Receiver/CombinedChecks/Views.lean#L33)
:::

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
