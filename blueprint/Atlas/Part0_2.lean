import Verso
import VersoManual
import VersoBlueprint
import DLDS.Flow.Certificate.MixedPositions
import DLDS.Flow.ValidityResults

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "The certificate" =>

%%%
number := false
%%%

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
