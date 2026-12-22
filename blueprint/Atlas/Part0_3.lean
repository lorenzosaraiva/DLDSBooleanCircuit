import Verso
import VersoManual
import VersoBlueprint
import DLDS.Flow.ValidityResults

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "The grid" =>

%%%
number := false
%%%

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
