import Verso
import VersoManual
import VersoBlueprint
import DLDS.Search.Circuit.CombinedPrograms.Counts

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Measured resources" =>

%%%
number := false
%%%

:::theorem "d-c10bc72c0bb4f134" (lean := "DLDS.Flow.Circuit.gateCount_eq")
Section 5.6

`DLDS.Flow.Circuit.gateCount_eq`

```
 @DLDS.Flow.Circuit.gateCount_eq : ∀ {F : ℕ} (l : DLDS.Search.Circuit.Permitted.Layout F) (g : Graph)
  (tb : DLDS.Flow.ProductionRows.ProductionEntries),
  DLDS.Flow.Circuit.gateCount l g tb = List.length (DLDS.Flow.Circuit.program l g tb).oracle
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/Circuit/CombinedPrograms/Counts.lean#L46)
:::

:::theorem "d-a91ed4a623a118c1" (lean := "DLDS.Flow.Circuit.wireCount_eq")
Section 5.6

`DLDS.Flow.Circuit.wireCount_eq`

```
 @DLDS.Flow.Circuit.wireCount_eq : ∀ {F : ℕ} (l : DLDS.Search.Circuit.Permitted.Layout F) (g : Graph)
  (tb : DLDS.Flow.ProductionRows.ProductionEntries),
  DLDS.Flow.Circuit.wireCount l g tb = (DLDS.Flow.Circuit.program l g tb).wires
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/Circuit/CombinedPrograms/Counts.lean#L52)
:::
