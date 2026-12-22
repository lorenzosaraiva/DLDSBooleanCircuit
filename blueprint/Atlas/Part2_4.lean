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

:::theorem "Section 5.6" (lean := "DLDS.Flow.Circuit.gateCount_eq, DLDS.Flow.Circuit.wireCount_eq")
*Section 5.6*

The number of gates and wires of the circuit of Theorem 5.3 is computed by functions that are proved equal to the size of the generated circuit, without building it.

`DLDS.Flow.Circuit.gateCount_eq`

```
 @DLDS.Flow.Circuit.gateCount_eq : ∀ {F : ℕ} (l : DLDS.Search.Circuit.Permitted.Layout F) (g : Graph)
  (tb : DLDS.Flow.ProductionRows.ProductionEntries),
  DLDS.Flow.Circuit.gateCount l g tb = List.length (DLDS.Flow.Circuit.program l g tb).oracle
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/Circuit/CombinedPrograms/Counts.lean#L46)

`DLDS.Flow.Circuit.wireCount_eq`

```
 @DLDS.Flow.Circuit.wireCount_eq : ∀ {F : ℕ} (l : DLDS.Search.Circuit.Permitted.Layout F) (g : Graph)
  (tb : DLDS.Flow.ProductionRows.ProductionEntries),
  DLDS.Flow.Circuit.wireCount l g tb = (DLDS.Flow.Circuit.program l g tb).wires
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/Circuit/CombinedPrograms/Counts.lean#L52)

:::
