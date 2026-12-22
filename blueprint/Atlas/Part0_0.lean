import Verso
import VersoManual
import VersoBlueprint
import DLDS.Flow.Validity.GraphValidity

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Rule applications" =>

%%%
number := false
%%%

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
