import Verso
import VersoManual
import VersoBlueprint
import DLDS.Size.Cost.CombinedRoutesComplete

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Classical checking" =>

%%%
number := false
%%%

:::theorem "d-6d4ae25631c2267a" (lean := "DLDS.Flow.Costed.checker_bound")
Proposition 5.11 Checking is polynomial in what is supplied

`DLDS.Flow.Costed.checker_bound`

```
DLDS.Flow.Costed.checker_bound : ∀ (p : Package),
  (DLDS.Flow.Costed.checkerRun false p).2 ≤ DLDS.Size.CheckerCost.checkerBudget (DLDS.Encoding.BitCost.Cost.package p)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Size/Cost/CombinedRoutesComplete.lean#L32)
:::
