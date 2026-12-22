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

:::theorem "Proposition 5.11. Checking is polynomial in what is supplied" (lean := "DLDS.Flow.Costed.checker_bound")
*Proposition 5.11. Checking is polynomial in what is supplied*

An instrumented implementation of the checker returns the same verdict as the checker on every input and performs a number of elementary steps bounded by a polynomial of degree ten in the length of its input, with no assumption on how the input was produced.

`DLDS.Flow.Costed.checker_bound`

```
DLDS.Flow.Costed.checker_bound : ∀ (p : Package),
  (DLDS.Flow.Costed.checkerRun false p).2 ≤ DLDS.Size.CheckerCost.checkerBudget (DLDS.Encoding.BitCost.Cost.package p)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Size/Cost/CombinedRoutesComplete.lean#L32)

:::
