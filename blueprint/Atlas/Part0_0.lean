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

:::theorem "Definition 3.3. Productions of a DLDS" (lean := "DLDS.Flow.productions_authorized")
*Definition 3.3. Productions of a DLDS*

A production at $`v` is _supported_ by $`d` when its kind fits the vertex,

each of its uses is a deduction edge of $`d` into $`v` with exactly that

source, color and label, and each of its addressed seeds is the path of an

ancestor edge of $`d` that arrives at $`v`. The kind fits when: for a

hypothesis, $`v` is marked as a hypothesis; for an introduction discharging

$`X`, the formula of $`v` is $`X\supset Y` and the premise carries $`Y`; for an

elimination, the major premise carries $`X\supset Y`, the minor premise carries

$`X`, and $`v` carries $`Y`. The _productions of $`d`_ at $`v` are those of

the following that $`d` supports:

1. the hypothesis whose seeds are the plain seed and one addressed seed for each ancestor edge that arrives at $`v`;
2. for each deduction edge into $`v`, the introduction that uses it;
3. for each ordered pair of deduction edges into $`v`, the elimination that uses the first for the major premise and the second for the minor premise.

The introductions and eliminations carry every addressed seed of $`v`.

`DLDS.Flow.productions_authorized`

```
DLDS.Flow.productions_authorized : ∀ (g : Graph) (v : Vertex) (p : DLDS.Flow.ProductionRows.Production),
  (v, p) ∈ DLDS.Flow.productions g → DLDS.Flow.ProductionRows.authorizedB g v p = true
```

Axioms: `propext`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Validity/GraphValidity.lean#L29)

:::
