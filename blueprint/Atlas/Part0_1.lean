import Verso
import VersoManual
import VersoBlueprint
import DLDS.Flow.Receiver.CombinedChecks.Views
import DLDS.Flow.Validity.GraphValidity
import DLDS.Graph.DLDS

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Flow" =>

%%%
number := false
%%%

:::definition "Definition 3.5. Well-formed structure" (lean := "DLDS.Flow.Domain, DLDS.Flow.UnitLevels")
*Definition 3.5. Well-formed structure*

A DLDS is _well formed_ when every deduction edge joins listed vertices and goes down exactly one level, and every vertex that has both an incoming and an outgoing deduction edge has one of three shapes: two of its premises form the major and minor premise of an elimination; or it has exactly one incoming edge, which supplies the consequent of its implication; or it has at least two incoming edges, all of which supply that consequent. A vertex marked as a hypothesis may have any of the three shapes. These conditions are decidable by inspecting the graph and involve no route and no production.

`DLDS.Flow.Domain`

```
DLDS.Flow.Domain : Graph → Prop
```

Axioms: `propext`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Receiver/CombinedChecks/Views.lean#L14)

`DLDS.Flow.UnitLevels`

```
DLDS.Flow.UnitLevels : Graph → Prop
```

Axioms: none.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Graph/DLDS.lean#L544)

:::

:::definition "Definition 3.6. Validity" (lean := "DLDS.Flow.Valid")
*Definition 3.6. Validity*

A DLDS $`d` is _valid_, written $`\mathrm{Flow}(d)`, when it is well formed and, at every root $`r` of $`d`, the set $`\mathrm{Flow}(d,r)` is nonempty and every route in it is closed.

`DLDS.Flow.Valid`

```
DLDS.Flow.Valid : Graph → Prop
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Validity/GraphValidity.lean#L35)

:::

:::definition "Section 3.3" (lean := "DLDS.Flow.ValidWith")
*Section 3.3*

In Lean, Flow is defined for an arbitrary list of productions, and $`\mathrm{Flow}(d)` is its value at the productions of $`d`; the statements that are proved for every list are used at that one.

`DLDS.Flow.ValidWith`

```
DLDS.Flow.ValidWith : DLDS.Flow.ProductionList → Graph → Prop
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Receiver/CombinedChecks/Views.lean#L12)

:::
