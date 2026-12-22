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

:::definition "d-b6507cad7e7689fc" (lean := "DLDS.Flow.ValidWith")
Section 3.3

`DLDS.Flow.ValidWith`

```
DLDS.Flow.ValidWith : DLDS.Flow.ProductionList → Graph → Prop
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Receiver/CombinedChecks/Views.lean#L12)
:::
