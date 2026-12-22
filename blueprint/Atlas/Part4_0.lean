import Verso
import VersoManual
import VersoBlueprint
import DLDS.NonHamiltonicity.GraphFormula.Derivability
import DLDS.NonHamiltonicity.GraphFormula.Size

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "The formula of a graph" =>

%%%
number := false
%%%

:::definition "d-004b669120f99f84" (lean := "DLDS.NonHamiltonicity.schemaFormula")
Definition 7.1 Formula of a graph

`DLDS.NonHamiltonicity.schemaFormula`

```
DLDS.NonHamiltonicity.schemaFormula : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph → Formula
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/GraphFormula/Derivability.lean#L11)
:::

:::theorem "d-2e3f7c0147d31919" (lean := "DLDS.NonHamiltonicity.schema_formula_nodes")
Theorem 7.2 Size of the formula

`DLDS.NonHamiltonicity.schema_formula_nodes`

```
DLDS.NonHamiltonicity.schema_formula_nodes : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph),
  DLDS.Encoding.BitCost.formulaNodes (DLDS.NonHamiltonicity.schemaFormula g) ≤ 18 * g.n ^ 3 + 4 * g.n ^ 2 + 10 * g.n + 1
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/GraphFormula/Size.lean#L78)
:::

:::theorem "d-9f9800cbd8079328" (lean := "DLDS.NonHamiltonicity.schema_context_length")
Theorem 7.2 Size of the formula

`DLDS.NonHamiltonicity.schema_context_length`

```
DLDS.NonHamiltonicity.schema_context_length : ∀ (edge : ℕ → ℕ → Bool) (n : ℕ),
  (DLDS.NonHamiltonicity.schemaContext edge n).length ≤ 3 * n ^ 3 + 3 * n
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/GraphFormula/Size.lean#L58)
:::
