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

:::definition "Definition 7.1. Formula of a graph" (lean := "DLDS.NonHamiltonicity.schemaFormula")
*Definition 7.1. Formula of a graph*

The formula $`\alpha_G` is the implication whose antecedents are all the hypotheses above, in a fixed order, and whose conclusion is $`q`.

`DLDS.NonHamiltonicity.schemaFormula`

```
DLDS.NonHamiltonicity.schemaFormula : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph → Formula
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/GraphFormula/Derivability.lean#L11)

:::

:::theorem "Theorem 7.2. Size of the formula" (lean := "DLDS.NonHamiltonicity.schema_context_length, DLDS.NonHamiltonicity.schema_formula_nodes")
*Theorem 7.2. Size of the formula*

For a graph on $`n` vertices, $`\alpha_G` has at most $`3n^{3}+3n` hypotheses and at most $`18n^{3}+4n^{2}+10n+1` syntax nodes. Counting also the characters of the names of its atoms, its length is bounded by a polynomial of degree four in $`n`.

`DLDS.NonHamiltonicity.schema_context_length`

```
DLDS.NonHamiltonicity.schema_context_length : ∀ (edge : ℕ → ℕ → Bool) (n : ℕ),
  (DLDS.NonHamiltonicity.schemaContext edge n).length ≤ 3 * n ^ 3 + 3 * n
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/GraphFormula/Size.lean#L58)

`DLDS.NonHamiltonicity.schema_formula_nodes`

```
DLDS.NonHamiltonicity.schema_formula_nodes : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph),
  DLDS.Encoding.BitCost.formulaNodes (DLDS.NonHamiltonicity.schemaFormula g) ≤ 18 * g.n ^ 3 + 4 * g.n ^ 2 + 10 * g.n + 1
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/GraphFormula/Size.lean#L78)

:::
