import Verso
import VersoManual
import VersoBlueprint
import DLDS.NonHamiltonicity.PositionalProof.OrderWidth

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Context width of the generated proofs" =>

%%%
number := false
%%%

:::theorem "Theorem 6.11. Path orderings and width" (lean := "DLDS.NonHamiltonicity.path_order_width")
*Theorem 6.11. Path orderings and width*

Let $`G` be a graph on $`n` vertices and $`t_G` its generated proof. For every set $`S` of fewer than $`n` vertices, the number of orderings of $`S` in which consecutive vertices are adjacent in $`G` is at most $`C(t_G)`.

`DLDS.NonHamiltonicity.path_order_width`

```
DLDS.NonHamiltonicity.path_order_width : ∀ (edge : ℕ → ℕ → Bool) (n : ℕ) (vs : List ℕ),
  vs.Nodup →
    (∀ v ∈ vs, v ∈ DLDS.NonHamiltonicity.GraphProof.vertices n) →
      vs.length < n →
        (DLDS.NonHamiltonicity.pathOrders edge vs).card ≤ DLDS.Size.contextWidth (DLDS.NonHamiltonicity.tree edge n)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/PositionalProof/OrderWidth.lean#L56)

:::
