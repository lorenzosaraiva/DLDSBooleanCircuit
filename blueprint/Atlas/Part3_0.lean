import Verso
import VersoManual
import VersoBlueprint
import DLDS.Compression.ContractionScan.Separation
import DLDS.Compression.TreeVertexBound
import DLDS.Flow.Certificate.CrossCertificate.FilterBounds
import DLDS.Size.Graph.SymbolCount

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "What is measured" =>

%%%
number := false
%%%

:::definition "Definition 6.1. Size of a graph" (lean := "DLDS.Size.graphSize")
*Definition 6.1. Size of a graph*

The _size_ of a DLDS is the number of symbols needed to write it in the unit of the report on horizontal compression (Section 7 of the report): its vertices, its deduction edges with their colors and dependency labels, and its ancestor edges with their paths.

`DLDS.Size.graphSize`

```
DLDS.Size.graphSize : Graph → ℕ
```

Axioms: `propext`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Size/Graph/SymbolCount.lean#L14)

:::

:::definition "Definition 6.2. Size of a certificate" (lean := "DLDS.Size.routeCount")
*Definition 6.2. Size of a certificate*

The size of a certificate is the total number of routes stored in its rows.

`DLDS.Size.routeCount`

```
DLDS.Size.routeCount : DLDS.Flow.Certificate → ℕ
```

Axioms: `propext`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Certificate/CrossCertificate/FilterBounds.lean#L15)

:::

:::theorem "Proposition 6.3. Vertices" (lean := "DLDS.Compression.compress_vertex_bound_of_tree, DLDS.Compression.compress_vertex_bound")
*Proposition 6.3. Vertices*

If no two vertices of the compressed proof of $`t` have the same formula at the same level, it has at most $`(H+1)\,N` vertices.

`DLDS.Compression.compress_vertex_bound_of_tree`

```
DLDS.Compression.compress_vertex_bound_of_tree : ∀ (t : DLDS.NaturalDeduction.Tree),
  DLDS.Size.GraphSymbolSize.Roles (DLDS.Compression.compress t) →
    (DLDS.Compression.compress t).NODES.length ≤ (t.height + 1) * DLDS.Size.LabelContext.formulaCount t
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/TreeVertexBound.lean#L6)

`DLDS.Compression.compress_vertex_bound`

```
DLDS.Compression.compress_vertex_bound : ∀ (t : DLDS.NaturalDeduction.Tree),
  DLDS.Size.GraphSymbolSize.Roles (DLDS.Compression.compress t) →
    (DLDS.Compression.compress t).NODES.length ≤
      (DLDS.Size.GraphSymbolSize.h (DLDS.Compression.compress t) + 1) *
        DLDS.Size.GraphSymbolSize.m (DLDS.Compression.compress t)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Separation.lean#L52)

:::
