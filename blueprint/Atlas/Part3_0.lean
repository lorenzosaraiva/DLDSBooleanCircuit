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

:::definition "d-abab7931db2cda41" (lean := "DLDS.Size.graphSize")
Definition 6.1 Size of a graph

`DLDS.Size.graphSize`

```
DLDS.Size.graphSize : Graph → ℕ
```

Axioms: `propext`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Size/Graph/SymbolCount.lean#L14)
:::

:::definition "d-2f938904b03d47c3" (lean := "DLDS.Size.routeCount")
Definition 6.2 Size of a certificate

`DLDS.Size.routeCount`

```
DLDS.Size.routeCount : DLDS.Flow.Certificate → ℕ
```

Axioms: `propext`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Certificate/CrossCertificate/FilterBounds.lean#L15)
:::

:::theorem "d-83d82b40a14f4a49" (lean := "DLDS.Compression.compress_vertex_bound_of_tree")
Proposition 6.3 Vertices

`DLDS.Compression.compress_vertex_bound_of_tree`

```
DLDS.Compression.compress_vertex_bound_of_tree : ∀ (t : DLDS.NaturalDeduction.Tree),
  DLDS.Size.GraphSymbolSize.Roles (DLDS.Compression.compress t) →
    (DLDS.Compression.compress t).NODES.length ≤ (t.height + 1) * DLDS.Size.LabelContext.formulaCount t
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/TreeVertexBound.lean#L6)
:::

:::theorem "d-228208d7eb06b092" (lean := "DLDS.Compression.compress_vertex_bound")
Proposition 6.3 Vertices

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
