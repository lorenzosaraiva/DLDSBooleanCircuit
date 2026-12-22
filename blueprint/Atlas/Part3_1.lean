import Verso
import VersoManual
import VersoBlueprint
import DLDS.Compression.ContractionScan.Geometry
import DLDS.Flow.Certificate.ContextCertificate.TreeContexts

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Context width" =>

%%%
number := false
%%%

:::definition "d-7e58f43881cb4a7f" (lean := "DLDS.Size.contextWidth")
Definition 6.4 Context width

`DLDS.Size.contextWidth`

```
DLDS.Size.contextWidth : DLDS.NaturalDeduction.Tree → ℕ
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Certificate/ContextCertificate/TreeContexts.lean#L10)
:::

:::theorem "d-efcc07ab0ec242f1" (lean := "DLDS.Compression.compress_edge_context")
Theorem 6.5 Labels are contexts of the input

`DLDS.Compression.compress_edge_context`

```
DLDS.Compression.compress_edge_context : ∀ (t : DLDS.NaturalDeduction.Tree),
  ∀ e ∈ (DLDS.Compression.compress t).EDGES,
    e.DEPENDENCY = [] ∨
      ∃ p,
        DLDS.Size.CrossCertificate.depth t p = e.START.LEVEL ∧
          (DLDS.Flow.ProductionFlow.treeSpec t).formula p = e.START.FORMULA ∧
            DLDS.Flow.normalizeDep (DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.subtree t p).dependencies =
              e.DEPENDENCY
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Geometry.lean#L45)
:::

:::theorem "d-8e8aaab8f403974b" (lean := "DLDS.Compression.compress_labels_bound")
Theorem 6.5 Labels are contexts of the input

`DLDS.Compression.compress_labels_bound`

```
DLDS.Compression.compress_labels_bound : ∀ (t : DLDS.NaturalDeduction.Tree) (v : Vertex),
  (DLDS.Size.LabelContext.labelsAt (DLDS.Compression.compress t) v).card ≤ DLDS.Size.contextWidth t + 1
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Geometry.lean#L57)
:::
