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

:::definition "Definition 6.4. Context width" (lean := "DLDS.Size.contextWidth")
*Definition 6.4. Context width*

The _context width_ $`C(t)` of a proof tree $`t` is the largest number of distinct contexts among the occurrences of one formula at one level of $`t`.

`DLDS.Size.contextWidth`

```
DLDS.Size.contextWidth : DLDS.NaturalDeduction.Tree → ℕ
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Certificate/ContextCertificate/TreeContexts.lean#L10)

:::

:::theorem "Theorem 6.5. Labels are contexts of the input" (lean := "DLDS.Compression.compress_edge_context, DLDS.Compression.compress_labels_bound")
*Theorem 6.5. Labels are contexts of the input*

Let $`t` be any proof tree. Every nonempty dependency label of a deduction edge of the compressed graph is the context of an occurrence of $`t` with the formula and the level of the source of the edge. Consequently, at most $`C(t)+1` distinct labels leave any vertex.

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

`DLDS.Compression.compress_labels_bound`

```
DLDS.Compression.compress_labels_bound : ∀ (t : DLDS.NaturalDeduction.Tree) (v : Vertex),
  (DLDS.Size.LabelContext.labelsAt (DLDS.Compression.compress t) v).card ≤ DLDS.Size.contextWidth t + 1
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Geometry.lean#L57)

:::
