import Verso
import VersoManual
import VersoBlueprint
import DLDS.Compression.CompactForm.Bits
import DLDS.Compression.ContractionScan.Geometry
import DLDS.Compression.ContractionScan.Separation
import DLDS.Compression.ContractionScan.Sharing
import DLDS.Compression.SharingPaths.CompletedColours
import DLDS.Compression.TreeVertexBound
import DLDS.Flow.Certificate.ContextCertificate.TreeContexts
import DLDS.Flow.Certificate.CrossCertificate.FilterBounds
import DLDS.Size.Graph.SymbolCount
import DLDS.Size.SharingFamily.PathMultiplicity

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "The size of compressed proofs · 1" =>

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

:::theorem "d-5c5c39a064ebd267" (lean := "DLDS.Size.SharingFamily.compressed_path_multiplicity")
Section 6.3, path multiplicity An upper bound for the graph

`DLDS.Size.SharingFamily.compressed_path_multiplicity`

```
DLDS.Size.SharingFamily.compressed_path_multiplicity : ∀ (k : ℕ),
  DLDS.Size.ColouredGraphSize.PathMultiplicity (DLDS.Compression.compress (DLDS.Size.SharingFamily.tree k))
    (((3 * k + 2) * (4 * k + 2)) ^ 2 * (3 * k + 2) ^ 2)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Size/SharingFamily/PathMultiplicity.lean#L14)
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

:::definition "d-7e58f43881cb4a7f" (lean := "DLDS.Size.contextWidth")
Definition 6.4 Context width

`DLDS.Size.contextWidth`

```
DLDS.Size.contextWidth : DLDS.NaturalDeduction.Tree → ℕ
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Certificate/ContextCertificate/TreeContexts.lean#L10)
:::

:::theorem "d-81721dbe45a278a7" (lean := "DLDS.Size.SharingFamily.compressed_output")
Section 6.4 A family with polynomial compressed proofs

`DLDS.Size.SharingFamily.compressed_output`

```
DLDS.Size.SharingFamily.compressed_output : ∀ (k : ℕ),
  DLDS.Compression.compress (DLDS.Size.SharingFamily.tree k) = (DLDS.Compression.Output.execute k).state.graph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Sharing.lean#L133)
:::

:::theorem "d-954e0028b326e084" (lean := "DLDS.Size.SharingFamily.completed_sparse_words")
Section 6.4 A family with polynomial compressed proofs

`DLDS.Size.SharingFamily.completed_sparse_words`

```
DLDS.Size.SharingFamily.completed_sparse_words : ∀ (k : ℕ),
  DLDS.Size.GraphSymbolSize.SparseWords (DLDS.Compression.Output.execute k).state.graph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/SharingPaths/CompletedColours.lean#L160)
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

:::theorem "d-b6903c697f514f9d" (lean := "DLDS.Compression.compress_compact_bit_bound")
Section 6.5 Certificates and dag-like proofs

`DLDS.Compression.compress_compact_bit_bound`

```
DLDS.Compression.compress_compact_bit_bound : ∀ (t : DLDS.NaturalDeduction.Tree),
  t.wellFormedB = true →
    t.dependencies = [] →
      have d := DLDS.Compression.compressCompact t;
      have c := DLDS.Size.SharingFamily.graphCertificate d;
      DLDS.Size.graphCertificateBits d c ≤
        DLDS.Size.CompactProof.packageBits d.NODES.length d.EDGES.length d.PATHS.length (DLDS.Flow.FlowSize.wordTotal d)
          (DLDS.Size.CompactProof.largestFormula d) (DLDS.Size.routeCount c)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/CompactForm/Bits.lean#L244)
:::

:::theorem "d-1f00736ca66405ac" (lean := "DLDS.Compression.compress_compact_checker_bound")
Section 6.5 Certificates and dag-like proofs

`DLDS.Compression.compress_compact_checker_bound`

```
DLDS.Compression.compress_compact_checker_bound : ∀ (t : DLDS.NaturalDeduction.Tree),
  t.wellFormedB = true →
    t.dependencies = [] →
      have d := DLDS.Compression.compressCompact t;
      have c := DLDS.Size.SharingFamily.graphCertificate d;
      have S :=
        DLDS.Size.CompactProof.packageBits d.NODES.length d.EDGES.length d.PATHS.length (DLDS.Flow.FlowSize.wordTotal d)
          (DLDS.Size.CompactProof.largestFormula d) (DLDS.Size.routeCount c);
      (DLDS.Flow.verifyRun t.conclusion
            (DLDS.Encoding.encode { graph := d, productionList := DLDS.Flow.productions d, certificate := c })).2 ≤
        DLDS.Flow.receiverBudget (1 + S + DLDS.Size.productionBitBound S + S)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/CompactForm/Bits.lean#L298)
:::
