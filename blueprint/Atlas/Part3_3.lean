import Verso
import VersoManual
import VersoBlueprint
import DLDS.Compression.CompactForm.Sharing
import DLDS.Compression.ContractionScan.Sharing
import DLDS.Compression.Export.PastErasureDomain
import DLDS.Compression.SharingPaths.CompletedColours

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "A family with polynomial compressed proofs" =>

%%%
number := false
%%%

:::definition "d-031fb7585c5cec90" (lean := "DLDS.Size.SharingFamily.tree")
Definition 6.8 Sharing family

`DLDS.Size.SharingFamily.tree`

```
DLDS.Size.SharingFamily.tree : ℕ → DLDS.NaturalDeduction.Tree
```

Axioms: `propext`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/Export/PastErasureDomain.lean#L122)
:::

:::theorem "d-5bfd06644b5eeb61" (lean := "DLDS.Size.SharingFamily.compressed_exact_routes")
Theorem 6.9 The sharing family, end to end

`DLDS.Size.SharingFamily.compressed_exact_routes`

```
DLDS.Size.SharingFamily.compressed_exact_routes : ∀ (k : ℕ),
  have t := DLDS.Size.SharingFamily.tree k;
  have g := DLDS.Compression.compress t;
  have c := DLDS.Size.SharingFamily.graphCertificate g;
  2 ^ k ≤ t.nodeCount ∧
    DLDS.Size.graphSize g ≤ DLDS.Size.SharingPaths.sizePolynomial k ∧
      DLDS.Size.routeCount c ≤ DLDS.Size.SharingChain.sparseRouteBound k ∧
        DLDS.Flow.Valid g ∧
          (∀ pos ∈ DLDS.Flow.Positions.positions g,
              DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g c pos = true) ∧
            DLDS.hasGoal t.conclusion g = true ∧ DLDS.NaturalDeduction.Derives [] t.conclusion
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Sharing.lean#L157)
:::

:::theorem "d-7561995eda14f9ed" (lean := "DLDS.Size.SharingFamily.compressed_size_bounds")
Theorem 6.9 The sharing family, end to end

`DLDS.Size.SharingFamily.compressed_size_bounds`

```
DLDS.Size.SharingFamily.compressed_size_bounds : ∀ (k : ℕ),
  have t := DLDS.Size.SharingFamily.tree k;
  have g := DLDS.Compression.compressCompact t;
  have p :=
    { graph := g, productionList := DLDS.Flow.productions g,
      certificate := DLDS.Size.SharingFamily.graphCertificate g };
  DLDS.Size.graphCertificateBits g p.certificate ≤ DLDS.Size.SharingFamily.graphCertificateBound k ∧
    DLDS.Flow.Valid g ∧
      (∀ pos ∈ DLDS.Flow.Positions.positions g,
          DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions g)) g p.certificate pos =
            true) ∧
        (∃ v ∈ g.NODES, Graph.neighborhood.outgoing v g = [] ∧ v.FORMULA = t.conclusion) ∧
          DLDS.Flow.verifyGoal t.conclusion (DLDS.Encoding.encode p) = true ∧
            (DLDS.Flow.verifyRun t.conclusion (DLDS.Encoding.encode p)).2 ≤
              DLDS.Flow.receiverBudget
                (1 + DLDS.Size.SharingFamily.graphCertificateBound k +
                    DLDS.Size.productionBitBound (DLDS.Size.SharingFamily.graphCertificateBound k) +
                  DLDS.Size.SharingFamily.graphCertificateBound k)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/CompactForm/Sharing.lean#L42)
:::

:::theorem "d-a79f3c31b52d2fc3" (lean := "DLDS.Size.SharingFamily.compressed_bit_polynomial")
Theorem 6.9 The sharing family, end to end

`DLDS.Size.SharingFamily.compressed_bit_polynomial`

```
DLDS.Size.SharingFamily.compressed_bit_polynomial : ∀ (k : ℕ),
  DLDS.Size.SharingFamily.graphCertificateBound k ≤ 14523254352553062495867 * (k + 1) ^ 21
```

Axioms: `propext`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/CompactForm/Sharing.lean#L73)
:::

:::theorem "d-81721dbe45a278a7" (lean := "DLDS.Size.SharingFamily.compressed_output")
Section 6.4

`DLDS.Size.SharingFamily.compressed_output`

```
DLDS.Size.SharingFamily.compressed_output : ∀ (k : ℕ),
  DLDS.Compression.compress (DLDS.Size.SharingFamily.tree k) = (DLDS.Compression.Output.execute k).state.graph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Sharing.lean#L133)
:::

:::theorem "d-954e0028b326e084" (lean := "DLDS.Size.SharingFamily.completed_sparse_words")
Section 6.4

`DLDS.Size.SharingFamily.completed_sparse_words`

```
DLDS.Size.SharingFamily.completed_sparse_words : ∀ (k : ℕ),
  DLDS.Size.GraphSymbolSize.SparseWords (DLDS.Compression.Output.execute k).state.graph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/SharingPaths/CompletedColours.lean#L160)
:::
