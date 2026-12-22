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

:::definition "Definition 6.8. Sharing family" (lean := "DLDS.Size.SharingFamily.tree")
*Definition 6.8. Sharing family*

Let $`A_0,A_1,\ldots` be atoms and $`F_i=A_i\supset(A_i\supset A_{i+1})`. Let $`u_0` be the hypothesis $`A_0`, and let $`u_{i+1}` be the derivation of $`A_{i+1}` obtained by eliminating the hypothesis $`F_i` against one copy of $`u_i` and eliminating the result against a second copy of $`u_i`. The tree $`t_k` closes $`u_k` by introducing its open assumptions $`A_0,F_0,\ldots,F_{k-1}`.

`DLDS.Size.SharingFamily.tree`

```
DLDS.Size.SharingFamily.tree : ℕ → DLDS.NaturalDeduction.Tree
```

Axioms: `propext`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/Export/PastErasureDomain.lean#L122)

:::

:::theorem "Theorem 6.9. The sharing family, end to end" (lean := "DLDS.Size.SharingFamily.compressed_exact_routes, DLDS.Size.SharingFamily.compressed_size_bounds, DLDS.Size.SharingFamily.compressed_bit_polynomial, DLDS.Size.SharingFamily.compressed_output, DLDS.Size.SharingFamily.completed_sparse_words")
*Theorem 6.9. The sharing family, end to end*

For every $`k`:

1. the input tree $`t_k` has at least $`2^{k}` nodes;
2. the size of the compressed graph of $`t_k` is at most a polynomial of degree seven in $`k`;
3. the certificate of the compressed graph has at most a polynomial of degree nine in $`k` routes;
4. the compressed graph satisfies Flow, this certificate passes every check, the conclusion of $`t_k` is at a root, and it is derivable.

*Proof idea.* The proof does not run the compressor on any instance. It establishes, by induction on the steps of the compression, an invariant on the ancestor paths of the intermediate graphs, and derives the bounds from the invariant at the end of the run.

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

`DLDS.Size.SharingFamily.compressed_bit_polynomial`

```
DLDS.Size.SharingFamily.compressed_bit_polynomial : ∀ (k : ℕ),
  DLDS.Size.SharingFamily.graphCertificateBound k ≤ 14523254352553062495867 * (k + 1) ^ 21
```

Axioms: `propext`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/CompactForm/Sharing.lean#L73)

`DLDS.Size.SharingFamily.compressed_output`

```
DLDS.Size.SharingFamily.compressed_output : ∀ (k : ℕ),
  DLDS.Compression.compress (DLDS.Size.SharingFamily.tree k) = (DLDS.Compression.Output.execute k).state.graph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Sharing.lean#L133)

`DLDS.Size.SharingFamily.completed_sparse_words`

```
DLDS.Size.SharingFamily.completed_sparse_words : ∀ (k : ℕ),
  DLDS.Size.GraphSymbolSize.SparseWords (DLDS.Compression.Output.execute k).state.graph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/SharingPaths/CompletedColours.lean#L160)

:::
