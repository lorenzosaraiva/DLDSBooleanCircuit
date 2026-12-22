import Verso
import VersoManual
import VersoBlueprint
import DLDS.Compression.ContractionScan.Geometry
import DLDS.Flow.ColourClasses.CanonicalRewrite
import DLDS.Size.SharingFamily.PathMultiplicity

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "An upper bound for the graph" =>

%%%
number := false
%%%

:::definition "Definition 6.6. Identifying redundant colors" (lean := "DLDS.Size.rewriteColours")
*Definition 6.6. Identifying redundant colors*

The _rewritten graph_ is obtained from the compressed graph by identifying, at each vertex, the colors of the outgoing edges that have the same target and the same dependency label, and renaming the colors in the ancestor paths accordingly.

`DLDS.Size.rewriteColours`

```
DLDS.Size.rewriteColours : Graph → Graph
```

Axioms: `propext`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/ColourClasses/CanonicalRewrite.lean#L21)

:::

:::theorem "Theorem 6.7. Size of the rewritten graph" (lean := "DLDS.Compression.compress_rewritten_size")
*Theorem 6.7. Size of the rewritten graph*

Let $`t` be a proof tree with $`N` distinct formulas, height $`H` and context width $`C`. Suppose that the compressed graph has at most $`(H+1)N` vertices, that every one of its deduction edges starts at a listed vertex, that the outgoing edges of each vertex have at most $`N` distinct targets, that the ancestor edges of the rewritten graph join listed vertices and carry paths of length at most $`H`, and that the rewritten graph has path multiplicity at most $`\mu`. Then the size of the rewritten graph is at most $$`B \;+\; B\,N\,(C+1)\,(N+4) \;+\; B^{2}\,\mu\,(H+2), \qquad B=(H+1)\,N.`

`DLDS.Compression.compress_rewritten_size`

```
DLDS.Compression.compress_rewritten_size : ∀ (t : DLDS.NaturalDeduction.Tree) (multiplicity : ℕ),
  (DLDS.Compression.compress t).NODES.length ≤ (t.height + 1) * DLDS.Size.LabelContext.formulaCount t →
    (∀ e ∈ (DLDS.Compression.compress t).EDGES, e.START ∈ (DLDS.Compression.compress t).NODES) →
      (∀ v ∈ (DLDS.Compression.compress t).NODES,
          (DLDS.Size.LabelContext.targetsAt (DLDS.Compression.compress t) v).card ≤
            DLDS.Size.LabelContext.formulaCount t) →
        (∀ a ∈ (DLDS.Size.rewriteColours (DLDS.Compression.compress t)).PATHS,
            a.START ∈ (DLDS.Size.rewriteColours (DLDS.Compression.compress t)).NODES ∧
              a.END ∈ (DLDS.Size.rewriteColours (DLDS.Compression.compress t)).NODES) →
          DLDS.Size.GraphSymbolSize.wmax (DLDS.Size.rewriteColours (DLDS.Compression.compress t)) ≤ t.height →
            DLDS.Size.ColouredGraphSize.PathMultiplicity (DLDS.Size.rewriteColours (DLDS.Compression.compress t))
                multiplicity →
              DLDS.Size.graphSize (DLDS.Size.rewriteColours (DLDS.Compression.compress t)) ≤
                DLDS.Size.LabelContext.sizePolynomial (DLDS.Size.LabelContext.formulaCount t) t.height
                  (DLDS.Size.contextWidth t) multiplicity
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Geometry.lean#L180)

:::

:::theorem "Section 6.3, path multiplicity" (lean := "DLDS.Size.SharingFamily.compressed_path_multiplicity")
*Section 6.3, path multiplicity*

The path multiplicity of the compressed graph of the sharing family is bounded by a polynomial in $`k`, for every $`k`.

`DLDS.Size.SharingFamily.compressed_path_multiplicity`

```
DLDS.Size.SharingFamily.compressed_path_multiplicity : ∀ (k : ℕ),
  DLDS.Size.ColouredGraphSize.PathMultiplicity (DLDS.Compression.compress (DLDS.Size.SharingFamily.tree k))
    (((3 * k + 2) * (4 * k + 2)) ^ 2 * (3 * k + 2) ^ 2)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Size/SharingFamily/PathMultiplicity.lean#L14)

:::
