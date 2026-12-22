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

:::definition "d-31aa1219f93d3235" (lean := "DLDS.Size.rewriteColours")
Definition 6.6 Identifying redundant colors

`DLDS.Size.rewriteColours`

```
DLDS.Size.rewriteColours : Graph → Graph
```

Axioms: `propext`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/ColourClasses/CanonicalRewrite.lean#L21)
:::

:::theorem "d-7d73be3449be8cce" (lean := "DLDS.Compression.compress_rewritten_size")
Theorem 6.7 Size of the rewritten graph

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

:::theorem "d-5c5c39a064ebd267" (lean := "DLDS.Size.SharingFamily.compressed_path_multiplicity")
Section 6.3, path multiplicity

`DLDS.Size.SharingFamily.compressed_path_multiplicity`

```
DLDS.Size.SharingFamily.compressed_path_multiplicity : ∀ (k : ℕ),
  DLDS.Size.ColouredGraphSize.PathMultiplicity (DLDS.Compression.compress (DLDS.Size.SharingFamily.tree k))
    (((3 * k + 2) * (4 * k + 2)) ^ 2 * (3 * k + 2) ^ 2)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Size/SharingFamily/PathMultiplicity.lean#L14)
:::
