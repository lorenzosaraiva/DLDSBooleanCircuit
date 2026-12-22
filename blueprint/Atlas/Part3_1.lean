import Verso
import VersoManual
import VersoBlueprint
import DLDS.Compression.CompactForm.Sharing
import DLDS.Compression.ContractionScan.Certificate
import DLDS.Compression.ContractionScan.Geometry
import DLDS.Compression.ContractionScan.Sharing
import DLDS.Compression.Export.PastErasureDomain
import DLDS.Flow.ColourClasses.CanonicalRewrite
import DLDS.NaturalDeduction.Ordinary.RootedSupport
import DLDS.NonHamiltonicity.PositionalProof.OrderWidth

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "The size of compressed proofs · 2" =>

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

:::theorem "d-d29570cf9fa1a0f7" (lean := "DLDS.Size.DagProof.of_package")
Theorem 6.10 An accepted package yields a dag-like proof

`DLDS.Size.DagProof.of_package`

```
 @DLDS.Size.DagProof.of_package : ∀ {goal : Formula} {pkg : Package},
  DLDS.Flow.verifyGoal goal (DLDS.Encoding.encode pkg) = true →
    ∃ rows root,
      DLDS.Size.OrdinaryDeduction.RootedAt goal rows root ∧
        (DLDS.Size.OrdinaryDeduction.cone rows root).card ≤
          1 + DLDS.Size.routeCount pkg.certificate * (5 + 5 * DLDS.Size.routeCount pkg.certificate)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NaturalDeduction/Ordinary/RootedSupport.lean#L198)
:::

:::theorem "d-5e80db7d3a164d31" (lean := "DLDS.Size.DagProof.route_lower_bound")
Theorem 6.10 An accepted package yields a dag-like proof

`DLDS.Size.DagProof.route_lower_bound`

```
 @DLDS.Size.DagProof.route_lower_bound : ∀ {g : Formula} {p : Package} {L : ℕ},
  DLDS.Size.OrdinaryDeduction.RootedLowerBound g L →
    DLDS.Size.Witness.verifyGoal g (DLDS.Encoding.encode p) = true ∨
        DLDS.Flow.verifyGoal g (DLDS.Encoding.encode p) = true →
      L ≤ 11 * (DLDS.Size.routeCount p.certificate + 1) ^ 2
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NaturalDeduction/Ordinary/RootedSupport.lean#L226)
:::

:::theorem "d-5a22f9a757574d7d" (lean := "DLDS.Compression.compress_rooted_deduction")
Theorem 6.10 An accepted package yields a dag-like proof

`DLDS.Compression.compress_rooted_deduction`

```
DLDS.Compression.compress_rooted_deduction : ∀ (t : DLDS.NaturalDeduction.Tree),
  t.wellFormedB = true →
    t.dependencies = [] →
      have r := DLDS.Size.routeCount (DLDS.Size.SharingFamily.graphCertificate (DLDS.Compression.compress t));
      ∃ rows root,
        DLDS.Size.OrdinaryDeduction.RootedAt t.conclusion rows root ∧
          (DLDS.Size.OrdinaryDeduction.cone rows root).card ≤ 1 + r * (5 + 5 * r)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Certificate.lean#L125)
:::

:::theorem "d-214ad77780906e8a" (lean := "DLDS.NonHamiltonicity.path_order_width")
Theorem 6.11 Path orderings and width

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
