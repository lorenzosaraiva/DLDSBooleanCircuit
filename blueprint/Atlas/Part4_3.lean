import Verso
import VersoManual
import VersoBlueprint
import DLDS.NonHamiltonicity.CoveringProof.Clique
import DLDS.NonHamiltonicity.CoveringProof.Equivalence
import DLDS.NonHamiltonicity.CoveringProof.GraphCertificates
import DLDS.NonHamiltonicity.CoveringProof.ShortTrees
import DLDS.NonHamiltonicity.SchemaWitness.Counting
import DLDS.NonHamiltonicity.SchemaWitness.FullTreeBounds
import DLDS.NonHamiltonicity.SchemaWitness.GraphCertificates

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "The size of witnesses" =>

%%%
number := false
%%%

:::theorem "d-a53956905ca07636" (lean := "DLDS.NonHamiltonicity.schema_tree_flow_witness")
Theorem 7.6 The generated witness

`DLDS.NonHamiltonicity.schema_tree_flow_witness`

```
DLDS.NonHamiltonicity.schema_tree_flow_witness : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph),
  ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle g →
    have t := DLDS.NonHamiltonicity.schemaTree (DLDS.NonHamiltonicity.adjacency g) g.n;
    have d := DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph t;
    have r := (DLDS.Compression.HorizontalCompressionInput.encodeNDTreeAt t 0 1).root;
    DLDS.Flow.Valid d ∧
      DLDS.Compression.HorizontalCompressionInput.UniqueRootAt d r ∧
        r.FORMULA = DLDS.NonHamiltonicity.schemaFormula g ∧
          t.height ≤ (g.n + 3) ^ 2 + 4 + (3 * g.n ^ 3 + 3 * g.n) ∧
            (DLDS.Compression.CoherentQuotient.vocabulary t).card ≤ 7 * (g.n + 2) ^ 4 + (3 * g.n ^ 3 + 3 * g.n)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/SchemaWitness/GraphCertificates.lean#L34)
:::

:::theorem "d-4b8e381ed6756a4e" (lean := "DLDS.NonHamiltonicity.schema_order_nodes")
Theorem 7.6 The generated witness

`DLDS.NonHamiltonicity.schema_order_nodes`

```
DLDS.NonHamiltonicity.schema_order_nodes : ∀ (edge : ℕ → ℕ → Bool) (n : ℕ) (vs : List ℕ),
  vs.Nodup →
    (∀ v ∈ vs, v ∈ DLDS.NonHamiltonicity.GraphProof.vertices n) →
      vs.length < n →
        have t := DLDS.NonHamiltonicity.schemaTree edge n;
        (DLDS.NonHamiltonicity.pathOrders edge vs).card ≤ t.nodeCount ∧
          (DLDS.NonHamiltonicity.pathOrders edge vs).card ≤
            (DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph t).NODES.length
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/SchemaWitness/Counting.lean#L51)
:::

:::theorem "d-d3b7b432b7225eb5" (lean := "DLDS.NonHamiltonicity.schema_node_upper")
Theorem 7.6 The generated witness

`DLDS.NonHamiltonicity.schema_node_upper`

```
DLDS.NonHamiltonicity.schema_node_upper : ∀ (edge : ℕ → ℕ → Bool) (n : ℕ),
  have t := DLDS.NonHamiltonicity.schemaTree edge n;
  have bound := 2 ^ ((n + 3) ^ 2 + 5) + 3 * n ^ 3 + 3 * n;
  t.nodeCount ≤ bound ∧ (DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph t).NODES.length ≤ bound
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/SchemaWitness/Counting.lean#L68)
:::

:::theorem "d-61e61760438793c6" (lean := "DLDS.NonHamiltonicity.schema_clique_factorial_nodes")
Corollary 7.7

`DLDS.NonHamiltonicity.schema_clique_factorial_nodes`

```
DLDS.NonHamiltonicity.schema_clique_factorial_nodes : ∀ (k : ℕ),
  have t := DLDS.NonHamiltonicity.schemaTree (DLDS.NonHamiltonicity.GraphProof.CliqueIsolate.adjacent (k + 1)) (k + 1);
  k.factorial ≤ t.nodeCount ∧ k.factorial ≤ (DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph t).NODES.length
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/SchemaWitness/Counting.lean#L60)
:::

:::theorem "d-dd4fd41cd3169871" (lean := "DLDS.NonHamiltonicity.schema_empty_nodes")
Theorem 7.8 Polynomial witnesses on two families

`DLDS.NonHamiltonicity.schema_empty_nodes`

```
DLDS.NonHamiltonicity.schema_empty_nodes : ∀ (n : ℕ),
  (DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph
          (DLDS.NonHamiltonicity.schemaTree (fun x x_1 => false) n)).NODES.length ≤
    3 * n ^ 3 + 8 * n ^ 2 + 13 * n + 6
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/SchemaWitness/Counting.lean#L90)
:::

:::theorem "d-742b0b549e321e9c" (lean := "DLDS.NonHamiltonicity.schema_path_nodes")
Theorem 7.8 Polynomial witnesses on two families

`DLDS.NonHamiltonicity.schema_path_nodes`

```
DLDS.NonHamiltonicity.schema_path_nodes : ∀ (n : ℕ),
  (DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph
          (DLDS.NonHamiltonicity.schemaTree DLDS.NonHamiltonicity.GraphProof.PathGraph.adjacent n)).NODES.length ≤
    32 * (n + 1) ^ 4 + 3 * n ^ 3 + 3 * n
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/SchemaWitness/Counting.lean#L108)
:::

:::theorem "d-d21a868a52147a30" (lean := "DLDS.NonHamiltonicity.schema_empty_certificate")
Theorem 7.8 Polynomial witnesses on two families

`DLDS.NonHamiltonicity.schema_empty_certificate`

```
DLDS.NonHamiltonicity.schema_empty_certificate : ∀ (n : ℕ),
  3 ≤ n →
    have t := DLDS.NonHamiltonicity.schemaTree (fun x x_1 => false) n;
    have d := DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph t;
    have k := DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions d);
    have c := DLDS.Flow.Certificate.generateFor k d;
    have M := 3 * n ^ 3 + 8 * n ^ 2 + 13 * n + 6;
    DLDS.Flow.Valid d ∧
      (∀ i ∈ DLDS.Flow.Positions.positions d, DLDS.Flow.Positions.check k d c i = true) ∧
        (List.map (fun row => row.2.length) c.rows).sum ≤ 7 * M ∧
          List.length (DLDS.Encoding.BitCost.certificate.encode c) ≤
            DLDS.NonHamiltonicity.fullTreeCertificateBound M (DLDS.NonHamiltonicity.schemaVertexWeightBound n)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/SchemaWitness/FullTreeBounds.lean#L268)
:::

:::theorem "d-1760bfde5fcbd685" (lean := "DLDS.NonHamiltonicity.schema_path_certificate")
Theorem 7.8 Polynomial witnesses on two families

`DLDS.NonHamiltonicity.schema_path_certificate`

```
DLDS.NonHamiltonicity.schema_path_certificate : ∀ (n : ℕ),
  3 ≤ n →
    have t := DLDS.NonHamiltonicity.schemaTree DLDS.NonHamiltonicity.GraphProof.PathGraph.adjacent n;
    have d := DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph t;
    have k := DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions d);
    have c := DLDS.Flow.Certificate.generateFor k d;
    have M := 32 * (n + 1) ^ 4 + 3 * n ^ 3 + 3 * n;
    DLDS.Flow.Valid d ∧
      (∀ i ∈ DLDS.Flow.Positions.positions d, DLDS.Flow.Positions.check k d c i = true) ∧
        (List.map (fun row => row.2.length) c.rows).sum ≤ 7 * M ∧
          List.length (DLDS.Encoding.BitCost.certificate.encode c) ≤
            DLDS.NonHamiltonicity.fullTreeCertificateBound M (DLDS.NonHamiltonicity.schemaVertexWeightBound n)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/SchemaWitness/FullTreeBounds.lean#L282)
:::

:::theorem "d-037142463ba3dd6c" (lean := "DLDS.NonHamiltonicity.Covering.derivable_iff")
Section 7.4

`DLDS.NonHamiltonicity.Covering.derivable_iff`

```
DLDS.NonHamiltonicity.Covering.derivable_iff : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph),
  DLDS.NaturalDeduction.Derives [] (DLDS.NonHamiltonicity.Covering.graphGoal g) ↔
    ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle g
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/CoveringProof/Equivalence.lean#L41)
:::

:::theorem "d-743b022cce317a5c" (lean := "DLDS.NonHamiltonicity.Covering.valid_root")
Section 7.4

`DLDS.NonHamiltonicity.Covering.valid_root`

```
DLDS.NonHamiltonicity.Covering.valid_root : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph),
  ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle g ↔
    ∃ d r,
      DLDS.Flow.Valid d ∧
        DLDS.Compression.HorizontalCompressionInput.RootAt d r ∧ r.FORMULA = DLDS.NonHamiltonicity.Covering.graphGoal g
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/SchemaWitness/GraphCertificates.lean#L67)
:::

:::theorem "d-59bc9a54bd971904" (lean := "DLDS.NonHamiltonicity.Covering.isolated_proof")
Theorem 7.9 Short proofs for a vertex of degree at most one

`DLDS.NonHamiltonicity.Covering.isolated_proof`

```
DLDS.NonHamiltonicity.Covering.isolated_proof : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph)
  (w : ℕ),
  DLDS.NonHamiltonicity.GraphProof.PathGraph.Within g.n w →
    (∀ (v : ℕ), DLDS.NonHamiltonicity.GraphProof.PathGraph.Within g.n v → ¬g.edge w v) →
      have t := DLDS.NonHamiltonicity.Covering.isolatedTree (DLDS.NonHamiltonicity.adjacency g) g.n w;
      DLDS.NonHamiltonicity.Covering.ClosedProof t (DLDS.NonHamiltonicity.Covering.graphGoal g) ∧
        t.nodeCount ≤ 3 * g.n ^ 3 + 9 * g.n ^ 2 + 9 * g.n + 3
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/CoveringProof/ShortTrees.lean#L129)
:::

:::theorem "d-0958abffb57d215c" (lean := "DLDS.NonHamiltonicity.Covering.leaf_proof")
Theorem 7.9 Short proofs for a vertex of degree at most one

`DLDS.NonHamiltonicity.Covering.leaf_proof`

```
DLDS.NonHamiltonicity.Covering.leaf_proof : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) (w u : ℕ),
  DLDS.NonHamiltonicity.GraphProof.PathGraph.Within g.n w →
    DLDS.NonHamiltonicity.GraphProof.PathGraph.Within g.n u →
      g.edge w u →
        (∀ (v : ℕ), DLDS.NonHamiltonicity.GraphProof.PathGraph.Within g.n v → g.edge w v → v = u) →
          have t := DLDS.NonHamiltonicity.Covering.leafTree (DLDS.NonHamiltonicity.adjacency g) g.n w u;
          DLDS.NonHamiltonicity.Covering.ClosedProof t (DLDS.NonHamiltonicity.Covering.graphGoal g) ∧
            t.nodeCount ≤ 12 * g.n ^ 3 + 5 * g.n ^ 2 + 9 * g.n + 3
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/CoveringProof/ShortTrees.lean#L140)
:::

:::theorem "d-2ab18420038a6d01" (lean := "DLDS.NonHamiltonicity.Covering.isolated_certificate")
Theorem 7.9 Short proofs for a vertex of degree at most one

`DLDS.NonHamiltonicity.Covering.isolated_certificate`

```
DLDS.NonHamiltonicity.Covering.isolated_certificate : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph)
  (w : ℕ),
  DLDS.NonHamiltonicity.GraphProof.PathGraph.Within g.n w →
    (∀ (v : ℕ), DLDS.NonHamiltonicity.GraphProof.PathGraph.Within g.n v → ¬g.edge w v) →
      have n := g.n;
      have f := DLDS.NonHamiltonicity.Covering.graphGoal g;
      have t := DLDS.NonHamiltonicity.Covering.isolatedTree (DLDS.NonHamiltonicity.adjacency g) n w;
      have M := 3 * n ^ 3 + 9 * n ^ 2 + 9 * n + 3;
      have F := (2 * n + 7) * (18 * n ^ 3 + 4 * n ^ 2 + 10 * n + 1) + n * (n * (2 * n + 11) + n + 10);
      have d := DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph t;
      have r := (DLDS.Compression.HorizontalCompressionInput.encodeNDTreeAt t 0 1).root;
      have k := DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions d);
      have c := DLDS.Flow.Certificate.generateFor k d;
      DLDS.Flow.Valid d ∧
        DLDS.Compression.HorizontalCompressionInput.UniqueRootAt d r ∧
          r.FORMULA = f ∧
            d.NODES.length ≤ M ∧
              (∀ pos ∈ DLDS.Flow.Positions.positions d, DLDS.Flow.Positions.check k d c pos = true) ∧
                (List.map (fun row => row.2.length) c.rows).sum ≤ 7 * M ∧
                  List.length (DLDS.Encoding.BitCost.certificate.encode c) ≤
                    DLDS.NonHamiltonicity.fullTreeCertificateBound M F
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/CoveringProof/GraphCertificates.lean#L13)
:::

:::theorem "d-a7e84ade5aee7944" (lean := "DLDS.NonHamiltonicity.Covering.leaf_certificate")
Theorem 7.9 Short proofs for a vertex of degree at most one

`DLDS.NonHamiltonicity.Covering.leaf_certificate`

```
DLDS.NonHamiltonicity.Covering.leaf_certificate : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph)
  (w u : ℕ),
  DLDS.NonHamiltonicity.GraphProof.PathGraph.Within g.n w →
    DLDS.NonHamiltonicity.GraphProof.PathGraph.Within g.n u →
      g.edge w u →
        (∀ (v : ℕ), DLDS.NonHamiltonicity.GraphProof.PathGraph.Within g.n v → g.edge w v → v = u) →
          have n := g.n;
          have f := DLDS.NonHamiltonicity.Covering.graphGoal g;
          have t := DLDS.NonHamiltonicity.Covering.leafTree (DLDS.NonHamiltonicity.adjacency g) n w u;
          have M := 12 * n ^ 3 + 5 * n ^ 2 + 9 * n + 3;
          have F := (2 * n + 7) * (18 * n ^ 3 + 4 * n ^ 2 + 10 * n + 1) + n * (n * (2 * n + 11) + n + 10);
          have d := DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph t;
          have r := (DLDS.Compression.HorizontalCompressionInput.encodeNDTreeAt t 0 1).root;
          have k := DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions d);
          have c := DLDS.Flow.Certificate.generateFor k d;
          DLDS.Flow.Valid d ∧
            DLDS.Compression.HorizontalCompressionInput.UniqueRootAt d r ∧
              r.FORMULA = f ∧
                d.NODES.length ≤ M ∧
                  (∀ pos ∈ DLDS.Flow.Positions.positions d, DLDS.Flow.Positions.check k d c pos = true) ∧
                    (List.map (fun row => row.2.length) c.rows).sum ≤ 7 * M ∧
                      List.length (DLDS.Encoding.BitCost.certificate.encode c) ≤
                        DLDS.NonHamiltonicity.fullTreeCertificateBound M F
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/CoveringProof/GraphCertificates.lean#L42)
:::

:::theorem "d-5ba580948a5da755" (lean := "DLDS.NonHamiltonicity.Covering.clique_witness_gap")
Corollary 7.10

`DLDS.NonHamiltonicity.Covering.clique_witness_gap`

```
DLDS.NonHamiltonicity.Covering.clique_witness_gap : ∀ (k : ℕ),
  have n := k + 1;
  have edge := DLDS.NonHamiltonicity.GraphProof.CliqueIsolate.adjacent n;
  have f := DLDS.NonHamiltonicity.Covering.goal edge n;
  have large := DLDS.NonHamiltonicity.Covering.naiveTree edge n;
  have short := DLDS.NonHamiltonicity.Covering.isolatedTree edge n n;
  DLDS.NonHamiltonicity.Covering.ClosedProof large f ∧
    k.factorial ≤ large.nodeCount ∧
      DLDS.NonHamiltonicity.Covering.ClosedProof short f ∧ short.nodeCount ≤ 3 * n ^ 3 + 9 * n ^ 2 + 9 * n + 3
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/CoveringProof/Clique.lean#L91)
:::
