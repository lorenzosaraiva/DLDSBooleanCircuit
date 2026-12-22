import Verso
import VersoManual
import VersoBlueprint
import DLDS.NonHamiltonicity.CoveringProof.Equivalence
import DLDS.NonHamiltonicity.GraphFormula.Derivability
import DLDS.NonHamiltonicity.GraphFormula.Size
import DLDS.NonHamiltonicity.PositionalProof.Dimensions
import DLDS.NonHamiltonicity.PositionalProof.MissingClosure
import DLDS.NonHamiltonicity.SchemaWitness.Counting
import DLDS.NonHamiltonicity.SchemaWitness.GraphCertificates

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Non-Hamiltonicity · 1" =>

:::definition "d-004b669120f99f84" (lean := "DLDS.NonHamiltonicity.schemaFormula")
Definition 7.1 Formula of a graph

`DLDS.NonHamiltonicity.schemaFormula`

```
DLDS.NonHamiltonicity.schemaFormula : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph → Formula
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/GraphFormula/Derivability.lean#L11)
:::

:::theorem "d-2e3f7c0147d31919" (lean := "DLDS.NonHamiltonicity.schema_formula_nodes")
Theorem 7.2 Size of the formula

`DLDS.NonHamiltonicity.schema_formula_nodes`

```
DLDS.NonHamiltonicity.schema_formula_nodes : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph),
  DLDS.Encoding.BitCost.formulaNodes (DLDS.NonHamiltonicity.schemaFormula g) ≤ 18 * g.n ^ 3 + 4 * g.n ^ 2 + 10 * g.n + 1
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/GraphFormula/Size.lean#L78)
:::

:::theorem "d-9f9800cbd8079328" (lean := "DLDS.NonHamiltonicity.schema_context_length")
Theorem 7.2 Size of the formula

`DLDS.NonHamiltonicity.schema_context_length`

```
DLDS.NonHamiltonicity.schema_context_length : ∀ (edge : ℕ → ℕ → Bool) (n : ℕ),
  (DLDS.NonHamiltonicity.schemaContext edge n).length ≤ 3 * n ^ 3 + 3 * n
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/GraphFormula/Size.lean#L58)
:::

:::theorem "d-8ee5c629c189619b" (lean := "DLDS.NonHamiltonicity.generated_proof_iff")
Theorem 7.3 The generator is correct

`DLDS.NonHamiltonicity.generated_proof_iff`

```
DLDS.NonHamiltonicity.generated_proof_iff : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph)
  [inst : DecidableRel g.edge],
  have b := DLDS.NonHamiltonicity.body (DLDS.NonHamiltonicity.adjacency g) g.n;
  have goal :=
    DLDS.NonHamiltonicity.HamiltonianContext.Positional.chain b.dependencies
      (DLDS.NonHamiltonicity.HamiltonianContext.Positional.q
        DLDS.NonHamiltonicity.HamiltonianContext.Positional.canonicalNames);
  (∃ t,
      DLDS.NonHamiltonicity.generate? (DLDS.NonHamiltonicity.adjacency g) g.n = some t ∧
        t.wellFormedB = true ∧
          t.dependencies = [] ∧
            t.conclusion = goal ∧
              DLDS.NonHamiltonicity.HamiltonianContext.Positional.graphCheckB (DLDS.NonHamiltonicity.dataOf g) = true ∧
                DLDS.NonHamiltonicity.HamiltonianContext.Positional.contextCheckB (DLDS.NonHamiltonicity.dataOf g)
                      b.dependencies (DLDS.NonHamiltonicity.contextWitnesses (DLDS.NonHamiltonicity.adjacency g) g.n) =
                    true ∧
                  DLDS.NaturalDeduction.Derives [] goal ∧
                    DLDS.NaturalDeduction.Derives []
                      (DLDS.NonHamiltonicity.HamiltonianContext.Positional.chain
                        (DLDS.NonHamiltonicity.schemaContext (DLDS.NonHamiltonicity.adjacency g) g.n)
                        (DLDS.NonHamiltonicity.HamiltonianContext.Positional.q
                          DLDS.NonHamiltonicity.HamiltonianContext.Positional.canonicalNames))) ↔
    ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle g
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/PositionalProof/MissingClosure.lean#L73)
:::

:::theorem "d-1c1f906e70914abb" (lean := "DLDS.NonHamiltonicity.dimensions")
Theorem 7.4 Dimensions of the generated proof

`DLDS.NonHamiltonicity.dimensions`

```
DLDS.NonHamiltonicity.dimensions : ∀ (edge : ℕ → ℕ → Bool) (n : ℕ),
  (DLDS.Compression.CoherentQuotient.vocabulary (DLDS.NonHamiltonicity.tree edge n)).card ≤ 14 * (n + 2) ^ 4 ∧
    (DLDS.NonHamiltonicity.tree edge n).height ≤ 7 * (n + 2) ^ 4 + (n + 3) ^ 2 + 4
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/PositionalProof/Dimensions.lean#L99)
:::

:::theorem "d-037142463ba3dd6c" (lean := "DLDS.NonHamiltonicity.Covering.derivable_iff")
Section 7.4 The size of witnesses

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
Section 7.4 The size of witnesses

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

:::theorem "d-83fc056a88b00c63" (lean := "DLDS.NonHamiltonicity.schema_derivable_iff")
Theorem 7.5 Non-Hamiltonicity as validity

`DLDS.NonHamiltonicity.schema_derivable_iff`

```
DLDS.NonHamiltonicity.schema_derivable_iff : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph),
  DLDS.NaturalDeduction.Derives [] (DLDS.NonHamiltonicity.schemaFormula g) ↔
    ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle g
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/GraphFormula/Derivability.lean#L47)
:::

:::theorem "d-108e9e28e8984502" (lean := "DLDS.NonHamiltonicity.valid_root")
Theorem 7.5 Non-Hamiltonicity as validity

`DLDS.NonHamiltonicity.valid_root`

```
DLDS.NonHamiltonicity.valid_root : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph),
  ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle g ↔
    ∃ d r,
      DLDS.Flow.Valid d ∧
        DLDS.Compression.HorizontalCompressionInput.RootAt d r ∧ r.FORMULA = DLDS.NonHamiltonicity.schemaFormula g
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/SchemaWitness/GraphCertificates.lean#L63)
:::

:::theorem "d-80cbc5a8a7d4715b" (lean := "DLDS.NonHamiltonicity.no_cycle_iff_checks")
Theorem 7.5 Non-Hamiltonicity as validity

`DLDS.NonHamiltonicity.no_cycle_iff_checks`

```
DLDS.NonHamiltonicity.no_cycle_iff_checks : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph),
  ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle g ↔
    ∃ d r c,
      DLDS.Compression.HorizontalCompressionInput.RootAt d r ∧
        r.FORMULA = DLDS.NonHamiltonicity.schemaFormula g ∧
          ∀ i ∈ DLDS.Flow.Positions.positions d,
            DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel (DLDS.Flow.productions d)) d c i = true
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/SchemaWitness/GraphCertificates.lean#L51)
:::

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
