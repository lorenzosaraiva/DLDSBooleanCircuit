import Verso
import VersoManual
import VersoBlueprint
import DLDS.Compression.ContractionScan.Driver
import DLDS.Compression.ContractionScan.Independence
import DLDS.Compression.ContractionScan.Sharing
import DLDS.Instances.FiveVertices.PathAndTwoIsolates
import DLDS.NonHamiltonicity.RulesAlone.Acceptance

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Coverage · 4" =>

:::theorem "d-4233dc24c8238b92" (lean := "DLDS.Instances.PathAndTwoIsolates.no_hamiltonian_cycle")
Table 4.3

`DLDS.Instances.PathAndTwoIsolates.no_hamiltonian_cycle`

```
DLDS.Instances.PathAndTwoIsolates.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.PathAndTwoIsolates.sourceData
      DLDS.Instances.PathAndTwoIsolates.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.PathAndTwoIsolates.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.PathAndTwoIsolates.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.PathAndTwoIsolates.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.PathAndTwoIsolates.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Instances/FiveVertices/PathAndTwoIsolates.lean#L146)
:::

:::theorem "d-c5f28706a6b2c7db" (lean := "DLDS.Compression.compress_eq_compressRules_of_accepted")
Section 4.3 Compressed proofs are accepted

`DLDS.Compression.compress_eq_compressRules_of_accepted`

```
DLDS.Compression.compress_eq_compressRules_of_accepted : ∀ (t : DLDS.NaturalDeduction.Tree),
  DLDS.Compression.accepted t (DLDS.Compression.compressRules t) = true →
    DLDS.Compression.compress t = DLDS.Compression.compressRules t
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Driver.lean#L95)
:::

:::theorem "d-927ce74ac6b4dd7f" (lean := "DLDS.Size.SharingFamily.compress_eq_compressRules")
Section 4.3 Compressed proofs are accepted

`DLDS.Size.SharingFamily.compress_eq_compressRules`

```
DLDS.Size.SharingFamily.compress_eq_compressRules : ∀ (k : ℕ),
  DLDS.Compression.compress (DLDS.Size.SharingFamily.tree k) =
    DLDS.Compression.compressRules (DLDS.Size.SharingFamily.tree k)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Sharing.lean#L126)
:::

:::theorem "d-1f15773b03711346" (lean := "DLDS.NonHamiltonicity.rules_accepted")
Section 4.3

`DLDS.NonHamiltonicity.rules_accepted`

```
DLDS.NonHamiltonicity.rules_accepted : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph)
  [inst : DecidableRel g.edge],
  ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle g →
    ∃ t,
      DLDS.NonHamiltonicity.generate? (DLDS.NonHamiltonicity.adjacency g) g.n = some t ∧
        DLDS.Compression.accepted t (DLDS.Compression.compressRules t) = true
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/RulesAlone/Acceptance.lean#L39)
:::

:::theorem "d-63049559e67dbc1c" (lean := "DLDS.NonHamiltonicity.schema_rules_accepted")
Section 4.3

`DLDS.NonHamiltonicity.schema_rules_accepted`

```
DLDS.NonHamiltonicity.schema_rules_accepted : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph)
  [inst : DecidableRel g.edge],
  ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle g →
    have t := DLDS.NonHamiltonicity.schemaTree (DLDS.NonHamiltonicity.adjacency g) g.n;
    DLDS.Compression.accepted t (DLDS.Compression.compressRules t) = true
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/RulesAlone/Acceptance.lean#L47)
:::

:::theorem "d-d23653d1a7fcd69d" (lean := "DLDS.NonHamiltonicity.Covering.rules_accepted")
Section 4.3

`DLDS.NonHamiltonicity.Covering.rules_accepted`

```
DLDS.NonHamiltonicity.Covering.rules_accepted : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph)
  [inst : DecidableRel g.edge],
  ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle g →
    have t := DLDS.NonHamiltonicity.Covering.naiveTree (DLDS.NonHamiltonicity.adjacency g) g.n;
    DLDS.Compression.accepted t (DLDS.Compression.compressRules t) = true
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/RulesAlone/Acceptance.lean#L54)
:::

:::theorem "d-a9fe1a590d4a3997" (lean := "DLDS.NonHamiltonicity.compress_eq_compressRules")
Section 4.3

`DLDS.NonHamiltonicity.compress_eq_compressRules`

```
DLDS.NonHamiltonicity.compress_eq_compressRules : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph)
  [inst : DecidableRel g.edge],
  ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle g →
    ∀ (t : DLDS.NaturalDeduction.Tree),
      DLDS.NonHamiltonicity.generate? (DLDS.NonHamiltonicity.adjacency g) g.n = some t →
        DLDS.Compression.compress t = DLDS.Compression.compressRules t
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/RulesAlone/Acceptance.lean#L61)
:::

:::theorem "d-9a0c2955a8ab2dab" (lean := "DLDS.Compression.compress_valid")
Theorem 4.4 The compressed proof of a closed tree is valid

`DLDS.Compression.compress_valid`

```
DLDS.Compression.compress_valid : ∀ (t : DLDS.NaturalDeduction.Tree),
  t.wellFormedB = true →
    t.dependencies = [] →
      DLDS.Flow.Valid (DLDS.Compression.compress t) ∧
        ∃ v,
          DLDS.Compression.HorizontalCompressionInput.RootAt (DLDS.Compression.compress t) v ∧ v.FORMULA = t.conclusion
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Driver.lean#L206)
:::

:::theorem "d-3fc4faed13e3dea0" (lean := "DLDS.Compression.compress_eq_compressGraph")
Theorem 4.4 The compressed proof of a closed tree is valid

`DLDS.Compression.compress_eq_compressGraph`

```
DLDS.Compression.compress_eq_compressGraph : ∀ (t : DLDS.NaturalDeduction.Tree),
  DLDS.Compression.compress t =
    DLDS.Compression.compressGraph t.conclusion (DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph t)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Independence.lean#L62)
:::

:::theorem "d-8ab66d6761e317ec" (lean := "DLDS.Compression.compress_nodes_le")
Theorem 4.4 The compressed proof of a closed tree is valid

`DLDS.Compression.compress_nodes_le`

```
DLDS.Compression.compress_nodes_le : ∀ (t : DLDS.NaturalDeduction.Tree),
  (DLDS.Compression.compress t).NODES.length ≤
    (DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph t).NODES.length
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Driver.lean#L217)
:::
