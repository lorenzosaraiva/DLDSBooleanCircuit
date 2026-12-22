import Verso
import VersoManual
import VersoBlueprint
import DLDS.Compression.ContractionScan.Driver
import DLDS.Compression.ContractionScan.Instances
import DLDS.Instances.FiveVertices.EdgeAndThreeIsolates
import DLDS.Instances.FiveVertices.EmptyFive
import DLDS.Instances.FiveVertices.FiveVertexPath
import DLDS.Instances.FiveVertices.MatchingAndIsolate
import DLDS.Instances.FiveVertices.PathAndTwoIsolates

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Coverage · 3" =>

:::theorem "d-2f31176b59a628b6" (lean := "DLDS.Instances.TwoK2.compressed_valid")
Table 4.2

`DLDS.Instances.TwoK2.compressed_valid`

```
DLDS.Instances.TwoK2.compressed_valid : DLDS.Flow.Valid DLDS.Instances.TwoK2.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.TwoK2.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.TwoK2.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L90)
:::

:::theorem "d-e156e32cf9c00134" (lean := "DLDS.Instances.TwoK2.no_hamiltonian_cycle")
Table 4.2

`DLDS.Instances.TwoK2.no_hamiltonian_cycle`

```
DLDS.Instances.TwoK2.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.TwoK2.sourceData
      DLDS.Instances.TwoK2.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.TwoK2.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.TwoK2.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.TwoK2.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.TwoK2.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L249)
:::

:::definition "d-285056e547f35a06" (lean := "DLDS.Compression.compress")
Definition 4.3 Compression

`DLDS.Compression.compress`

```
DLDS.Compression.compress : DLDS.NaturalDeduction.Tree → Graph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Driver.lean#L87)
:::

:::theorem "d-8c73d8c3074f6fc2" (lean := "DLDS.Instances.EdgeAndThreeIsolates.compressed_valid")
Table 4.3

`DLDS.Instances.EdgeAndThreeIsolates.compressed_valid`

```
DLDS.Instances.EdgeAndThreeIsolates.compressed_valid : DLDS.Flow.Valid
  DLDS.Instances.EdgeAndThreeIsolates.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.EdgeAndThreeIsolates.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.EdgeAndThreeIsolates.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Instances/FiveVertices/EdgeAndThreeIsolates.lean#L113)
:::

:::theorem "d-8bf803221074d8d4" (lean := "DLDS.Instances.EdgeAndThreeIsolates.no_hamiltonian_cycle")
Table 4.3

`DLDS.Instances.EdgeAndThreeIsolates.no_hamiltonian_cycle`

```
DLDS.Instances.EdgeAndThreeIsolates.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.EdgeAndThreeIsolates.sourceData
      DLDS.Instances.EdgeAndThreeIsolates.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.EdgeAndThreeIsolates.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.EdgeAndThreeIsolates.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.EdgeAndThreeIsolates.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.EdgeAndThreeIsolates.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Instances/FiveVertices/EdgeAndThreeIsolates.lean#L116)
:::

:::theorem "d-d2948c5d720af811" (lean := "DLDS.Instances.EmptyFive.compressed_valid")
Table 4.3

`DLDS.Instances.EmptyFive.compressed_valid`

```
DLDS.Instances.EmptyFive.compressed_valid : DLDS.Flow.Valid DLDS.Instances.EmptyFive.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.EmptyFive.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.EmptyFive.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Instances/FiveVertices/EmptyFive.lean#L83)
:::

:::theorem "d-30ca1be03127cd26" (lean := "DLDS.Instances.EmptyFive.no_hamiltonian_cycle")
Table 4.3

`DLDS.Instances.EmptyFive.no_hamiltonian_cycle`

```
DLDS.Instances.EmptyFive.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.EmptyFive.sourceData
      DLDS.Instances.EmptyFive.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.EmptyFive.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.EmptyFive.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.EmptyFive.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.EmptyFive.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Instances/FiveVertices/EmptyFive.lean#L86)
:::

:::theorem "d-0d48eea491faa350" (lean := "DLDS.Instances.FiveVertexPath.compressed_valid")
Table 4.3

`DLDS.Instances.FiveVertexPath.compressed_valid`

```
DLDS.Instances.FiveVertexPath.compressed_valid : DLDS.Flow.Valid DLDS.Instances.FiveVertexPath.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.FiveVertexPath.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.FiveVertexPath.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Instances/FiveVertices/FiveVertexPath.lean#L205)
:::

:::theorem "d-e34f463ecf38ee3e" (lean := "DLDS.Instances.FiveVertexPath.no_hamiltonian_cycle")
Table 4.3

`DLDS.Instances.FiveVertexPath.no_hamiltonian_cycle`

```
DLDS.Instances.FiveVertexPath.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.FiveVertexPath.sourceData
      DLDS.Instances.FiveVertexPath.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.FiveVertexPath.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.FiveVertexPath.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.FiveVertexPath.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.FiveVertexPath.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Instances/FiveVertices/FiveVertexPath.lean#L208)
:::

:::theorem "d-0f3c7143e9136532" (lean := "DLDS.Instances.MatchingAndIsolate.compressed_valid")
Table 4.3

`DLDS.Instances.MatchingAndIsolate.compressed_valid`

```
DLDS.Instances.MatchingAndIsolate.compressed_valid : DLDS.Flow.Valid DLDS.Instances.MatchingAndIsolate.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.MatchingAndIsolate.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.MatchingAndIsolate.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Instances/FiveVertices/MatchingAndIsolate.lean#L122)
:::

:::theorem "d-8c36037057928d80" (lean := "DLDS.Instances.MatchingAndIsolate.no_hamiltonian_cycle")
Table 4.3

`DLDS.Instances.MatchingAndIsolate.no_hamiltonian_cycle`

```
DLDS.Instances.MatchingAndIsolate.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.MatchingAndIsolate.sourceData
      DLDS.Instances.MatchingAndIsolate.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.MatchingAndIsolate.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.MatchingAndIsolate.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.MatchingAndIsolate.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.MatchingAndIsolate.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Instances/FiveVertices/MatchingAndIsolate.lean#L125)
:::

:::theorem "d-7ddfa78bcb35620c" (lean := "DLDS.Instances.PathAndTwoIsolates.compressed_valid")
Table 4.3

`DLDS.Instances.PathAndTwoIsolates.compressed_valid`

```
DLDS.Instances.PathAndTwoIsolates.compressed_valid : DLDS.Flow.Valid DLDS.Instances.PathAndTwoIsolates.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.PathAndTwoIsolates.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.PathAndTwoIsolates.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Instances/FiveVertices/PathAndTwoIsolates.lean#L143)
:::
