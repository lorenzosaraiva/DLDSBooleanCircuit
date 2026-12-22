import Verso
import VersoManual
import VersoBlueprint
import DLDS.Compression.ContractionScan.Instances
import DLDS.Instances.FiveVertices.EdgeAndThreeIsolates
import DLDS.Instances.FiveVertices.EmptyFive
import DLDS.Instances.FiveVertices.FiveVertexPath
import DLDS.Instances.FiveVertices.MatchingAndIsolate
import DLDS.Instances.FiveVertices.PathAndTwoIsolates

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Instances from the non-Hamiltonicity generator" =>

%%%
number := false
%%%

:::theorem "d-3f8834ef79064168" (lean := "DLDS.Instances.E3.compressed_valid")
Table 4.2

`DLDS.Instances.E3.compressed_valid`

```
DLDS.Instances.E3.compressed_valid : DLDS.Flow.Valid DLDS.Instances.E3.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.E3.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.E3.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L10)
:::

:::theorem "d-893cae96804f2a28" (lean := "DLDS.Instances.E3.no_hamiltonian_cycle")
Table 4.2

`DLDS.Instances.E3.no_hamiltonian_cycle`

```
DLDS.Instances.E3.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.E3.sourceData
      DLDS.Instances.E3.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.E3.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.E3.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.E3.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.E3.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L139)
:::

:::theorem "d-e8be9054352d2731" (lean := "DLDS.Instances.E4.compressed_valid")
Table 4.2

`DLDS.Instances.E4.compressed_valid`

```
DLDS.Instances.E4.compressed_valid : DLDS.Flow.Valid DLDS.Instances.E4.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.E4.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.E4.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L18)
:::

:::theorem "d-cafb75347c9a07e6" (lean := "DLDS.Instances.E4.no_hamiltonian_cycle")
Table 4.2

`DLDS.Instances.E4.no_hamiltonian_cycle`

```
DLDS.Instances.E4.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.E4.sourceData
      DLDS.Instances.E4.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.E4.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.E4.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.E4.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.E4.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L150)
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

:::theorem "d-bf6ef6e90710f7ef" (lean := "DLDS.Instances.K2_2K1.compressed_valid")
Table 4.2

`DLDS.Instances.K2_2K1.compressed_valid`

```
DLDS.Instances.K2_2K1.compressed_valid : DLDS.Flow.Valid DLDS.Instances.K2_2K1.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.K2_2K1.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.K2_2K1.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L26)
:::

:::theorem "d-a5193d35642c583a" (lean := "DLDS.Instances.K2_2K1.no_hamiltonian_cycle")
Table 4.2

`DLDS.Instances.K2_2K1.no_hamiltonian_cycle`

```
DLDS.Instances.K2_2K1.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.K2_2K1.sourceData
      DLDS.Instances.K2_2K1.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.K2_2K1.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.K2_2K1.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.K2_2K1.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.K2_2K1.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L161)
:::

:::theorem "d-3e5b9122334d0da6" (lean := "DLDS.Instances.K2_K1.compressed_valid")
Table 4.2

`DLDS.Instances.K2_K1.compressed_valid`

```
DLDS.Instances.K2_K1.compressed_valid : DLDS.Flow.Valid DLDS.Instances.K2_K1.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.K2_K1.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.K2_K1.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L34)
:::

:::theorem "d-1c95b703e52a3180" (lean := "DLDS.Instances.K2_K1.no_hamiltonian_cycle")
Table 4.2

`DLDS.Instances.K2_K1.no_hamiltonian_cycle`

```
DLDS.Instances.K2_K1.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.K2_K1.sourceData
      DLDS.Instances.K2_K1.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.K2_K1.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.K2_K1.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.K2_K1.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.K2_K1.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L172)
:::

:::theorem "d-9b7a6f9a5bee4419" (lean := "DLDS.Instances.K3_K1.compressed_valid")
Table 4.2

`DLDS.Instances.K3_K1.compressed_valid`

```
DLDS.Instances.K3_K1.compressed_valid : DLDS.Flow.Valid DLDS.Instances.K3_K1.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.K3_K1.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.K3_K1.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L42)
:::

:::theorem "d-03c97ca928e2f7cb" (lean := "DLDS.Instances.K3_K1.no_hamiltonian_cycle")
Table 4.2

`DLDS.Instances.K3_K1.no_hamiltonian_cycle`

```
DLDS.Instances.K3_K1.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.K3_K1.sourceData
      DLDS.Instances.K3_K1.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.K3_K1.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.K3_K1.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.K3_K1.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.K3_K1.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L183)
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

:::theorem "d-78f14ae0de392ca1" (lean := "DLDS.Instances.P3.compressed_valid")
Table 4.2

`DLDS.Instances.P3.compressed_valid`

```
DLDS.Instances.P3.compressed_valid : DLDS.Flow.Valid DLDS.Instances.P3.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.P3.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.P3.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L50)
:::

:::theorem "d-aca8950eb924bd32" (lean := "DLDS.Instances.P3.no_hamiltonian_cycle")
Table 4.2

`DLDS.Instances.P3.no_hamiltonian_cycle`

```
DLDS.Instances.P3.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.P3.sourceData
      DLDS.Instances.P3.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.P3.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.P3.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.P3.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.P3.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L194)
:::

:::theorem "d-d07c64b6353a652a" (lean := "DLDS.Instances.P3_K1.compressed_valid")
Table 4.2

`DLDS.Instances.P3_K1.compressed_valid`

```
DLDS.Instances.P3_K1.compressed_valid : DLDS.Flow.Valid DLDS.Instances.P3_K1.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.P3_K1.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.P3_K1.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L58)
:::

:::theorem "d-e41d3d222de6cba4" (lean := "DLDS.Instances.P3_K1.no_hamiltonian_cycle")
Table 4.2

`DLDS.Instances.P3_K1.no_hamiltonian_cycle`

```
DLDS.Instances.P3_K1.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.P3_K1.sourceData
      DLDS.Instances.P3_K1.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.P3_K1.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.P3_K1.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.P3_K1.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.P3_K1.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L205)
:::

:::theorem "d-b72f45786f4163a0" (lean := "DLDS.Instances.P4.compressed_valid")
Table 4.2

`DLDS.Instances.P4.compressed_valid`

```
DLDS.Instances.P4.compressed_valid : DLDS.Flow.Valid DLDS.Instances.P4.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.P4.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.P4.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L66)
:::

:::theorem "d-1bb0412e0871fc2e" (lean := "DLDS.Instances.P4.no_hamiltonian_cycle")
Table 4.2

`DLDS.Instances.P4.no_hamiltonian_cycle`

```
DLDS.Instances.P4.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.P4.sourceData
      DLDS.Instances.P4.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.P4.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.P4.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.P4.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.P4.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L216)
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

:::theorem "d-5b3d109b1cce78eb" (lean := "DLDS.Instances.Paw.compressed_valid")
Table 4.2

`DLDS.Instances.Paw.compressed_valid`

```
DLDS.Instances.Paw.compressed_valid : DLDS.Flow.Valid DLDS.Instances.Paw.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.Paw.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.Paw.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L74)
:::

:::theorem "d-b04245aaedbb8408" (lean := "DLDS.Instances.Paw.no_hamiltonian_cycle")
Table 4.2

`DLDS.Instances.Paw.no_hamiltonian_cycle`

```
DLDS.Instances.Paw.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.Paw.sourceData
      DLDS.Instances.Paw.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.Paw.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.Paw.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.Paw.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.Paw.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L227)
:::

:::theorem "d-8f5d2c0cf9608682" (lean := "DLDS.Instances.Star.compressed_valid")
Table 4.2

`DLDS.Instances.Star.compressed_valid`

```
DLDS.Instances.Star.compressed_valid : DLDS.Flow.Valid DLDS.Instances.Star.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.Star.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.Star.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L82)
:::

:::theorem "d-fa442f2223c73389" (lean := "DLDS.Instances.Star.no_hamiltonian_cycle")
Table 4.2

`DLDS.Instances.Star.no_hamiltonian_cycle`

```
DLDS.Instances.Star.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.Star.sourceData
      DLDS.Instances.Star.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.Star.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.Star.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.Star.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.Star.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L238)
:::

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
