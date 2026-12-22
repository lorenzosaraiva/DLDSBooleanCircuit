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

:::theorem "Table 4.2, E₃" (lean := "DLDS.Instances.E3.compressed_valid, DLDS.Instances.E3.no_hamiltonian_cycle")
*Table 4.2, $`E_3`*

The compressed proof of the generated proof for $`E_3` satisfies Flow, and $`E_3` has no Hamiltonian cycle.

`DLDS.Instances.E3.compressed_valid`

```
DLDS.Instances.E3.compressed_valid : DLDS.Flow.Valid DLDS.Instances.E3.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.E3.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.E3.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L10)

`DLDS.Instances.E3.no_hamiltonian_cycle`

```
DLDS.Instances.E3.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.E3.sourceData
      DLDS.Instances.E3.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.E3.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.E3.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.E3.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.E3.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L139)

:::

:::theorem "Table 4.2, E₄" (lean := "DLDS.Instances.E4.compressed_valid, DLDS.Instances.E4.no_hamiltonian_cycle")
*Table 4.2, $`E_4`*

The compressed proof of the generated proof for $`E_4` satisfies Flow, and $`E_4` has no Hamiltonian cycle.

`DLDS.Instances.E4.compressed_valid`

```
DLDS.Instances.E4.compressed_valid : DLDS.Flow.Valid DLDS.Instances.E4.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.E4.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.E4.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L18)

`DLDS.Instances.E4.no_hamiltonian_cycle`

```
DLDS.Instances.E4.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.E4.sourceData
      DLDS.Instances.E4.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.E4.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.E4.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.E4.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.E4.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L150)

:::

:::theorem "Table 4.3, K₂+3K₁" (lean := "DLDS.Instances.EdgeAndThreeIsolates.compressed_valid, DLDS.Instances.EdgeAndThreeIsolates.no_hamiltonian_cycle")
*Table 4.3, $`K_2+3K_1`*

The compressed proof of the generated proof for $`K_2+3K_1` satisfies Flow, and $`K_2+3K_1` has no Hamiltonian cycle.

`DLDS.Instances.EdgeAndThreeIsolates.compressed_valid`

```
DLDS.Instances.EdgeAndThreeIsolates.compressed_valid : DLDS.Flow.Valid
  DLDS.Instances.EdgeAndThreeIsolates.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.EdgeAndThreeIsolates.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.EdgeAndThreeIsolates.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Instances/FiveVertices/EdgeAndThreeIsolates.lean#L113)

`DLDS.Instances.EdgeAndThreeIsolates.no_hamiltonian_cycle`

```
DLDS.Instances.EdgeAndThreeIsolates.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.EdgeAndThreeIsolates.sourceData
      DLDS.Instances.EdgeAndThreeIsolates.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.EdgeAndThreeIsolates.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.EdgeAndThreeIsolates.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.EdgeAndThreeIsolates.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.EdgeAndThreeIsolates.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Instances/FiveVertices/EdgeAndThreeIsolates.lean#L116)

:::

:::theorem "Table 4.3, E₅" (lean := "DLDS.Instances.EmptyFive.compressed_valid, DLDS.Instances.EmptyFive.no_hamiltonian_cycle")
*Table 4.3, $`E_5`*

The compressed proof of the generated proof for $`E_5` satisfies Flow, and $`E_5` has no Hamiltonian cycle.

`DLDS.Instances.EmptyFive.compressed_valid`

```
DLDS.Instances.EmptyFive.compressed_valid : DLDS.Flow.Valid DLDS.Instances.EmptyFive.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.EmptyFive.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.EmptyFive.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Instances/FiveVertices/EmptyFive.lean#L83)

`DLDS.Instances.EmptyFive.no_hamiltonian_cycle`

```
DLDS.Instances.EmptyFive.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.EmptyFive.sourceData
      DLDS.Instances.EmptyFive.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.EmptyFive.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.EmptyFive.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.EmptyFive.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.EmptyFive.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Instances/FiveVertices/EmptyFive.lean#L86)

:::

:::theorem "Table 4.3, P₅" (lean := "DLDS.Instances.FiveVertexPath.compressed_valid, DLDS.Instances.FiveVertexPath.no_hamiltonian_cycle")
*Table 4.3, $`P_5`*

The compressed proof of the generated proof for $`P_5` satisfies Flow, and $`P_5` has no Hamiltonian cycle.

`DLDS.Instances.FiveVertexPath.compressed_valid`

```
DLDS.Instances.FiveVertexPath.compressed_valid : DLDS.Flow.Valid DLDS.Instances.FiveVertexPath.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.FiveVertexPath.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.FiveVertexPath.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Instances/FiveVertices/FiveVertexPath.lean#L205)

`DLDS.Instances.FiveVertexPath.no_hamiltonian_cycle`

```
DLDS.Instances.FiveVertexPath.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.FiveVertexPath.sourceData
      DLDS.Instances.FiveVertexPath.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.FiveVertexPath.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.FiveVertexPath.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.FiveVertexPath.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.FiveVertexPath.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Instances/FiveVertices/FiveVertexPath.lean#L208)

:::

:::theorem "Table 4.2, K₂+2K₁" (lean := "DLDS.Instances.K2_2K1.compressed_valid, DLDS.Instances.K2_2K1.no_hamiltonian_cycle")
*Table 4.2, $`K_2+2K_1`*

The compressed proof of the generated proof for $`K_2+2K_1` satisfies Flow, and $`K_2+2K_1` has no Hamiltonian cycle.

`DLDS.Instances.K2_2K1.compressed_valid`

```
DLDS.Instances.K2_2K1.compressed_valid : DLDS.Flow.Valid DLDS.Instances.K2_2K1.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.K2_2K1.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.K2_2K1.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L26)

`DLDS.Instances.K2_2K1.no_hamiltonian_cycle`

```
DLDS.Instances.K2_2K1.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.K2_2K1.sourceData
      DLDS.Instances.K2_2K1.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.K2_2K1.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.K2_2K1.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.K2_2K1.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.K2_2K1.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L161)

:::

:::theorem "Table 4.2, K₂+K₁" (lean := "DLDS.Instances.K2_K1.compressed_valid, DLDS.Instances.K2_K1.no_hamiltonian_cycle")
*Table 4.2, $`K_2+K_1`*

The compressed proof of the generated proof for $`K_2+K_1` satisfies Flow, and $`K_2+K_1` has no Hamiltonian cycle.

`DLDS.Instances.K2_K1.compressed_valid`

```
DLDS.Instances.K2_K1.compressed_valid : DLDS.Flow.Valid DLDS.Instances.K2_K1.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.K2_K1.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.K2_K1.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L34)

`DLDS.Instances.K2_K1.no_hamiltonian_cycle`

```
DLDS.Instances.K2_K1.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.K2_K1.sourceData
      DLDS.Instances.K2_K1.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.K2_K1.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.K2_K1.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.K2_K1.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.K2_K1.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L172)

:::

:::theorem "Table 4.2, K₃+K₁" (lean := "DLDS.Instances.K3_K1.compressed_valid, DLDS.Instances.K3_K1.no_hamiltonian_cycle")
*Table 4.2, $`K_3+K_1`*

The compressed proof of the generated proof for $`K_3+K_1` satisfies Flow, and $`K_3+K_1` has no Hamiltonian cycle.

`DLDS.Instances.K3_K1.compressed_valid`

```
DLDS.Instances.K3_K1.compressed_valid : DLDS.Flow.Valid DLDS.Instances.K3_K1.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.K3_K1.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.K3_K1.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L42)

`DLDS.Instances.K3_K1.no_hamiltonian_cycle`

```
DLDS.Instances.K3_K1.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.K3_K1.sourceData
      DLDS.Instances.K3_K1.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.K3_K1.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.K3_K1.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.K3_K1.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.K3_K1.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L183)

:::

:::theorem "Table 4.3, 2K₂+K₁" (lean := "DLDS.Instances.MatchingAndIsolate.compressed_valid, DLDS.Instances.MatchingAndIsolate.no_hamiltonian_cycle")
*Table 4.3, $`2K_2+K_1`*

The compressed proof of the generated proof for $`2K_2+K_1` satisfies Flow, and $`2K_2+K_1` has no Hamiltonian cycle.

`DLDS.Instances.MatchingAndIsolate.compressed_valid`

```
DLDS.Instances.MatchingAndIsolate.compressed_valid : DLDS.Flow.Valid DLDS.Instances.MatchingAndIsolate.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.MatchingAndIsolate.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.MatchingAndIsolate.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Instances/FiveVertices/MatchingAndIsolate.lean#L122)

`DLDS.Instances.MatchingAndIsolate.no_hamiltonian_cycle`

```
DLDS.Instances.MatchingAndIsolate.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.MatchingAndIsolate.sourceData
      DLDS.Instances.MatchingAndIsolate.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.MatchingAndIsolate.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.MatchingAndIsolate.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.MatchingAndIsolate.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.MatchingAndIsolate.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Instances/FiveVertices/MatchingAndIsolate.lean#L125)

:::

:::theorem "Table 4.2, P₃" (lean := "DLDS.Instances.P3.compressed_valid, DLDS.Instances.P3.no_hamiltonian_cycle")
*Table 4.2, $`P_3`*

The compressed proof of the generated proof for $`P_3` satisfies Flow, and $`P_3` has no Hamiltonian cycle.

`DLDS.Instances.P3.compressed_valid`

```
DLDS.Instances.P3.compressed_valid : DLDS.Flow.Valid DLDS.Instances.P3.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.P3.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.P3.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L50)

`DLDS.Instances.P3.no_hamiltonian_cycle`

```
DLDS.Instances.P3.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.P3.sourceData
      DLDS.Instances.P3.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.P3.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.P3.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.P3.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.P3.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L194)

:::

:::theorem "Table 4.2, P₃+K₁" (lean := "DLDS.Instances.P3_K1.compressed_valid, DLDS.Instances.P3_K1.no_hamiltonian_cycle")
*Table 4.2, $`P_3+K_1`*

The compressed proof of the generated proof for $`P_3+K_1` satisfies Flow, and $`P_3+K_1` has no Hamiltonian cycle.

`DLDS.Instances.P3_K1.compressed_valid`

```
DLDS.Instances.P3_K1.compressed_valid : DLDS.Flow.Valid DLDS.Instances.P3_K1.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.P3_K1.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.P3_K1.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L58)

`DLDS.Instances.P3_K1.no_hamiltonian_cycle`

```
DLDS.Instances.P3_K1.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.P3_K1.sourceData
      DLDS.Instances.P3_K1.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.P3_K1.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.P3_K1.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.P3_K1.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.P3_K1.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L205)

:::

:::theorem "Table 4.2, P₄" (lean := "DLDS.Instances.P4.compressed_valid, DLDS.Instances.P4.no_hamiltonian_cycle")
*Table 4.2, $`P_4`*

The compressed proof of the generated proof for $`P_4` satisfies Flow, and $`P_4` has no Hamiltonian cycle.

`DLDS.Instances.P4.compressed_valid`

```
DLDS.Instances.P4.compressed_valid : DLDS.Flow.Valid DLDS.Instances.P4.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.P4.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.P4.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L66)

`DLDS.Instances.P4.no_hamiltonian_cycle`

```
DLDS.Instances.P4.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.P4.sourceData
      DLDS.Instances.P4.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.P4.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.P4.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.P4.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.P4.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L216)

:::

:::theorem "Table 4.3, P₃+2K₁" (lean := "DLDS.Instances.PathAndTwoIsolates.compressed_valid, DLDS.Instances.PathAndTwoIsolates.no_hamiltonian_cycle")
*Table 4.3, $`P_3+2K_1`*

The compressed proof of the generated proof for $`P_3+2K_1` satisfies Flow, and $`P_3+2K_1` has no Hamiltonian cycle.

`DLDS.Instances.PathAndTwoIsolates.compressed_valid`

```
DLDS.Instances.PathAndTwoIsolates.compressed_valid : DLDS.Flow.Valid DLDS.Instances.PathAndTwoIsolates.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.PathAndTwoIsolates.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.PathAndTwoIsolates.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Instances/FiveVertices/PathAndTwoIsolates.lean#L143)

`DLDS.Instances.PathAndTwoIsolates.no_hamiltonian_cycle`

```
DLDS.Instances.PathAndTwoIsolates.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.PathAndTwoIsolates.sourceData
      DLDS.Instances.PathAndTwoIsolates.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.PathAndTwoIsolates.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.PathAndTwoIsolates.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.PathAndTwoIsolates.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.PathAndTwoIsolates.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Instances/FiveVertices/PathAndTwoIsolates.lean#L146)

:::

:::theorem "Table 4.2, the paw" (lean := "DLDS.Instances.Paw.compressed_valid, DLDS.Instances.Paw.no_hamiltonian_cycle")
*Table 4.2, the paw*

The compressed proof of the generated proof for the paw satisfies Flow, and the paw has no Hamiltonian cycle.

`DLDS.Instances.Paw.compressed_valid`

```
DLDS.Instances.Paw.compressed_valid : DLDS.Flow.Valid DLDS.Instances.Paw.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.Paw.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.Paw.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L74)

`DLDS.Instances.Paw.no_hamiltonian_cycle`

```
DLDS.Instances.Paw.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.Paw.sourceData
      DLDS.Instances.Paw.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.Paw.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.Paw.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.Paw.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.Paw.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L227)

:::

:::theorem "Table 4.2, K₁,₃" (lean := "DLDS.Instances.Star.compressed_valid, DLDS.Instances.Star.no_hamiltonian_cycle")
*Table 4.2, $`K_{1,3}`*

The compressed proof of the generated proof for $`K_{1,3}` satisfies Flow, and $`K_{1,3}` has no Hamiltonian cycle.

`DLDS.Instances.Star.compressed_valid`

```
DLDS.Instances.Star.compressed_valid : DLDS.Flow.Valid DLDS.Instances.Star.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.Star.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.Star.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L82)

`DLDS.Instances.Star.no_hamiltonian_cycle`

```
DLDS.Instances.Star.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.Star.sourceData
      DLDS.Instances.Star.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.Star.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.Star.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.Star.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.Star.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L238)

:::

:::theorem "Table 4.2, 2K₂" (lean := "DLDS.Instances.TwoK2.compressed_valid, DLDS.Instances.TwoK2.no_hamiltonian_cycle")
*Table 4.2, $`2K_2`*

The compressed proof of the generated proof for $`2K_2` satisfies Flow, and $`2K_2` has no Hamiltonian cycle.

`DLDS.Instances.TwoK2.compressed_valid`

```
DLDS.Instances.TwoK2.compressed_valid : DLDS.Flow.Valid DLDS.Instances.TwoK2.compressedGraph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.TwoK2.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.TwoK2.Guarded.formed._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L90)

`DLDS.Instances.TwoK2.no_hamiltonian_cycle`

```
DLDS.Instances.TwoK2.no_hamiltonian_cycle : ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle
    (DLDS.NonHamiltonicity.HamiltonianContext.Positional.formalGraph DLDS.Instances.TwoK2.sourceData
      DLDS.Instances.TwoK2.Guarded.source_checked)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`, `DLDS.Instances.TwoK2.Guarded.closed._native.native_decide.ax_1_1`, `DLDS.Instances.TwoK2.Guarded.formed._native.native_decide.ax_1_1`, `DLDS.Instances.TwoK2.Guarded.goal_eq._native.native_decide.ax_1_1`, `DLDS.Instances.TwoK2.Guarded.source_checked._native.native_decide.ax_1_1`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Instances.lean#L249)

:::
