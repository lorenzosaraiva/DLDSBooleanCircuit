import Verso
import VersoManual
import VersoBlueprint
import DLDS.Compression.ContractionScan.Instances

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Coverage · 2" =>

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
