import Verso
import VersoManual
import VersoBlueprint
import DLDS.Compression.ContractionScan.Driver
import DLDS.Compression.ContractionScan.Instances
import DLDS.Compression.RuleCatalogue.Rules
import DLDS.Flow.Validity.TreeRows

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Coverage · 1" =>

:::theorem "d-15e17373ac896c4f" (lean := "DLDS.Flow.encoded_tree_valid")
Theorem 4.1 Trees are accepted

`DLDS.Flow.encoded_tree_valid`

```
DLDS.Flow.encoded_tree_valid : ∀ (t : DLDS.NaturalDeduction.Tree),
  t.wellFormedB = true →
    t.dependencies = [] →
      DLDS.Flow.Valid (DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph t) ∧
        ∃ v,
          DLDS.Compression.HorizontalCompressionInput.RootAt
              (DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph t) v ∧
            v.FORMULA = t.conclusion
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Validity/TreeRows.lean#L99)
:::

:::theorem "d-b99b9d52484cc957" (lean := "DLDS.Compression.RuleCatalogue.catalogue_names")
Table 4.1

`DLDS.Compression.RuleCatalogue.catalogue_names`

```
DLDS.Compression.RuleCatalogue.catalogue_names : DLDS.Compression.RuleCatalogue.Rule.all.Nodup ∧
  List.map DLDS.Compression.RuleCatalogue.Rule.name DLDS.Compression.RuleCatalogue.Rule.all =
    have y :=
      have y :=
        have y := ["Re3XE", "Rv3XI", "Re3XI", "Re2XH", "Rv2XH"];
        "Rv2HH" :: "Re2HH" :: "Rv3XH" :: "Re3XH" :: "Rv3XE" :: y;
      have y := "Re2IH" :: "Rv2HI" :: "Re2HI" :: "Rv2HE" :: "Re2HE" :: y;
      "Re2II" :: "Rv2IE" :: "Re2IE" :: "Rv2IH" :: y;
    have y :=
      have y := "Rv2EE" :: "Re2EE" :: "Rv2EH" :: "Re2EH" :: "Rv2II" :: y;
      "R1XH" :: "R1XE" :: "R1XI" :: "Rv2EI" :: "Re2EI" :: y;
    have y := "R0IE" :: "R0II" :: "R0EH" :: "R0EI" :: "R0EE" :: y;
    "R0HH" :: "R0HI" :: "R0HE" :: "R0IH" :: y
```

Axioms: none.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/RuleCatalogue/Rules.lean#L184)
:::

:::theorem "d-07fa5ef13257f1d6" (lean := "DLDS.Compression.RuleCatalogue.unique_shapes")
Table 4.1

`DLDS.Compression.RuleCatalogue.unique_shapes`

```
DLDS.Compression.RuleCatalogue.unique_shapes : (List.map DLDS.Compression.RuleCatalogue.Rule.shape
    DLDS.Compression.RuleCatalogue.Rule.all).Nodup
```

Axioms: none.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/RuleCatalogue/Rules.lean#L224)
:::

:::theorem "d-dfb8d519d04595a4" (lean := "DLDS.Compression.derivable_iff_valid")
Corollary 4.2

`DLDS.Compression.derivable_iff_valid`

```
DLDS.Compression.derivable_iff_valid : ∀ (goal : Formula),
  DLDS.NaturalDeduction.Derives [] goal ↔
    ∃ g v, DLDS.Flow.Valid g ∧ DLDS.Compression.HorizontalCompressionInput.RootAt g v ∧ v.FORMULA = goal
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Driver.lean#L230)
:::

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
