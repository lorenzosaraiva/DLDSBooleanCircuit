import Verso
import VersoManual
import VersoBlueprint
import DLDS.NonHamiltonicity.GraphFormula.Derivability
import DLDS.NonHamiltonicity.SchemaWitness.GraphCertificates

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "The equivalence" =>

%%%
number := false
%%%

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
