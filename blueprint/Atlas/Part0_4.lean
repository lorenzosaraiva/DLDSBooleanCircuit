import Verso
import VersoManual
import VersoBlueprint
import DLDS.Flow.Receiver.CombinedChecks.Views
import DLDS.Flow.ValidityResults

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Readings" =>

%%%
number := false
%%%

:::theorem "d-fc569977fd63030a" (lean := "DLDS.Flow.valid_iff_readings")
Theorem 3.14 Validity and readings

`DLDS.Flow.valid_iff_readings`

```
DLDS.Flow.valid_iff_readings : ∀ (productionList : DLDS.Flow.ProductionList) (d : Graph),
  DLDS.Flow.ValidWith productionList d ↔
    DLDS.Flow.Domain d ∧ DLDS.Flow.UnitLevels d ∧ DLDS.Flow.Readings.verdict productionList d
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/ValidityResults.lean#L17)
:::

:::theorem "d-9aa4ddebae5f40d9" (lean := "DLDS.Flow.Readings.occurrence_iff")
Proposition 3.15 Readings and routes

`DLDS.Flow.Readings.occurrence_iff`

```
DLDS.Flow.Readings.occurrence_iff : ∀ (productionList : DLDS.Flow.ProductionList) (graph : Graph),
  DLDS.Flow.Domain graph →
    ∀ v ∈ graph.NODES,
      ∀ (r : DLDS.Flow.Routes.Route),
        (∃ key, DLDS.Flow.ReadingTrees.vertex key = v ∧ DLDS.Flow.Readings.Payload productionList graph key r) ↔
          r ∈ DLDS.Compression.Output.evaluate productionList graph (DLDS.Flow.Routes.stdFuel graph) v
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Receiver/CombinedChecks/Views.lean#L33)
:::
