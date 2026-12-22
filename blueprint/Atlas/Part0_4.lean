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

:::theorem "Theorem 3.14. Validity and readings" (lean := "DLDS.Flow.valid_iff_readings")
*Theorem 3.14. Validity and readings*

For every DLDS $`d`, $`\mathrm{Flow}(d)` holds if and only if $`d` is well formed, every root of $`d` has an accepted reading, and every accepted reading of a root is closed.

`DLDS.Flow.valid_iff_readings`

```
DLDS.Flow.valid_iff_readings : ∀ (productionList : DLDS.Flow.ProductionList) (d : Graph),
  DLDS.Flow.ValidWith productionList d ↔
    DLDS.Flow.Domain d ∧ DLDS.Flow.UnitLevels d ∧ DLDS.Flow.Readings.verdict productionList d
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/ValidityResults.lean#L17)

:::

:::theorem "Proposition 3.15. Readings and routes" (lean := "DLDS.Flow.Readings.occurrence_iff")
*Proposition 3.15. Readings and routes*

For every well-formed DLDS $`d` and every vertex $`v`, the routes computed by the accepted readings of $`v` are exactly the routes of $`\mathrm{Flow}(d,v)`.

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
