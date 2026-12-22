import Verso
import VersoManual
import VersoBlueprint
import DLDS.Flow.Certificate.MixedPositions
import DLDS.Flow.ValidityResults

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "The certificate" =>

%%%
number := false
%%%

:::theorem "Theorem 3.9. Local checks determine the rows" (lean := "DLDS.Flow.stored_eq_routes")
*Theorem 3.9. Local checks determine the rows*

Let $`c` be a certificate for $`d`. If every check of $`c` passes, then for every vertex $`v` the row $`c(v)` and $`\mathrm{Flow}(d,v)` contain the same routes.

*Proof idea.* The proof goes down the levels. At a hypothesis, the production check and the first clause of Flow compute the same routes. At any other vertex, if the rows of the premises are the rows of Flow, the production check applies to them the same step that Flow applies, and therefore forces the row of the vertex to be the row of Flow as well.

`DLDS.Flow.stored_eq_routes`

```
DLDS.Flow.stored_eq_routes : ∀ (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph)
  (c : DLDS.Flow.Certificate),
  (∀ pos ∈ DLDS.Flow.Positions.positions d,
      DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel productionList) d c pos = true) →
    ∀ v ∈ d.NODES, c.row v = DLDS.Flow.ProductionRows.evaluate productionList d (DLDS.Flow.Routes.stdFuel d) v
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Certificate/MixedPositions.lean#L185)

:::

:::theorem "Theorem 3.10. Validity and certificates" (lean := "DLDS.Flow.valid_iff_certificate")
*Theorem 3.10. Validity and certificates*

For every DLDS $`d`, $`\mathrm{Flow}(d)` holds if and only if some certificate for $`d` passes every check. Moreover, a certificate that passes every check gives a closed natural deduction derivation of the formula of each root.

`DLDS.Flow.valid_iff_certificate`

```
DLDS.Flow.valid_iff_certificate : ∀ (productionList : DLDS.Flow.ProductionList) (d : Graph),
  (DLDS.Flow.ValidWith productionList d ↔
      ∃ cert, DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) d cert) ∧
    ∀ (cert : DLDS.Flow.Certificate),
      DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) d cert →
        ∀ v ∈ d.NODES, (Graph.neighborhood.outgoing v d).isEmpty = true → DLDS.NaturalDeduction.Derives [] v.FORMULA
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/ValidityResults.lean#L6)

:::
