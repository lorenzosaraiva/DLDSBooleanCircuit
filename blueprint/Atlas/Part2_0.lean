import Verso
import VersoManual
import VersoBlueprint
import DLDS.Flow.ValidityResults

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Checking a certificate as search" =>

%%%
number := false
%%%

:::theorem "Theorem 5.1. Validity is the absence of a marked position" (lean := "DLDS.Flow.accepted_iff_no_failed_position")
*Theorem 5.1. Validity is the absence of a marked position*

A certificate passes every check if and only if none of its positions is marked. Consequently, by Theorem 3.10, a certificate that does not establish $`\mathrm{Flow}(d)` has at least one marked position.

`DLDS.Flow.accepted_iff_no_failed_position`

```
DLDS.Flow.accepted_iff_no_failed_position : ∀ (productionList : DLDS.Flow.ProductionList) (d : Graph)
  (c : DLDS.Flow.Certificate),
  DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) d c ↔
    ∀ position ∈ DLDS.Flow.Positions.positions d,
      ¬DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/ValidityResults.lean#L29)

:::

:::theorem "Proposition 5.2. A failed check depends only on the rows it reads" (lean := "DLDS.Flow.failed_check_rows")
*Proposition 5.2. A failed check depends only on the rows it reads*

If the check at a position fails for a certificate $`c`, then it fails for every certificate that agrees with $`c` on the rows that the check reads. A production check reads at most one row more than the vertex has premises, and a discharge check reads one row. If the check reads $`r` rows, the certificates that agree with $`c` on them are $`A^{T-r}` in number, a fraction $`A^{-r}` of all certificates.

`DLDS.Flow.failed_check_rows`

```
DLDS.Flow.failed_check_rows : ∀ (productionList : DLDS.Flow.ProductionList) (d : Graph) (c : DLDS.Flow.Certificate),
  (∀ (position : DLDS.Search.AuthorizedPositions.Position),
      DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position →
        ∀ (other : DLDS.Search.RowAssignments.RowAssignment c),
          DLDS.Search.FailureCylinders.AgreeOn (DLDS.Flow.Positions.readSet c position)
              (DLDS.Search.RowAssignments.rowAnchor c) other →
            DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d
              (DLDS.Search.RowAssignments.decodeRows c other) position) ∧
    (∀ (slot : ℕ) (v : Vertex),
        DLDS.Flow.Positions.readBound c (DLDS.Flow.Position.productionRow slot v) ≤
          1 + (DLDS.Flow.Routes.predsOf c.graph v).length) ∧
      (∀ (slot : ℕ) (v : Vertex), DLDS.Flow.Positions.readBound c (DLDS.Flow.Position.rootDischarge slot v) ≤ 1) ∧
        (∀ (position : DLDS.Search.AuthorizedPositions.Position)
            (failed : DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position),
            Fintype.card
                (DLDS.Search.FailureCylinders.FailureCylinder
                  (DLDS.Flow.ProductionValidity.positionFailureWitness productionList d c position failed)) =
              Fintype.card (DLDS.Search.RowAssignments.RowAlphabet c) ^
                (Fintype.card (DLDS.Search.RowAssignments.RowCoordinate c) -
                  DLDS.Flow.Positions.readBound c position)) ∧
          ∀ (position : DLDS.Search.AuthorizedPositions.Position),
            DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c position →
              1 /
                  ↑(Fintype.card (DLDS.Search.RowAssignments.RowAlphabet c)) ^
                    DLDS.Flow.Positions.readBound c position ≤
                DLDS.Flow.ProductionValidity.failureDensity productionList d c position
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/ValidityResults.lean#L35)

:::
