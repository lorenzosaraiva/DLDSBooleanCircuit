import Verso
import VersoManual
import VersoBlueprint
import DLDS.Compression.ContractionScan.Driver
import DLDS.Flow.Validity.TreeRows

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Every closed tree" =>

%%%
number := false
%%%

:::theorem "Theorem 4.1. Trees are accepted" (lean := "DLDS.Flow.encoded_tree_valid")
*Theorem 4.1. Trees are accepted*

Let $`t` be a well-formed natural deduction tree with no open assumption. Then the DLDS that encodes $`t` satisfies Flow, and a root of it carries the conclusion of $`t`.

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

:::theorem "Corollary 4.2" (lean := "DLDS.Compression.derivable_iff_valid")
*Corollary 4.2*

A formula is the conclusion of a closed natural deduction tree if and only if it labels a root of some valid DLDS.

`DLDS.Compression.derivable_iff_valid`

```
DLDS.Compression.derivable_iff_valid : ∀ (goal : Formula),
  DLDS.NaturalDeduction.Derives [] goal ↔
    ∃ g v, DLDS.Flow.Valid g ∧ DLDS.Compression.HorizontalCompressionInput.RootAt g v ∧ v.FORMULA = goal
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Driver.lean#L230)

:::
