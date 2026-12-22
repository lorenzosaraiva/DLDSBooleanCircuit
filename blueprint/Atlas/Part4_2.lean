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

:::theorem "Theorem 7.5. Non-Hamiltonicity as validity" (lean := "DLDS.NonHamiltonicity.schema_derivable_iff, DLDS.NonHamiltonicity.valid_root, DLDS.NonHamiltonicity.no_cycle_iff_checks")
*Theorem 7.5. Non-Hamiltonicity as validity*

For every graph $`G`, the following are equivalent.

1. $`G` has no Hamiltonian cycle.
2. $`\alpha_G` is derivable in natural deduction with no open assumption.
3. There is a DLDS $`d` with $`\mathrm{Flow}(d)` and a root of $`d` whose formula is $`\alpha_G`.
4. There are a DLDS $`d` with a root whose formula is $`\alpha_G` and a certificate for it that passes every check.

*Proof idea.* From (1) to (2): the generated proof, closed over the full list of hypotheses, is a closed derivation of $`\alpha_G`. From (2) to (1): suppose $`G` had a Hamiltonian cycle. Assign true to $`X_{i,v}` exactly when $`v` is the $`i`-th vertex of the cycle, with the first vertex again at position $`n+1`, true to every $`O_i`, and false to $`q`. Every hypothesis of $`\alpha_G` is then true and its conclusion false, which contradicts derivability. From (2) to (3), the tree is a valid DLDS by Theorem 4.1. From (3) to (2), Flow implies derivability of the root formula by Theorem 3.16. The equivalence of (3) and (4) is Theorem 3.10.

`DLDS.NonHamiltonicity.schema_derivable_iff`

```
DLDS.NonHamiltonicity.schema_derivable_iff : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph),
  DLDS.NaturalDeduction.Derives [] (DLDS.NonHamiltonicity.schemaFormula g) ↔
    ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle g
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/GraphFormula/Derivability.lean#L47)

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
