import Verso
import VersoManual
import VersoBlueprint
import DLDS.NonHamiltonicity.PositionalProof.Dimensions
import DLDS.NonHamiltonicity.PositionalProof.MissingClosure

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "The generated proof" =>

%%%
number := false
%%%

:::theorem "d-8ee5c629c189619b" (lean := "DLDS.NonHamiltonicity.generated_proof_iff")
Theorem 7.3 The generator is correct

`DLDS.NonHamiltonicity.generated_proof_iff`

```
DLDS.NonHamiltonicity.generated_proof_iff : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph)
  [inst : DecidableRel g.edge],
  have b := DLDS.NonHamiltonicity.body (DLDS.NonHamiltonicity.adjacency g) g.n;
  have goal :=
    DLDS.NonHamiltonicity.HamiltonianContext.Positional.chain b.dependencies
      (DLDS.NonHamiltonicity.HamiltonianContext.Positional.q
        DLDS.NonHamiltonicity.HamiltonianContext.Positional.canonicalNames);
  (∃ t,
      DLDS.NonHamiltonicity.generate? (DLDS.NonHamiltonicity.adjacency g) g.n = some t ∧
        t.wellFormedB = true ∧
          t.dependencies = [] ∧
            t.conclusion = goal ∧
              DLDS.NonHamiltonicity.HamiltonianContext.Positional.graphCheckB (DLDS.NonHamiltonicity.dataOf g) = true ∧
                DLDS.NonHamiltonicity.HamiltonianContext.Positional.contextCheckB (DLDS.NonHamiltonicity.dataOf g)
                      b.dependencies (DLDS.NonHamiltonicity.contextWitnesses (DLDS.NonHamiltonicity.adjacency g) g.n) =
                    true ∧
                  DLDS.NaturalDeduction.Derives [] goal ∧
                    DLDS.NaturalDeduction.Derives []
                      (DLDS.NonHamiltonicity.HamiltonianContext.Positional.chain
                        (DLDS.NonHamiltonicity.schemaContext (DLDS.NonHamiltonicity.adjacency g) g.n)
                        (DLDS.NonHamiltonicity.HamiltonianContext.Positional.q
                          DLDS.NonHamiltonicity.HamiltonianContext.Positional.canonicalNames))) ↔
    ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle g
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/PositionalProof/MissingClosure.lean#L73)
:::

:::theorem "d-1c1f906e70914abb" (lean := "DLDS.NonHamiltonicity.dimensions")
Theorem 7.4 Dimensions of the generated proof

`DLDS.NonHamiltonicity.dimensions`

```
DLDS.NonHamiltonicity.dimensions : ∀ (edge : ℕ → ℕ → Bool) (n : ℕ),
  (DLDS.Compression.CoherentQuotient.vocabulary (DLDS.NonHamiltonicity.tree edge n)).card ≤ 14 * (n + 2) ^ 4 ∧
    (DLDS.NonHamiltonicity.tree edge n).height ≤ 7 * (n + 2) ^ 4 + (n + 3) ^ 2 + 4
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/PositionalProof/Dimensions.lean#L99)
:::
