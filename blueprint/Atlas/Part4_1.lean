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

:::theorem "Theorem 7.3. The generator is correct" (lean := "DLDS.NonHamiltonicity.generated_proof_iff")
*Theorem 7.3. The generator is correct*

For every graph $`G`, the generator returns a well-formed closed proof, whose hypotheses pass the check that they are hypotheses of $`\alpha_G`, if and only if $`G` has no Hamiltonian cycle.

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

:::theorem "Theorem 7.4. Dimensions of the generated proof" (lean := "DLDS.NonHamiltonicity.dimensions")
*Theorem 7.4. Dimensions of the generated proof*

For every graph on $`n` vertices, the generated proof has at most $`14(n+2)^{4}` distinct formulas and height at most $`7(n+2)^{4}+(n+3)^{2}+4`.

`DLDS.NonHamiltonicity.dimensions`

```
DLDS.NonHamiltonicity.dimensions : ∀ (edge : ℕ → ℕ → Bool) (n : ℕ),
  (DLDS.Compression.CoherentQuotient.vocabulary (DLDS.NonHamiltonicity.tree edge n)).card ≤ 14 * (n + 2) ^ 4 ∧
    (DLDS.NonHamiltonicity.tree edge n).height ≤ 7 * (n + 2) ^ 4 + (n + 3) ^ 2 + 4
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/PositionalProof/Dimensions.lean#L99)

:::
