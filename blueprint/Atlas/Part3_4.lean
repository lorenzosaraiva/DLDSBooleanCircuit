import Verso
import VersoManual
import VersoBlueprint
import DLDS.Compression.CompactForm.Bits
import DLDS.Compression.ContractionScan.Certificate
import DLDS.NaturalDeduction.Ordinary.RootedSupport

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Certificates and dag-like proofs" =>

%%%
number := false
%%%

:::theorem "Section 6.5" (lean := "DLDS.Compression.compress_compact_bit_bound, DLDS.Compression.compress_compact_checker_bound")
*Section 6.5*

The length of a compressed proof written out with its certificate, and the number of steps of the checker on the two, are bounded in terms of the graph and of the number of routes that the certificate stores.

`DLDS.Compression.compress_compact_bit_bound`

```
DLDS.Compression.compress_compact_bit_bound : ∀ (t : DLDS.NaturalDeduction.Tree),
  t.wellFormedB = true →
    t.dependencies = [] →
      have d := DLDS.Compression.compressCompact t;
      have c := DLDS.Size.SharingFamily.graphCertificate d;
      DLDS.Size.graphCertificateBits d c ≤
        DLDS.Size.CompactProof.packageBits d.NODES.length d.EDGES.length d.PATHS.length (DLDS.Flow.FlowSize.wordTotal d)
          (DLDS.Size.CompactProof.largestFormula d) (DLDS.Size.routeCount c)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/CompactForm/Bits.lean#L244)

`DLDS.Compression.compress_compact_checker_bound`

```
DLDS.Compression.compress_compact_checker_bound : ∀ (t : DLDS.NaturalDeduction.Tree),
  t.wellFormedB = true →
    t.dependencies = [] →
      have d := DLDS.Compression.compressCompact t;
      have c := DLDS.Size.SharingFamily.graphCertificate d;
      have S :=
        DLDS.Size.CompactProof.packageBits d.NODES.length d.EDGES.length d.PATHS.length (DLDS.Flow.FlowSize.wordTotal d)
          (DLDS.Size.CompactProof.largestFormula d) (DLDS.Size.routeCount c);
      (DLDS.Flow.verifyRun t.conclusion
            (DLDS.Encoding.encode { graph := d, productionList := DLDS.Flow.productions d, certificate := c })).2 ≤
        DLDS.Flow.receiverBudget (1 + S + DLDS.Size.productionBitBound S + S)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/CompactForm/Bits.lean#L298)

:::

:::theorem "Theorem 6.10. An accepted package yields a dag-like proof" (lean := "DLDS.Size.DagProof.of_package, DLDS.Size.DagProof.route_lower_bound, DLDS.Compression.compress_rooted_deduction")
*Theorem 6.10. An accepted package yields a dag-like proof*

If a package for a formula $`\varphi` is accepted and its certificate stores $`R` routes, then $`\varphi` has a dag-like natural deduction proof with at most $`1+R\,(5+5R)` lines. Consequently, if every dag-like proof of $`\varphi` has at least $`L` lines, every accepted certificate for $`\varphi` stores at least $`\sqrt{L/11}-1` routes.

`DLDS.Size.DagProof.of_package`

```
 @DLDS.Size.DagProof.of_package : ∀ {goal : Formula} {pkg : Package},
  DLDS.Flow.verifyGoal goal (DLDS.Encoding.encode pkg) = true →
    ∃ rows root,
      DLDS.Size.OrdinaryDeduction.RootedAt goal rows root ∧
        (DLDS.Size.OrdinaryDeduction.cone rows root).card ≤
          1 + DLDS.Size.routeCount pkg.certificate * (5 + 5 * DLDS.Size.routeCount pkg.certificate)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NaturalDeduction/Ordinary/RootedSupport.lean#L198)

`DLDS.Size.DagProof.route_lower_bound`

```
 @DLDS.Size.DagProof.route_lower_bound : ∀ {g : Formula} {p : Package} {L : ℕ},
  DLDS.Size.OrdinaryDeduction.RootedLowerBound g L →
    DLDS.Size.Witness.verifyGoal g (DLDS.Encoding.encode p) = true ∨
        DLDS.Flow.verifyGoal g (DLDS.Encoding.encode p) = true →
      L ≤ 11 * (DLDS.Size.routeCount p.certificate + 1) ^ 2
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NaturalDeduction/Ordinary/RootedSupport.lean#L226)

`DLDS.Compression.compress_rooted_deduction`

```
DLDS.Compression.compress_rooted_deduction : ∀ (t : DLDS.NaturalDeduction.Tree),
  t.wellFormedB = true →
    t.dependencies = [] →
      have r := DLDS.Size.routeCount (DLDS.Size.SharingFamily.graphCertificate (DLDS.Compression.compress t));
      ∃ rows root,
        DLDS.Size.OrdinaryDeduction.RootedAt t.conclusion rows root ∧
          (DLDS.Size.OrdinaryDeduction.cone rows root).card ≤ 1 + r * (5 + 5 * r)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Certificate.lean#L125)

:::
