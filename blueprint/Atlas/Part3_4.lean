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

:::theorem "d-b6903c697f514f9d" (lean := "DLDS.Compression.compress_compact_bit_bound")
Section 6.5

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
:::

:::theorem "d-1f00736ca66405ac" (lean := "DLDS.Compression.compress_compact_checker_bound")
Section 6.5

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

:::theorem "d-d29570cf9fa1a0f7" (lean := "DLDS.Size.DagProof.of_package")
Theorem 6.10 An accepted package yields a dag-like proof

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
:::

:::theorem "d-5e80db7d3a164d31" (lean := "DLDS.Size.DagProof.route_lower_bound")
Theorem 6.10 An accepted package yields a dag-like proof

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
:::

:::theorem "d-5a22f9a757574d7d" (lean := "DLDS.Compression.compress_rooted_deduction")
Theorem 6.10 An accepted package yields a dag-like proof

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
