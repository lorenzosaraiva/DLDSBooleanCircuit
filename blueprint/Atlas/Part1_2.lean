import Verso
import VersoManual
import VersoBlueprint
import DLDS.Compression.ContractionScan.Driver
import DLDS.Compression.ContractionScan.Independence
import DLDS.Compression.ContractionScan.Sharing
import DLDS.NonHamiltonicity.RulesAlone.Acceptance

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Compressed proofs are accepted" =>

%%%
number := false
%%%

:::definition "Definition 4.3. Compression" (lean := "DLDS.Compression.compress")
*Definition 4.3. Compression*

The compressor applies the rules of horizontal compression to the encoded tree, pair by pair in the order above, and uses Flow to check what it produces. The graph that it returns is the _compressed proof_ of the tree.

`DLDS.Compression.compress`

```
DLDS.Compression.compress : DLDS.NaturalDeduction.Tree → Graph
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Driver.lean#L87)

:::

:::theorem "Theorem 4.4. The compressed proof of a closed tree is valid" (lean := "DLDS.Compression.compress_valid, DLDS.Compression.compress_eq_compressGraph, DLDS.Compression.compress_nodes_le")
*Theorem 4.4. The compressed proof of a closed tree is valid*

For every well-formed closed natural deduction tree $`t` with conclusion $`\varphi`, compression terminates on the encoding of $`t`, and the compressed proof $`d` it returns satisfies $`\mathrm{Flow}(d)` and has a root that carries $`\varphi`.

`DLDS.Compression.compress_valid`

```
DLDS.Compression.compress_valid : ∀ (t : DLDS.NaturalDeduction.Tree),
  t.wellFormedB = true →
    t.dependencies = [] →
      DLDS.Flow.Valid (DLDS.Compression.compress t) ∧
        ∃ v,
          DLDS.Compression.HorizontalCompressionInput.RootAt (DLDS.Compression.compress t) v ∧ v.FORMULA = t.conclusion
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Driver.lean#L206)

`DLDS.Compression.compress_eq_compressGraph`

```
DLDS.Compression.compress_eq_compressGraph : ∀ (t : DLDS.NaturalDeduction.Tree),
  DLDS.Compression.compress t =
    DLDS.Compression.compressGraph t.conclusion (DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph t)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Independence.lean#L62)

`DLDS.Compression.compress_nodes_le`

```
DLDS.Compression.compress_nodes_le : ∀ (t : DLDS.NaturalDeduction.Tree),
  (DLDS.Compression.compress t).NODES.length ≤
    (DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph t).NODES.length
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Driver.lean#L217)

:::

:::theorem "Section 4.3" (lean := "DLDS.Compression.compress_eq_compressRules_of_accepted, DLDS.Size.SharingFamily.compress_eq_compressRules")
*Section 4.3*

Theorem 4.5 also holds for every tree of the sharing family of Section 6.4.

`DLDS.Compression.compress_eq_compressRules_of_accepted`

```
DLDS.Compression.compress_eq_compressRules_of_accepted : ∀ (t : DLDS.NaturalDeduction.Tree),
  DLDS.Compression.accepted t (DLDS.Compression.compressRules t) = true →
    DLDS.Compression.compress t = DLDS.Compression.compressRules t
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Driver.lean#L95)

`DLDS.Size.SharingFamily.compress_eq_compressRules`

```
DLDS.Size.SharingFamily.compress_eq_compressRules : ∀ (k : ℕ),
  DLDS.Compression.compress (DLDS.Size.SharingFamily.tree k) =
    DLDS.Compression.compressRules (DLDS.Size.SharingFamily.tree k)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/ContractionScan/Sharing.lean#L126)

:::

:::theorem "Theorem 4.5. The rules preserve validity on proofs of non-Hamiltonicity" (lean := "DLDS.NonHamiltonicity.rules_accepted, DLDS.NonHamiltonicity.compress_eq_compressRules, DLDS.NonHamiltonicity.schema_rules_accepted, DLDS.NonHamiltonicity.Covering.rules_accepted")
*Theorem 4.5. The rules preserve validity on proofs of non-Hamiltonicity*

Let $`G` be a graph with no Hamiltonian cycle and $`t_G` its generated proof (Chapter 7). The graph that the rules of horizontal compression produce from $`t_G` satisfies Flow and has a root that carries $`\alpha_G`. It is the compressed proof of $`t_G`.

The same holds when the generated proof is closed over all the hypotheses of $`\alpha_G`, or of the formula $`\alpha'_G` of Section 7.4.

*Proof idea.* By induction on the merges that the rules perform. The invariant is that the tree $`t_G` can still be read inside the current graph: every occurrence of the tree has an image, every inference of the tree is an inference at the image, and each occurrence carries the sequence of edges that its derivation still has to follow. A merge changes colors, so the paths are not transported; they are read again from the edges after the merge. The case that needs the structure of the proofs of non-Hamiltonicity is the merge of two derived formulas, where the shape of $`t_G` determines which consumer each one has. The introductions that close $`t_G` are never merged, so every route that reaches the root is closed, and the image of $`t_G` gives one that does.

`DLDS.NonHamiltonicity.rules_accepted`

```
DLDS.NonHamiltonicity.rules_accepted : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph)
  [inst : DecidableRel g.edge],
  ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle g →
    ∃ t,
      DLDS.NonHamiltonicity.generate? (DLDS.NonHamiltonicity.adjacency g) g.n = some t ∧
        DLDS.Compression.accepted t (DLDS.Compression.compressRules t) = true
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/RulesAlone/Acceptance.lean#L39)

`DLDS.NonHamiltonicity.compress_eq_compressRules`

```
DLDS.NonHamiltonicity.compress_eq_compressRules : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph)
  [inst : DecidableRel g.edge],
  ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle g →
    ∀ (t : DLDS.NaturalDeduction.Tree),
      DLDS.NonHamiltonicity.generate? (DLDS.NonHamiltonicity.adjacency g) g.n = some t →
        DLDS.Compression.compress t = DLDS.Compression.compressRules t
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/RulesAlone/Acceptance.lean#L61)

`DLDS.NonHamiltonicity.schema_rules_accepted`

```
DLDS.NonHamiltonicity.schema_rules_accepted : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph)
  [inst : DecidableRel g.edge],
  ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle g →
    have t := DLDS.NonHamiltonicity.schemaTree (DLDS.NonHamiltonicity.adjacency g) g.n;
    DLDS.Compression.accepted t (DLDS.Compression.compressRules t) = true
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/RulesAlone/Acceptance.lean#L47)

`DLDS.NonHamiltonicity.Covering.rules_accepted`

```
DLDS.NonHamiltonicity.Covering.rules_accepted : ∀ (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph)
  [inst : DecidableRel g.edge],
  ¬DLDS.NonHamiltonicity.HamiltonianContext.Positional.HasHamiltonianCycle g →
    have t := DLDS.NonHamiltonicity.Covering.naiveTree (DLDS.NonHamiltonicity.adjacency g) g.n;
    DLDS.Compression.accepted t (DLDS.Compression.compressRules t) = true
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/NonHamiltonicity/RulesAlone/Acceptance.lean#L54)

:::
