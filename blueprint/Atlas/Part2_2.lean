import Verso
import VersoManual
import VersoBlueprint
import DLDS.Flow.Grid.BranchingCompleteness
import DLDS.ProofSearch.GridSearch.BinaryCircuit
import DLDS.ProofSearch.GridSearch.BinaryDensity
import DLDS.ProofSearch.GridSearch.BinaryResources
import DLDS.Size.Bits.AssignmentEncoding

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Proof search on the grid" =>

%%%
number := false
%%%

:::theorem "d-9b35c359f22c4d8d" (lean := "DLDS.ProofSearch.derivable_iff_marked")
Theorem 5.5 Proof search is sound and complete

`DLDS.ProofSearch.derivable_iff_marked`

```
DLDS.ProofSearch.derivable_iff_marked : ∀ (goal : Formula),
  DLDS.NaturalDeduction.Derives [] goal ↔
    ∃ fs height K assignment, DLDS.Flow.Semantic.BranchingGrid.occurrenceMarkedB fs goal height K assignment = true
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Grid/BranchingCompleteness.lean#L573)
:::

:::theorem "d-c8ccf968a941f100" (lean := "DLDS.ProofSearch.LevelAssignments.readOrbit_card")
Section 5.4

`DLDS.ProofSearch.LevelAssignments.readOrbit_card`

```
DLDS.ProofSearch.LevelAssignments.readOrbit_card : ∀ (fs : List Formula) (goal : Formula) (height : ℕ)
  (assignment : DLDS.ProofSearch.GridSearch.LevelAssignments.Counting.Assignment fs height),
  Fintype.card (DLDS.ProofSearch.GridSearch.LevelAssignments.Counting.ReadOrbit fs goal height assignment) =
    (DLDS.ProofSearch.GridSearch.InstructionAlphabet.alphabetFor fs).length ^
      (fs.length * height - DLDS.ProofSearch.GridSearch.LevelAssignments.Counting.readCount fs goal height assignment)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Size/Bits/AssignmentEncoding.lean#L105)
:::

:::theorem "d-9c18ddabcd864933" (lean := "DLDS.ProofSearch.marked_density")
Theorem 5.6 Density of marked values

`DLDS.ProofSearch.marked_density`

```
DLDS.ProofSearch.marked_density : ∀ (goal : Formula),
  DLDS.NaturalDeduction.Derives [] goal →
    ∃ tree,
      tree.wellFormedB = true ∧
        tree.conclusion = goal ∧
          tree.dependencies = [] ∧
            ∀ (h : ℕ),
              tree.nodeCount ≤ h →
                2 ^
                    (DLDS.ProofSearch.GridSearch.binaryRowWidth tree.formulas.length
                        (tree.formulas.length + tree.nodeCount) *
                      (h - tree.nodeCount)) ≤
                  Fintype.card
                    (DLDS.ProofSearch.GridSearch.BinaryFlippingRegisters tree.formulas goal h
                      (tree.formulas.length + tree.nodeCount))
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/ProofSearch/GridSearch/BinaryDensity.lean#L109)
:::

:::theorem "d-c9b230c0d0f2b2d1" (lean := "DLDS.ProofSearch.oracle_xor")
Theorem 5.7 The proof-search oracle

`DLDS.ProofSearch.oracle_xor`

```
DLDS.ProofSearch.oracle_xor : ∀ (fs : List Formula) (goal : Formula) (h K : ℕ)
  (register : DLDS.ProofSearch.GridSearch.BinaryRegister fs.length h K) (target : Bool),
  DLDS.Search.Circuit.eval (DLDS.ProofSearch.GridSearch.binaryPrefixCircuit fs goal h K)
      (DLDS.ProofSearch.GridSearch.binaryRegisterState fs goal h K register target) =
    DLDS.ProofSearch.GridSearch.binaryRegisterState fs goal h K register
      (target ^^
        DLDS.ProofSearch.GridSearch.prefixMarkedB fs goal h K (DLDS.ProofSearch.GridSearch.binaryDecode register))
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/ProofSearch/GridSearch/BinaryCircuit.lean#L59)
:::

:::theorem "d-9b9eb7f6b4fbbb11" (lean := "DLDS.ProofSearch.polynomial_resources")
Theorem 5.7 The proof-search oracle

`DLDS.ProofSearch.polynomial_resources`

```
DLDS.ProofSearch.polynomial_resources : ∀ (fs : List Formula) (goal : Formula) (h K : ℕ),
  List.length (DLDS.ProofSearch.GridSearch.binaryPrefixCircuit fs goal h K) ≤
      4 * DLDS.ProofSearch.GridSearch.binaryResourcePolynomial fs.length h K + 1 ∧
    (DLDS.ProofSearch.GridSearch.binaryPrefixProgram fs goal h K).wires ≤
      h * (3 + 3 * K + 2 * fs.length) + DLDS.ProofSearch.GridSearch.binaryResourcePolynomial fs.length h K + 1
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/ProofSearch/GridSearch/BinaryResources.lean#L59)
:::
