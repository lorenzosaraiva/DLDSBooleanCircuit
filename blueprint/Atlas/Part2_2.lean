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

:::theorem "Theorem 5.5. Proof search is sound and complete" (lean := "DLDS.ProofSearch.derivable_iff_marked")
*Theorem 5.5. Proof search is sound and complete*

Every marked value of the search register gives a natural deduction derivation of the goal with no open assumption. Conversely, a formula is derivable if and only if, for some list of formulas, some number of steps and some capacity, some value of the search register is marked. It suffices to take as many steps as a proof tree of the goal has nodes.

*Proof idea.* For soundness, each occurrence that a value builds carries the tree of the instructions that produced it, and the evaluation keeps that this tree is well formed, concludes the formula of the occurrence, and has the open assumptions recorded for it. A value is marked when an occurrence of the goal with no open assumption appears, and its tree is the derivation. For completeness, a proof tree is compiled into a list of instructions by induction on the tree, with the formulas of the tree as the list of formulas, and the value obtained is marked. The compilation uses one step for each node, which gives the bound on the number of steps.

`DLDS.ProofSearch.derivable_iff_marked`

```
DLDS.ProofSearch.derivable_iff_marked : ∀ (goal : Formula),
  DLDS.NaturalDeduction.Derives [] goal ↔
    ∃ fs height K assignment, DLDS.Flow.Semantic.BranchingGrid.occurrenceMarkedB fs goal height K assignment = true
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Flow/Grid/BranchingCompleteness.lean#L573)

:::

:::theorem "Section 5.4" (lean := "DLDS.ProofSearch.LevelAssignments.readOrbit_card")
*Section 5.4*

When the search is posed directly on the grid evaluator, with $`A` values for each cell, the verdict does not depend on the cells that the evaluation does not read: an assignment that reads $`r` of the $`Nh` cells shares its verdict with exactly $`A^{Nh-r}` assignments.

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

:::theorem "Theorem 5.6. Density of marked values" (lean := "DLDS.ProofSearch.marked_density")
*Theorem 5.6. Density of marked values*

If the goal has a proof tree with $`m` nodes, take its formulas as the list and $`K=N+m`. Then for every $`h\geq m` at least $`A^{h-m}` of the $`A^{h}` values of the search register are marked.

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

:::theorem "Theorem 5.7. The proof-search oracle" (lean := "DLDS.ProofSearch.oracle_xor, DLDS.ProofSearch.polynomial_resources")
*Theorem 5.7. The proof-search oracle*

The predicate "the value of the search register is marked" is computed by a reversible circuit, generated in Lean and proved correct, whose size is bounded by a polynomial in the number of formulas, the number of steps and the capacity.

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
