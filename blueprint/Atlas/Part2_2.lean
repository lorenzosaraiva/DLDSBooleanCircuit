import Verso
import VersoManual
import VersoBlueprint
import DLDS.Search.BinarySelector
import DLDS.Search.LocalTests
import DLDS.Search.ReadingSelectors
import DLDS.Search.ReadingTests
import DLDS.Search.SelectorOracle
import DLDS.Search.StructuredCombinedOracle

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Verification and proof search · 3" =>

:::theorem "d-a61b257c0adf9e9e" (lean := "DLDS.Search.BinarySelector.rejected_binary_density")
Proposition 5.8 Failures of the combined test

`DLDS.Search.BinarySelector.rejected_binary_density`

```
 @DLDS.Search.BinarySelector.rejected_binary_density : ∀ {X : Type u_1} [inst : Fintype X] (C : X → Bool)
  (k : DLDS.Flow.Kernel) (d : Graph) (c : DLDS.Flow.Certificate),
  ¬DLDS.Flow.Certificate.Accepted k d c →
    Fintype.card (X × Fin (2 ^ DLDS.Search.BinarySelector.selectorWidth d)) ≤
      2 * (DLDS.Flow.Positions.positions d).length *
        Fintype.card { p // (C p.1 && DLDS.Search.BinarySelector.binaryTest k d c p.2) = false }
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/BinarySelector.lean#L63)
:::

:::theorem "d-a575f97a6c2d4bde" (lean := "DLDS.Search.LocalTests.accepted_iff_all_tests")
Proposition 5.8 Failures of the combined test

`DLDS.Search.LocalTests.accepted_iff_all_tests`

```
DLDS.Search.LocalTests.accepted_iff_all_tests : ∀ (k : DLDS.Flow.Kernel) (d : Graph) (c : DLDS.Flow.Certificate),
  DLDS.Flow.Certificate.Accepted k d c ↔
    (∀ (y : Fin (DLDS.Search.LocalTests.localPositions d).length), DLDS.Search.LocalTests.localTest k d c y = true) ∧
      ∀ (z : Fin (DLDS.Search.LocalTests.rootPositions d).length), DLDS.Search.LocalTests.rootTest k d c z = true
```

Axioms: `propext`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/LocalTests.lean#L66)
:::

:::theorem "d-5b074496e3f4d421" (lean := "DLDS.Search.LocalTests.valid_iff_tests")
Proposition 5.8 Failures of the combined test

`DLDS.Search.LocalTests.valid_iff_tests`

```
DLDS.Search.LocalTests.valid_iff_tests : ∀ (productionList : DLDS.Flow.ProductionList) (d : Graph),
  DLDS.Flow.ValidWith productionList d ↔
    ∃ c,
      (∀ (y : Fin (DLDS.Search.LocalTests.localPositions d).length),
          DLDS.Search.LocalTests.localTest (DLDS.Flow.ProductionRows.kernel productionList) d c y = true) ∧
        ∀ (z : Fin (DLDS.Search.LocalTests.rootPositions d).length),
          DLDS.Search.LocalTests.rootTest (DLDS.Flow.ProductionRows.kernel productionList) d c z = true
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/LocalTests.lean#L113)
:::

:::theorem "d-7b33a6814404a487" (lean := "DLDS.Search.ReadingTests.valid_all_pass")
Proposition 5.9 Readings and root checks

`DLDS.Search.ReadingTests.valid_all_pass`

```
 @DLDS.Search.ReadingTests.valid_all_pass : ∀ {productionList : DLDS.Flow.ProductionList} {d : Graph},
  DLDS.Flow.ValidWith productionList d →
    ∃ c,
      ∀ (X : Type u_1) (reading : X → DLDS.Flow.ReadingTrees.ReadingTree)
        (p :
          X ×
            Fin (DLDS.Search.LocalTests.localPositions d).length × Fin (DLDS.Search.LocalTests.rootPositions d).length),
        DLDS.Search.LocalTests.combinedTest (fun x => DLDS.Search.ReadingTests.readingTest productionList d (reading x))
            (DLDS.Search.LocalTests.localTest (DLDS.Flow.ProductionRows.kernel productionList) d c)
            (DLDS.Search.LocalTests.rootTest (DLDS.Flow.ProductionRows.kernel productionList) d c) p =
          true
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/ReadingTests.lean#L54)
:::

:::theorem "d-14552be4a2d10922" (lean := "DLDS.Search.ReadingTests.invalid_density")
Proposition 5.9 Readings and root checks

`DLDS.Search.ReadingTests.invalid_density`

```
 @DLDS.Search.ReadingTests.invalid_density : ∀ {productionList : DLDS.Flow.ProductionList} {d : Graph},
  ¬DLDS.Flow.ValidWith productionList d →
    ∀ (c : DLDS.Flow.Certificate) (X : Type u_1) [inst : Fintype X] (reading : X → DLDS.Flow.ReadingTrees.ReadingTree),
      Fintype.card
          (X ×
            Fin (DLDS.Search.LocalTests.localPositions d).length ×
              Fin (DLDS.Search.LocalTests.rootPositions d).length) ≤
        (DLDS.Flow.Positions.positions d).length *
          Fintype.card
            { p //
              DLDS.Search.LocalTests.combinedTest
                  (fun x => DLDS.Search.ReadingTests.readingTest productionList d (reading x))
                  (DLDS.Search.LocalTests.localTest (DLDS.Flow.ProductionRows.kernel productionList) d c)
                  (DLDS.Search.LocalTests.rootTest (DLDS.Flow.ProductionRows.kernel productionList) d c) p =
                false }
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/ReadingTests.lean#L65)
:::

:::theorem "d-a0ba7e83e418be8c" (lean := "DLDS.Search.ReadingTests.root_fails_iff_readings")
Proposition 5.9 Readings and root checks

`DLDS.Search.ReadingTests.root_fails_iff_readings`

```
 @DLDS.Search.ReadingTests.root_fails_iff_readings : ∀ {productionList : DLDS.Flow.ProductionList} {d : Graph}
  {c : DLDS.Flow.Certificate},
  (∀ (y : Fin (DLDS.Search.LocalTests.localPositions d).length),
      DLDS.Search.LocalTests.localTest (DLDS.Flow.ProductionRows.kernel productionList) d c y = true) →
    ∀ {v : Vertex},
      v ∈ d.NODES →
        (Graph.neighborhood.outgoing v d).isEmpty = true →
          ∀ (slot : ℕ),
            DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c
                (DLDS.Flow.Position.rootDischarge slot v) ↔
              (∃ k,
                  DLDS.Flow.ReadingTrees.vertex k = v ∧
                    DLDS.Search.ReadingTests.readingTest productionList d k = false) ∨
                ¬∃ k, DLDS.Flow.ProductionReadings.occurrenceAt productionList d v k
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/ReadingTests.lean#L114)
:::

:::theorem "d-b583bafe5c0de0d2" (lean := "DLDS.Search.SelectorOracle.oracle_xor_selector")
Proposition 5.9 Readings and root checks

`DLDS.Search.SelectorOracle.oracle_xor_selector`

```
 @DLDS.Search.SelectorOracle.oracle_xor_selector : ∀ {F : ℕ} (l : DLDS.Search.Circuit.Permitted.Layout F) (graph : Graph)
  (productionList : DLDS.Flow.ProductionList) (shape : Fin l.shapes.length)
  (profiles : Fin l.shapes[shape].keys.length → List DLDS.Flow.Routes.Route) (fits : l.Fits shape profiles)
  (index : Fin (2 ^ l.indexBits)) (target : Bool),
  l.shapes.length ≤ 2 ^ l.shapeBits →
    (DLDS.Flow.Positions.positions graph).length ≤ 2 ^ l.indexBits →
      ([] :: DLDS.Search.Circuit.graphWords l.shapes[shape].graph).length ≤ 2 ^ l.wordBits →
        (∀ v ∈ graph.NODES, ∃ i, l.basis i = v.FORMULA) →
          ∀ (width : l.indexBits = DLDS.Search.BinarySelector.selectorWidth graph),
            DLDS.Search.Circuit.eval (DLDS.Flow.Circuit.program l graph productionList).oracle
                (DLDS.Search.Circuit.Permitted.inputTarget (DLDS.Flow.Circuit.program l graph productionList)
                  (l.encode shape profiles fits index) target) =
              DLDS.Search.Circuit.Permitted.inputTarget (DLDS.Flow.Circuit.program l graph productionList)
                (l.encode shape profiles fits index)
                (target ^^
                  !DLDS.Search.BinarySelector.binaryTest (DLDS.Flow.ProductionRows.kernel productionList) graph
                      (DLDS.Search.Circuit.Permitted.certificate l.shapes[shape].graph l.shapes[shape].keys profiles)
                      (Fin.cast ⋯ index))
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/SelectorOracle.lean#L72)
:::

:::theorem "d-e0a723bbbb0f1ba7" (lean := "DLDS.Search.SelectorOracle.accepted_no_marked")
Proposition 5.9 Readings and root checks

`DLDS.Search.SelectorOracle.accepted_no_marked`

```
 @DLDS.Search.SelectorOracle.accepted_no_marked : ∀ {productionList : DLDS.Flow.ProductionList} {d : Graph}
  {c : DLDS.Flow.Certificate},
  DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) d c →
    ∀ (i : ℕ), DLDS.Flow.Circuit.indexedFailure productionList d c i = false
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/SelectorOracle.lean#L32)
:::

:::theorem "d-42bf853be2634d11" (lean := "DLDS.Search.SelectorOracle.rejected_marked_density")
Proposition 5.9 Readings and root checks

`DLDS.Search.SelectorOracle.rejected_marked_density`

```
 @DLDS.Search.SelectorOracle.rejected_marked_density : ∀ {productionList : DLDS.Flow.ProductionList} {d : Graph}
  {c : DLDS.Flow.Certificate},
  ¬DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) d c →
    2 ^ DLDS.Search.BinarySelector.selectorWidth d ≤
      2 * (DLDS.Flow.Positions.positions d).length *
        Fintype.card { i // DLDS.Flow.Circuit.indexedFailure productionList d c ↑i = true }
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/SelectorOracle.lean#L43)
:::

:::theorem "d-9aa1a83039168eb4" (lean := "DLDS.Search.ReadingSelectors.run_iff_yields")
Proposition 5.10 The reading oracle

`DLDS.Search.ReadingSelectors.run_iff_yields`

```
 @DLDS.Search.ReadingSelectors.run_iff_yields : ∀ {productionList : DLDS.Flow.ProductionList} {d : Graph} {v : Vertex}
  {r : DLDS.Flow.Routes.Route},
  (∃ s, DLDS.Search.ReadingSelectors.run productionList d s = some (v, r)) ↔
    ∃ k, DLDS.Flow.ReadingTrees.vertex k = v ∧ DLDS.Flow.ProductionReadings.Yields productionList d k r
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/ReadingSelectors.lean#L223)
:::

:::theorem "d-00aca436aa47ba9a" (lean := "DLDS.Search.SelectorRegister.valid_register_clear")
Proposition 5.10 The reading oracle

`DLDS.Search.SelectorRegister.valid_register_clear`

```
 @DLDS.Search.SelectorRegister.valid_register_clear : ∀ {d : Graph},
  DLDS.Flow.Valid d →
    ∀ (h w : ℕ) (bits : DLDS.Search.Circuit.Bits),
      DLDS.Search.SelectorRegister.markedRegister (DLDS.Flow.productions d) d h w bits = false
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/StructuredCombinedOracle.lean#L9)
:::

:::theorem "d-1a03df933b5dabf3" (lean := "DLDS.Search.SelectorRegister.invalid_iff_marked")
Proposition 5.10 The reading oracle

`DLDS.Search.SelectorRegister.invalid_iff_marked`

```
 @DLDS.Search.SelectorRegister.invalid_iff_marked : ∀ {d : Graph} {w : ℕ},
  DLDS.Flow.Domain d →
    DLDS.Flow.UnitLevels d →
      (∀ v ∈ d.NODES,
          (Graph.neighborhood.outgoing v d).isEmpty = true →
            ∃ s r, DLDS.Search.ReadingSelectors.run (DLDS.Flow.productions d) d s = some (v, r)) →
        DLDS.Search.ReadingSelectors.indexBound (DLDS.Flow.productions d) ≤ 2 ^ w →
          (¬DLDS.Flow.Valid d ↔
            ∃ bits,
              DLDS.Search.SelectorRegister.markedRegister (DLDS.Flow.productions d) d (DLDS.Flow.Routes.stdFuel d) w
                  bits =
                true)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/StructuredCombinedOracle.lean#L13)
:::
