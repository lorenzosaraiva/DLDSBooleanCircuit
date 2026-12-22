import Verso
import VersoManual
import VersoBlueprint
import DLDS.Search.BinarySelector
import DLDS.Search.LocalTests
import DLDS.Search.ReadingCellCost
import DLDS.Search.ReadingComponent
import DLDS.Search.ReadingSelectors
import DLDS.Search.ReadingTests
import DLDS.Search.RouteTests
import DLDS.Search.SelectorOracle
import DLDS.Search.StructuredCombinedOracle

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Readings and positions" =>

%%%
number := false
%%%

:::theorem "d-8d7b4e619345693d" (lean := "DLDS.Search.LocalTests.accepted_combined")
Proposition 5.8 Failures of the combined test

`DLDS.Search.LocalTests.accepted_combined`

```
 @DLDS.Search.LocalTests.accepted_combined : ∀ {X : Type u_1} (C : X → Bool) (k : DLDS.Flow.Kernel) (d : Graph)
  (c : DLDS.Flow.Certificate),
  DLDS.Flow.Certificate.Accepted k d c →
    ∀
      (p :
        X × Fin (DLDS.Search.LocalTests.localPositions d).length × Fin (DLDS.Search.LocalTests.rootPositions d).length),
      DLDS.Search.LocalTests.combinedTest C (DLDS.Search.LocalTests.localTest k d c)
          (DLDS.Search.LocalTests.rootTest k d c) p =
        C p.1
```

Axioms: `propext`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/LocalTests.lean#L105)
:::

:::theorem "d-edc8aba633126678" (lean := "DLDS.Search.LocalTests.rejected_density")
Proposition 5.8 Failures of the combined test

`DLDS.Search.LocalTests.rejected_density`

```
 @DLDS.Search.LocalTests.rejected_density : ∀ {X : Type u_1} [inst : Fintype X] (C : X → Bool) (k : DLDS.Flow.Kernel)
  (d : Graph) (c : DLDS.Flow.Certificate),
  ¬DLDS.Flow.Certificate.Accepted k d c →
    Fintype.card
        (X ×
          Fin (DLDS.Search.LocalTests.localPositions d).length × Fin (DLDS.Search.LocalTests.rootPositions d).length) ≤
      (DLDS.Flow.Positions.positions d).length *
        Fintype.card
          { p //
            DLDS.Search.LocalTests.combinedTest C (DLDS.Search.LocalTests.localTest k d c)
                (DLDS.Search.LocalTests.rootTest k d c) p =
              false }
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/LocalTests.lean#L85)
:::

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

:::theorem "d-81f0f59370672093" (lean := "DLDS.Search.LocalTests.elim_bits")
Section 5.5, dependency bits

`DLDS.Search.LocalTests.elim_bits`

```
 @DLDS.Search.LocalTests.elim_bits : ∀ {ι : Type} (s : DLDS.Flow.ProductionFlow.Spec ι)
  (prior : ι → List DLDS.Flow.Routes.Route) (p : ι) {major minor : DLDS.Flow.ProductionFlow.Use ι}
  {seeds : List (DLDS.Flow.ProductionFlow.Seed ι)},
  s.rule p = DLDS.Flow.ProductionFlow.Rule.elim major minor seeds →
    ∀ r ∈ DLDS.Flow.ProductionFlow.step s prior p,
      ∃ rM ∈ prior major.port,
        ∃ rm ∈ prior minor.port,
          (∃ tail,
              DLDS.Flow.ProductionFlow.cross major rM = some tail ∧
                DLDS.Flow.ProductionFlow.cross minor rm = some tail) ∧
            ∀ (H : Formula),
              DLDS.Search.LocalTests.depBit H r.1 =
                (DLDS.Search.LocalTests.depBit H rm.1 || DLDS.Search.LocalTests.depBit H rM.1)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/LocalTests.lean#L142)
:::

:::theorem "d-e663af46d7511dbf" (lean := "DLDS.Search.RouteTests.valid_iff_route_tests")
Section 5.5, route tests

`DLDS.Search.RouteTests.valid_iff_route_tests`

```
DLDS.Search.RouteTests.valid_iff_route_tests : ∀ (productionList : DLDS.Flow.ProductionList) (d : Graph),
  DLDS.Flow.ValidWith productionList d ↔
    ∃ c source target, ∀ t ∈ DLDS.Search.RouteTests.routeTests d productionList c source target, t = true
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/RouteTests.lean#L392)
:::

:::theorem "d-345cffc708a97445" (lean := "DLDS.Search.RouteTests.produced_congr")
Section 5.5, route tests

`DLDS.Search.RouteTests.produced_congr`

```
DLDS.Search.RouteTests.produced_congr : ∀ (productionList : DLDS.Flow.ProductionList) (c c' : DLDS.Flow.Certificate)
  (v : Vertex) (o : DLDS.Search.RouteTests.Origin),
  c.graph = c'.graph →
    (∀ (u : Vertex) (p : DLDS.Flow.ProductionRows.Production),
        productionList[o.entry]? = some (u, p) →
          match p with
          | DLDS.Flow.ProductionFlow.Rule.hyp uses => True
          | DLDS.Flow.ProductionFlow.Rule.intro discharge a reseed =>
            (c.row a.port)[o.major]? = (c'.row a.port)[o.major]?
          | DLDS.Flow.ProductionFlow.Rule.elim a b reseed =>
            (c.row a.port)[o.major]? = (c'.row a.port)[o.major]? ∧
              (c.row b.port)[o.minor]? = (c'.row b.port)[o.minor]?) →
      DLDS.Search.RouteTests.produced productionList c v o = DLDS.Search.RouteTests.produced productionList c' v o
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/RouteTests.lean#L239)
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

:::theorem "d-df04c1f1b0f28c95" (lean := "DLDS.Search.ReadingOracle.reading_component_correct")
Proposition 5.10 The reading oracle

`DLDS.Search.ReadingOracle.reading_component_correct`

```
 @DLDS.Search.ReadingOracle.reading_component_correct : ∀ {n F I : ℕ} (basis : Fin F → Formula) (d : Graph) (h w : ℕ)
  (wires : Fin (DLDS.Search.SelectorRegister.registerWidth h w) → Fin n),
  ([] :: DLDS.Search.Circuit.graphWords d).length ≤ 2 ^ I →
    (∀ (v : Vertex) (p : DLDS.Flow.ProductionRows.Production),
        (v, p) ∈ DLDS.Flow.productions d → ∃ a, basis a = v.FORMULA) →
      ∀ (state : DLDS.Search.Circuit.Bits),
        (DLDS.Search.ReadingOracle.structuredComponent basis d (DLDS.Flow.productions d) h w wires).Correct state
          (DLDS.Search.SelectorRegister.markedRegister (DLDS.Flow.productions d) d h w fun i =>
            DLDS.Search.ReadingOracle.linkValue state (DLDS.Search.ReadingOracle.inputLink wires i))
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/ReadingComponent.lean#L14)
:::

:::theorem "d-91a7722d77bc3e86" (lean := "DLDS.Search.ReadingOracle.reading_cell_bound")
Proposition 5.10 The reading oracle

`DLDS.Search.ReadingOracle.reading_cell_bound`

```
 @DLDS.Search.ReadingOracle.reading_cell_bound : ∀ {n F I : ℕ} (basis : Fin F → Formula) (d : Graph) (h w : ℕ)
  (wires : Fin (DLDS.Search.SelectorRegister.registerWidth h w) → Fin n),
  have t := DLDS.Flow.productions d;
  (DLDS.Search.ReadingOracle.structuredComponent basis d t h w wires).program.code.length ≤
    (2 ^ h - 1) *
        DLDS.Search.ReadingOracle.cellAllowance (List.length t) (DLDS.Search.ReadingOracle.productionListSlotCount t) F
          I w +
      if h = 0 then 1 else 0
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/ReadingComponent.lean#L39)
:::

:::theorem "d-6d450fafbc333c50" (lean := "DLDS.Search.ReadingOracle.allowance_le_slot_polynomial")
Proposition 5.10 The reading oracle

`DLDS.Search.ReadingOracle.allowance_le_slot_polynomial`

```
DLDS.Search.ReadingOracle.allowance_le_slot_polynomial : ∀ (T S F I w : ℕ),
  DLDS.Search.ReadingOracle.cellAllowance T S F I w ≤ DLDS.Search.ReadingOracle.slotPolynomial T S F w (2 ^ I)
```

Axioms: `propext`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/ReadingCellCost.lean#L178)
:::

:::theorem "d-34d925ef4bd0b7fc" (lean := "DLDS.Search.ReadingOracle.combined_xor")
Proposition 5.10 The reading oracle

`DLDS.Search.ReadingOracle.combined_xor`

```
 @DLDS.Search.ReadingOracle.combined_xor : ∀ {F : ℕ} (l : DLDS.Search.Circuit.Permitted.Layout F) (graph : Graph)
  (h w : ℕ) (shape : Fin l.shapes.length) (profiles : Fin l.shapes[shape].keys.length → List DLDS.Flow.Routes.Route)
  (fits : l.Fits shape profiles) (index : Fin (2 ^ l.indexBits)) (target : Bool),
  l.shapes.length ≤ 2 ^ l.shapeBits →
    (DLDS.Flow.Positions.positions graph).length ≤ 2 ^ l.indexBits →
      ([] :: DLDS.Search.Circuit.graphWords l.shapes[shape].graph).length ≤ 2 ^ l.wordBits →
        (∀ v ∈ graph.NODES, ∃ i, l.basis i = v.FORMULA) →
          ([] :: DLDS.Search.Circuit.graphWords graph).length ≤ 2 ^ l.wordBits →
            (∀ (v : Vertex) (p : DLDS.Flow.ProductionRows.Production),
                (v, p) ∈ DLDS.Flow.productions graph → ∃ a, l.basis a = v.FORMULA) →
              ∀ (data : DLDS.Search.Circuit.Bits),
                (∀ i < l.inputs, data i = l.encode shape profiles fits index i) →
                  have reading :=
                    DLDS.Search.ReadingOracle.structuredComponent l.basis graph (DLDS.Flow.productions graph) h w
                      (DLDS.Search.ReadingOracle.suffixWires l.inputs (DLDS.Search.SelectorRegister.registerWidth h w));
                  have prog := DLDS.Search.CombinedOracle.combinedProgram l graph (DLDS.Flow.productions graph) reading;
                  DLDS.Search.Circuit.eval prog.oracle (DLDS.Search.Circuit.Permitted.inputTarget prog data target) =
                    DLDS.Search.Circuit.Permitted.inputTarget prog data
                      (target ^^
                        ((DLDS.Search.SelectorRegister.markedRegister (DLDS.Flow.productions graph) graph h w fun i =>
                            data (l.inputs + i)) ||
                          DLDS.Flow.Circuit.indexedFailure (DLDS.Flow.productions graph) graph
                            (DLDS.Search.Circuit.Permitted.certificate l.shapes[shape].graph l.shapes[shape].keys
                              profiles)
                            ↑index))
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/ReadingComponent.lean#L22)
:::

:::theorem "d-40f981359fe25a4a" (lean := "DLDS.Search.ReadingOracle.structured_valid_identity")
Proposition 5.10 The reading oracle

`DLDS.Search.ReadingOracle.structured_valid_identity`

```
 @DLDS.Search.ReadingOracle.structured_valid_identity : ∀ {F : ℕ} (l : DLDS.Search.Circuit.Permitted.Layout F)
  (graph : Graph) (productionList : DLDS.Flow.ProductionList) (h w : ℕ) (shape : Fin l.shapes.length)
  (profiles : Fin l.shapes[shape].keys.length → List DLDS.Flow.Routes.Route) (fits : l.Fits shape profiles)
  (index : Fin (2 ^ l.indexBits)) (target : Bool),
  l.shapes.length ≤ 2 ^ l.shapeBits →
    (DLDS.Flow.Positions.positions graph).length ≤ 2 ^ l.indexBits →
      ([] :: DLDS.Search.Circuit.graphWords l.shapes[shape].graph).length ≤ 2 ^ l.wordBits →
        (∀ v ∈ graph.NODES, ∃ i, l.basis i = v.FORMULA) →
          ([] :: DLDS.Search.Circuit.graphWords graph).length ≤ 2 ^ l.wordBits →
            (∀ (v : Vertex) (p : DLDS.Flow.ProductionRows.Production),
                (v, p) ∈ productionList → ∃ a, l.basis a = v.FORMULA) →
              ∀ (data : DLDS.Search.Circuit.Bits),
                (∀ i < l.inputs, data i = l.encode shape profiles fits index i) →
                  DLDS.Flow.ValidWith productionList graph →
                    DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) graph
                        (DLDS.Search.Circuit.Permitted.certificate l.shapes[shape].graph l.shapes[shape].keys
                          profiles) →
                      have reading :=
                        DLDS.Search.ReadingOracle.structuredComponent l.basis graph productionList h w
                          (DLDS.Search.ReadingOracle.suffixWires l.inputs
                            (DLDS.Search.SelectorRegister.registerWidth h w));
                      have prog := DLDS.Search.CombinedOracle.combinedProgram l graph productionList reading;
                      DLDS.Search.Circuit.eval prog.oracle
                          (DLDS.Search.Circuit.Permitted.inputTarget prog data target) =
                        DLDS.Search.Circuit.Permitted.inputTarget prog data target
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/StructuredCombinedOracle.lean#L50)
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

:::theorem "d-e4f097a4817c6310" (lean := "DLDS.Search.LocalTests.intro_bits")
Section 5.5, dependency bits

`DLDS.Search.LocalTests.intro_bits`

```
 @DLDS.Search.LocalTests.intro_bits : ∀ {ι : Type} (s : DLDS.Flow.ProductionFlow.Spec ι)
  (prior : ι → List DLDS.Flow.Routes.Route) (p : ι) {a : Formula} {u : DLDS.Flow.ProductionFlow.Use ι}
  {seeds : List (DLDS.Flow.ProductionFlow.Seed ι)},
  s.rule p = DLDS.Flow.ProductionFlow.Rule.intro a u seeds →
    ∀ r ∈ DLDS.Flow.ProductionFlow.step s prior p,
      ∃ r0 ∈ prior u.port,
        (DLDS.Flow.ProductionFlow.cross u r0).isSome = true ∧
          ∀ (H : Formula),
            DLDS.Search.LocalTests.depBit H r.1 = (DLDS.Search.LocalTests.depBit H r0.1 && decide (H ≠ a))
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/LocalTests.lean#L126)
:::

:::theorem "d-97040bcf588826a5" (lean := "DLDS.Search.LocalTests.passing_row_bits")
Section 5.5, dependency bits

`DLDS.Search.LocalTests.passing_row_bits`

```
DLDS.Search.LocalTests.passing_row_bits : ∀ (productionList : DLDS.Flow.ProductionList) (c : DLDS.Flow.Certificate)
  (v : Vertex),
  c.row v = DLDS.Flow.Certificate.expectedRow (DLDS.Flow.ProductionRows.kernel productionList) c v →
    ∀ r ∈ c.row v,
      ∃ entry ∈ productionList,
        (entry.1 == v) = true ∧
          DLDS.Flow.ProductionRows.authorizedB c.graph v entry.2 = true ∧
            match entry.2 with
            | DLDS.Flow.ProductionFlow.Rule.hyp uses =>
              ∀ (H : Formula), DLDS.Search.LocalTests.depBit H r.1 = decide (H = v.FORMULA)
            | DLDS.Flow.ProductionFlow.Rule.intro a u reseed =>
              ∃ r0 ∈ c.row u.port,
                ∀ (H : Formula),
                  DLDS.Search.LocalTests.depBit H r.1 = (DLDS.Search.LocalTests.depBit H r0.1 && decide (H ≠ a))
            | DLDS.Flow.ProductionFlow.Rule.elim major minor reseed =>
              ∃ rM ∈ c.row major.port,
                ∃ rm ∈ c.row minor.port,
                  ∀ (H : Formula),
                    DLDS.Search.LocalTests.depBit H r.1 =
                      (DLDS.Search.LocalTests.depBit H rm.1 || DLDS.Search.LocalTests.depBit H rM.1)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/LocalTests.lean#L170)
:::

:::theorem "d-9a1168cfe7dde884" (lean := "DLDS.Search.LocalTests.bit_mismatch_fails")
Section 5.5, dependency bits

`DLDS.Search.LocalTests.bit_mismatch_fails`

```
DLDS.Search.LocalTests.bit_mismatch_fails : ∀ (productionList : DLDS.Flow.ProductionList) (c : DLDS.Flow.Certificate)
  (v : Vertex),
  (∃ r ∈ c.row v,
      ¬∃ entry ∈ productionList,
          (entry.1 == v) = true ∧
            DLDS.Flow.ProductionRows.authorizedB c.graph v entry.2 = true ∧
              DLDS.Search.LocalTests.ruleBits c v r entry.2) →
    ∀ (d : Graph) (slot : ℕ),
      DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c
        (DLDS.Flow.Position.productionRow slot v)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/LocalTests.lean#L195)
:::

:::theorem "d-f678136029ad71c0" (lean := "DLDS.Search.LocalTests.single_elim_three_bits")
Section 5.5, dependency bits

`DLDS.Search.LocalTests.single_elim_three_bits`

```
DLDS.Search.LocalTests.single_elim_three_bits : ∀ (productionList : DLDS.Flow.ProductionList)
  (c : DLDS.Flow.Certificate) (v : Vertex) (major minor : DLDS.Flow.ProductionFlow.Use Vertex)
  (seeds : List (DLDS.Flow.ProductionFlow.Seed Vertex)) (rM rm : DLDS.Flow.Routes.Route),
  List.filter (fun e => e.1 == v) productionList = [(v, DLDS.Flow.ProductionFlow.Rule.elim major minor seeds)] →
    c.row major.port = [rM] →
      c.row minor.port = [rm] →
        c.row v = DLDS.Flow.Certificate.expectedRow (DLDS.Flow.ProductionRows.kernel productionList) c v →
          ∀ r ∈ c.row v,
            ∀ (H : Formula),
              DLDS.Search.LocalTests.depBit H r.1 =
                (DLDS.Search.LocalTests.depBit H rm.1 || DLDS.Search.LocalTests.depBit H rM.1)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/LocalTests.lean#L210)
:::

:::theorem "d-dcfd62a3a89b92f3" (lean := "DLDS.Search.RouteTests.route_tests_iff")
Section 5.5, route tests

`DLDS.Search.RouteTests.route_tests_iff`

```
DLDS.Search.RouteTests.route_tests_iff : ∀ (d : Graph) (productionList : DLDS.Flow.ProductionList)
  (c : DLDS.Flow.Certificate),
  (∃ source target, ∀ t ∈ DLDS.Search.RouteTests.routeTests d productionList c source target, t = true) ↔
    DLDS.Flow.Certificate.Formed d c ∧
      DLDS.Flow.wellFormedB d = true ∧
        (∀ v ∈ d.NODES,
            ¬DLDS.Flow.ProductionValidity.ExtraProductionRoute productionList c v ∧
              ¬DLDS.Flow.ProductionValidity.MissingProductionRoute productionList c v) ∧
          DLDS.Flow.Certificate.RootsClosed d c
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/RouteTests.lean#L340)
:::

:::theorem "d-fda3a0e5314ace0a" (lean := "DLDS.Search.RouteTests.sourceTest_elim_iff")
Section 5.5, route tests

`DLDS.Search.RouteTests.sourceTest_elim_iff`

```
DLDS.Search.RouteTests.sourceTest_elim_iff : ∀ (productionList : DLDS.Flow.ProductionList) (c : DLDS.Flow.Certificate)
  (source : Vertex → ℕ → DLDS.Search.RouteTests.Origin) (v : Vertex) (a : ℕ) (r : DLDS.Flow.Routes.Route)
  (u z : DLDS.Flow.ProductionFlow.Use Vertex) (seeds : List (DLDS.Flow.ProductionFlow.Seed Vertex)),
  (c.row v)[a]? = some r →
    productionList[(source v a).entry]? = some (v, DLDS.Flow.ProductionFlow.Rule.elim u z seeds) →
      (DLDS.Search.RouteTests.sourceTest productionList c source v a = true ↔
        DLDS.Flow.ProductionRows.authorizedB c.graph v (DLDS.Flow.ProductionFlow.Rule.elim u z seeds) = true ∧
          ∃ x y t,
            (c.row u.port)[(source v a).major]? = some x ∧
              (c.row z.port)[(source v a).minor]? = some y ∧
                DLDS.Flow.ProductionFlow.cross u x = some t ∧
                  DLDS.Flow.ProductionFlow.cross z y = some t ∧
                    (DLDS.Flow.ProductionFlow.continuations (u.colour == 0 && z.colour == 0) t
                            seeds)[(source v a).word]? =
                        some r.2 ∧
                      DLDS.Flow.Routes.CanonicalDep r.1 ∧
                        ∀ (H : Formula),
                          DLDS.Search.LocalTests.depBit H r.1 =
                            (DLDS.Search.LocalTests.depBit H y.1 || DLDS.Search.LocalTests.depBit H x.1))
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/RouteTests.lean#L280)
:::

:::theorem "d-5d6af0955bfc2000" (lean := "DLDS.Search.RouteTests.route_tests_density")
Section 5.5, route tests

`DLDS.Search.RouteTests.route_tests_density`

```
 @DLDS.Search.RouteTests.route_tests_density : ∀ {X : Type u_1} [inst : Fintype X] (C : X → Bool) (d : Graph)
  (productionList : DLDS.Flow.ProductionList) (c : DLDS.Flow.Certificate)
  (source : Vertex → ℕ → DLDS.Search.RouteTests.Origin) (target : Vertex → DLDS.Search.RouteTests.Origin → ℕ),
  (∃ t ∈ DLDS.Search.RouteTests.routeTests d productionList c source target, t = false) →
    have tests := DLDS.Search.RouteTests.routeTests d productionList c source target;
    Fintype.card (X × Fin tests.length) ≤ tests.length * Fintype.card { p // (C p.1 && tests.get p.2) = false }
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/RouteTests.lean#L420)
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
