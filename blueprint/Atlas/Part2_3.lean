import Verso
import VersoManual
import VersoBlueprint
import DLDS.Search.ReadingCellCost
import DLDS.Search.ReadingComponent
import DLDS.Search.StructuredCombinedOracle
import DLDS.Size.Cost.CombinedRoutesComplete

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Verification and proof search · 4" =>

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

:::theorem "d-6d4ae25631c2267a" (lean := "DLDS.Flow.Costed.checker_bound")
Proposition 5.11 Checking is polynomial in what is supplied

`DLDS.Flow.Costed.checker_bound`

```
DLDS.Flow.Costed.checker_bound : ∀ (p : Package),
  (DLDS.Flow.Costed.checkerRun false p).2 ≤ DLDS.Size.CheckerCost.checkerBudget (DLDS.Encoding.BitCost.Cost.package p)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Size/Cost/CombinedRoutesComplete.lean#L32)
:::
