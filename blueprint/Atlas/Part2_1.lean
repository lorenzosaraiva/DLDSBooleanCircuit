import Verso
import VersoManual
import VersoBlueprint
import DLDS.Search.Circuit.CombinedPrograms.Oracle
import DLDS.Search.Circuit.CombinedPrograms.Polynomial

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "The verification oracle" =>

%%%
number := false
%%%

:::theorem "Theorem 5.3. The verification oracle" (lean := "DLDS.Flow.Circuit.program_correct, DLDS.Flow.Circuit.oracle_xor, DLDS.Flow.Circuit.polynomial_resources")
*Theorem 5.3. The verification oracle*

For every compressed proof $`d` and every certificate $`c` that fit the

encoding, the

circuit generated from the local checks satisfies the following.

1. It flips the target exactly when the check at the selected position fails, and it returns the index unchanged and the work wires to their initial values.
2. It is built from reversible gates, so it defines a unitary operation.
3. Its number of gates and of wires is bounded by a polynomial in the size of its encoded input: the graph, its productions and the certificate.

`DLDS.Flow.Circuit.program_correct`

```
 @DLDS.Flow.Circuit.program_correct : ∀ {F : ℕ} (l : DLDS.Search.Circuit.Permitted.Layout F) (graph : Graph)
  (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (shape : Fin l.shapes.length)
  (profiles : Fin l.shapes[shape].keys.length → List DLDS.Flow.Routes.Route) (fits : l.Fits shape profiles)
  (index : Fin (2 ^ l.indexBits)),
  l.shapes.length ≤ 2 ^ l.shapeBits →
    (DLDS.Flow.Positions.positions graph).length ≤ 2 ^ l.indexBits →
      ([] :: DLDS.Search.Circuit.graphWords l.shapes[shape].graph).length ≤ 2 ^ l.wordBits →
        (∀ v ∈ graph.NODES, ∃ i, l.basis i = v.FORMULA) →
          (DLDS.Flow.Circuit.program l graph productionList).value (l.encode shape profiles fits index) =
            DLDS.Flow.Circuit.indexedFailure productionList graph
              (DLDS.Search.Circuit.Permitted.certificate l.shapes[shape].graph l.shapes[shape].keys profiles) ↑index
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/Circuit/CombinedPrograms/Oracle.lean#L85)

`DLDS.Flow.Circuit.oracle_xor`

```
 @DLDS.Flow.Circuit.oracle_xor : ∀ {F : ℕ} (l : DLDS.Search.Circuit.Permitted.Layout F) (graph : Graph)
  (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (shape : Fin l.shapes.length)
  (profiles : Fin l.shapes[shape].keys.length → List DLDS.Flow.Routes.Route) (fits : l.Fits shape profiles)
  (index : Fin (2 ^ l.indexBits)) (target : Bool),
  l.shapes.length ≤ 2 ^ l.shapeBits →
    (DLDS.Flow.Positions.positions graph).length ≤ 2 ^ l.indexBits →
      ([] :: DLDS.Search.Circuit.graphWords l.shapes[shape].graph).length ≤ 2 ^ l.wordBits →
        (∀ v ∈ graph.NODES, ∃ i, l.basis i = v.FORMULA) →
          DLDS.Search.Circuit.eval (DLDS.Flow.Circuit.program l graph productionList).oracle
              (DLDS.Search.Circuit.Permitted.inputTarget (DLDS.Flow.Circuit.program l graph productionList)
                (l.encode shape profiles fits index) target) =
            DLDS.Search.Circuit.Permitted.inputTarget (DLDS.Flow.Circuit.program l graph productionList)
              (l.encode shape profiles fits index)
              (target ^^
                DLDS.Flow.Circuit.indexedFailure productionList graph
                  (DLDS.Search.Circuit.Permitted.certificate l.shapes[shape].graph l.shapes[shape].keys profiles)
                  ↑index)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/Circuit/CombinedPrograms/Oracle.lean#L97)

`DLDS.Flow.Circuit.polynomial_resources`

```
 @DLDS.Flow.Circuit.polynomial_resources : ∀ {F : ℕ} (l : DLDS.Search.Circuit.Permitted.Layout F) (graph : Graph)
  (productionList : DLDS.Flow.ProductionRows.ProductionEntries),
  have N := DLDS.Flow.Circuit.scale l graph productionList;
  (DLDS.Flow.Circuit.program l graph productionList).code.length ≤ DLDS.Flow.Circuit.polynomial N ∧
    List.length (DLDS.Flow.Circuit.program l graph productionList).oracle ≤ 4 * DLDS.Flow.Circuit.polynomial N + 1 ∧
      (DLDS.Flow.Circuit.program l graph productionList).wires ≤
        2 * N + N ^ 3 * (1 + 2 * N) + DLDS.Flow.Circuit.polynomial N + 1
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/Circuit/CombinedPrograms/Polynomial.lean#L50)

:::
