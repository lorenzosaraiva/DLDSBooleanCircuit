import DLDS.Flow.Certificate.MixedPositions
import DLDS.Search.Circuit.Permitted.Layout
import DLDS.Search.Circuit.Permitted.PositionCompiler
import DLDS.Search.Circuit.Permitted.Selection


open DLDS.Flow.Routes DLDS.Flow.Certificate DLDS.Search.Circuit DLDS.Search.Circuit.Permitted
namespace DLDS.Flow.Circuit


def positionComponent {n F I : Nat} (basis : Fin F → Formula) (graph metadata : Graph)
    (keys : List Vertex) (productionList : DLDS.Flow.ProductionRows.ProductionEntries)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) : _root_.DLDS.Search.AuthorizedPositions.Position → Component n
  | .structuralDomain => .ofExpr (.constant (_root_.DLDS.Flow.wellFormedB graph))
  | p => DLDS.Search.Circuit.Permitted.positionComponent basis graph metadata keys productionList inputs p

theorem positionComponent_correct {n F I : Nat} (basis : Fin F → Formula)
    (graph metadata : Graph) (keys : List Vertex) (productionList : DLDS.Flow.ProductionRows.ProductionEntries)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (c : _root_.DLDS.Flow.Certificate) (state : DLDS.Search.Circuit.Bits)
    (sameGraph : c.graph = metadata) (sameKeys : c.rows.map Prod.fst = keys)
    (capacity : ([]::graphWords metadata).length ≤ 2^I)
    (encoded : ∀ v, Encodes basis (graphWords metadata) state (inputs v) (_root_.DLDS.Flow.Certificate.row c v))
    (position : _root_.DLDS.Search.AuthorizedPositions.Position)
    (supported : ∀ slot v, position = .productionRow slot v → ∃ i, basis i = v.FORMULA) :
    (positionComponent basis graph metadata keys productionList inputs position).Correct state
      (DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel productionList) graph c position) := by
  have prior := DLDS.Search.Circuit.Permitted.positionComponent_correct basis graph metadata keys productionList inputs c state
    sameGraph sameKeys capacity encoded position supported
  cases position with
  | structuralDomain => exact DLDS.Search.Circuit.Permitted.Component.ofExpr_correct _ state
  | graphIdentity | rowKeyOrder | productionRow slot v | rootDischarge slot v => exact prior

def component {F} (l : Layout F) (graph : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries) : Component l.inputs :=
  selectComponent l.shapeWires (List.ofFn fun shape : Fin l.shapes.length =>
    selectComponent l.indexWires ((DLDS.Flow.Positions.positions graph).map fun position =>
      (positionComponent l.basis graph l.shapes[shape].graph l.shapes[shape].keys productionList (l.bank shape) position).not))

def program {F} (l : Layout F) (graph : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries) :=
  (component l graph productionList).program

def indexedFailure (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (graph : Graph) (c : _root_.DLDS.Flow.Certificate) (index : Nat) : Bool :=
  ((DLDS.Flow.Positions.positions graph).map fun p =>
    !(DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel productionList) graph c p)).getD index false

theorem component_correct {F} (l : Layout F) (graph : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries)
    (shape profiles fits index)
    (sc : l.shapes.length ≤ 2^l.shapeBits)
    (ic : (DLDS.Flow.Positions.positions graph).length ≤ 2^l.indexBits)
    (wc : ([]::graphWords l.shapes[shape].graph).length ≤ 2^l.wordBits)
    (support : ∀ v ∈ graph.NODES, ∃ i, l.basis i = v.FORMULA) :
    (component l graph productionList).Correct (l.encode shape profiles fits index)
      (indexedFailure productionList graph (certificate l.shapes[shape].graph l.shapes[shape].keys profiles) index.val) := by
  let c := certificate l.shapes[shape].graph l.shapes[shape].keys profiles
  let state := l.encode shape profiles fits index
  let answers := List.replicate l.shapes.length (indexedFailure productionList graph c index.val)
  have outer := selectComponent_correct l.shapeWires
    (List.ofFn fun j : Fin l.shapes.length => selectComponent l.indexWires
      ((DLDS.Flow.Positions.positions graph).map fun p =>
        (positionComponent l.basis graph l.shapes[j].graph l.shapes[j].keys productionList (l.bank j) p).not))
    answers state ⟨shape.val,lt_of_lt_of_le shape.isLt sc⟩
    (by simp [answers]) (by simpa using sc) (l.encode_shape shape profiles fits index) ?_
  · simpa [component,selectedFlag,answers,List.getD_eq_getElem?_getD,shape.isLt,c,state] using outer
  intro j same
  have equalIndex : j = ⟨shape.val,by simpa using shape.isLt⟩ := Fin.ext same.symm
  subst j
  simp only [answers,Fin.getElem_fin,List.getElem_ofFn,List.getElem_replicate]
  change (selectComponent l.indexWires ((DLDS.Flow.Positions.positions graph).map fun p =>
    (positionComponent l.basis graph l.shapes[shape].graph l.shapes[shape].keys productionList (l.bank shape) p).not)).Correct state
    (indexedFailure productionList graph c index.val)
  apply selectComponent_correct l.indexWires _
    ((DLDS.Flow.Positions.positions graph).map fun p => !(DLDS.Flow.Positions.check (DLDS.Flow.ProductionRows.kernel productionList) graph c p))
    state index (by simp) (by simpa using ic) (l.encode_index shape profiles fits index)
  intro i _
  simp only [Fin.getElem_fin,List.getElem_map]
  apply DLDS.Search.Circuit.Permitted.Component.not_correct
  apply positionComponent_correct l.basis graph l.shapes[shape].graph l.shapes[shape].keys productionList
    (l.bank shape) c state rfl (certificate_keys _ _ _) wc (l.bank_correct shape profiles fits index)
  intro slot v equal
  apply support
  apply MixedDomain.production_position_mem graph slot v
  rw [← equal]
  exact List.getElem_mem _

/-- On inputs satisfying the layout hypotheses, circuit evaluation computes the indexed certificate check. -/
theorem program_correct {F} (l : Layout F) (graph : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries)
    (shape profiles fits index)
    (sc : l.shapes.length ≤ 2^l.shapeBits)
    (ic : (DLDS.Flow.Positions.positions graph).length ≤ 2^l.indexBits)
    (wc : ([]::graphWords l.shapes[shape].graph).length ≤ 2^l.wordBits)
    (support : ∀ v ∈ graph.NODES, ∃ i, l.basis i = v.FORMULA) :
    (program l graph productionList).value (l.encode shape profiles fits index) =
      indexedFailure productionList graph (certificate l.shapes[shape].graph l.shapes[shape].keys profiles) index.val :=
  DLDS.Search.Circuit.Permitted.Component.program_correct _ _ _ (component_correct l graph productionList shape profiles fits index sc ic wc support)


/-- On a fitting encoded input satisfying the capacity and basis hypotheses, the oracle XORs the target with the indexed failure bit and restores the other wires. -/
theorem oracle_xor {F} (l : Layout F) (graph : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries)
    (shape profiles fits index) (target : Bool)
    (sc : l.shapes.length ≤ 2^l.shapeBits)
    (ic : (DLDS.Flow.Positions.positions graph).length ≤ 2^l.indexBits)
    (wc : ([]::graphWords l.shapes[shape].graph).length ≤ 2^l.wordBits)
    (support : ∀ v ∈ graph.NODES, ∃ i, l.basis i = v.FORMULA) :
    eval (program l graph productionList).oracle (inputTarget (program l graph productionList) (l.encode shape profiles fits index) target) =
      inputTarget (program l graph productionList) (l.encode shape profiles fits index)
        (target ^^ indexedFailure productionList graph (certificate l.shapes[shape].graph l.shapes[shape].keys profiles) index.val) := by
  rw [program_xor,l.cleanInput_encode,program_correct l graph productionList shape profiles fits index sc ic wc support]


end DLDS.Flow.Circuit
