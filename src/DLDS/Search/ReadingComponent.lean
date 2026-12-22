import DLDS.Search.StructuredCombinedOracle
import DLDS.Search.ReadingCellCost

 

namespace DLDS.Search.ReadingOracle
open DLDS.Search.Circuit DLDS.Search.Circuit.Shared DLDS.Search.Circuit.Permitted
open DLDS.Search.SelectorRegister DLDS.Search.ReadingSelectors
open DLDS.Search.CombinedOracle (combinedProgram)
open DLDS.Flow.Circuit (indexedFailure)
open DLDS.Flow.Positions (positions)

/-- The structured reading circuit at the canonical production list. -/
theorem reading_component_correct {n F I} (basis : Fin F → Formula) (d : Graph) (h w)
    (wires : Fin (registerWidth h w) → Fin n) (capacity : ([]::graphWords d).length ≤ 2^I)
    (entries : ∀ v p, (v,p) ∈ DLDS.Flow.productions d → ∃ a, basis a = v.FORMULA) (state : DLDS.Search.Circuit.Bits) :
    (structuredComponent (I:=I) basis d (DLDS.Flow.productions d) h w wires).Correct state
      (markedRegister (DLDS.Flow.productions d) d h w (fun i => linkValue state (inputLink wires i))) :=
  reading_component_correct_with basis d _ h w wires capacity entries state

/-- The reversible disjunction of the graph's reading and certificate-position tests. -/
theorem combined_xor {F} (l : Layout F) (graph : Graph) (h w)
    (shape profiles fits index) (target : Bool)
    (sc : l.shapes.length ≤ 2^l.shapeBits) (ic : (positions graph).length ≤ 2^l.indexBits)
    (wc : ([]::graphWords l.shapes[shape].graph).length ≤ 2^l.wordBits)
    (support : ∀ v ∈ graph.NODES, ∃ i, l.basis i = v.FORMULA)
    (capacity : ([]::graphWords graph).length ≤ 2^l.wordBits)
    (entries : ∀ v p, (v,p) ∈ (DLDS.Flow.productions graph) → ∃ a, l.basis a = v.FORMULA)
    (data : DLDS.Search.Circuit.Bits) (agree : ∀ i < l.inputs, data i = l.encode shape profiles fits index i) :
    let reading := structuredComponent (I := l.wordBits) l.basis graph (DLDS.Flow.productions graph) h w (suffixWires l.inputs (registerWidth h w))
    let prog := combinedProgram l graph (DLDS.Flow.productions graph) reading
    eval prog.oracle (inputTarget prog data target) = inputTarget prog data (target ^^
      (markedRegister (DLDS.Flow.productions graph) graph h w (fun i => data (l.inputs+i)) ||
       indexedFailure (DLDS.Flow.productions graph) graph (certificate l.shapes[shape].graph l.shapes[shape].keys profiles) index.val)) :=
  combined_xor_with l graph (DLDS.Flow.productions graph) h w shape profiles fits index target sc ic wc support capacity entries data agree


/-- Numeric selector allocation with the slot count of the canonical table. -/
theorem reading_cell_bound {n F I} (basis : Fin F → Formula) (d : Graph) (h w)
    (wires : Fin (registerWidth h w) → Fin n) :
    let t := DLDS.Flow.productions d
    (structuredComponent (I:=I) basis d t h w wires).program.code.length ≤
      (2^h-1)*cellAllowance t.length (productionListSlotCount t) F I w + (if h=0 then 1 else 0) :=
  reading_cell_bound_with basis d _ h w wires


end DLDS.Search.ReadingOracle
