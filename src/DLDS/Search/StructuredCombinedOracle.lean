import DLDS.Flow.Validity.GraphValidity
import DLDS.Search.StructuredReadingOracle

namespace DLDS.Search.SelectorRegister
open DLDS.Flow DLDS.Flow.Routes DLDS.Search.ReadingSelectors


/-- Graph validity clears the failure bit for every reading register. -/
theorem valid_register_clear {d : Graph} (valid : Valid d) (h w) (bits : DLDS.Search.Circuit.Bits) :
    markedRegister (productions d) d h w bits = false := valid_register_clear_with valid bits

/-- When terminals have readings, invalidity is equivalent to a marked register at the stated fuel and width. -/
theorem invalid_iff_marked {d : Graph} {w} (domain : Domain d) (levels : UnitLevels d)
    (roots : ∀ v ∈ d.NODES, (Graph.neighborhood.outgoing v d).isEmpty = true →
      ∃ s r, run (productions d) d s = some (v,r)) (fits : indexBound (productions d) ≤ 2^w) :
    ¬ Valid d ↔ ∃ bits, markedRegister (productions d) d (stdFuel d) w bits = true :=
  invalid_iff_marked_with domain levels roots fits

end DLDS.Search.SelectorRegister

namespace DLDS.Search.ReadingOracle
open DLDS.Search.Circuit DLDS.Search.Circuit.Shared DLDS.Search.Circuit.Permitted
open DLDS.Search.SelectorRegister DLDS.Search.ReadingSelectors
open DLDS.Search.CombinedOracle (combinedProgram)
open DLDS.Flow.Circuit (indexedFailure)
open DLDS.Flow.Positions (positions)

/-- The selector and the encoded certificate-position failure share a single reversible target. -/
theorem combined_xor_with {F} (l : Layout F) (graph : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (h w)
    (shape profiles fits index) (target : Bool)
    (sc : l.shapes.length ≤ 2^l.shapeBits) (ic : (positions graph).length ≤ 2^l.indexBits)
    (wc : ([]::graphWords l.shapes[shape].graph).length ≤ 2^l.wordBits)
    (support : ∀ v ∈ graph.NODES, ∃ i, l.basis i = v.FORMULA)
    (capacity : ([]::graphWords graph).length ≤ 2^l.wordBits)
    (entries : ∀ v p, (v,p) ∈ productionList → ∃ a, l.basis a = v.FORMULA)
    (data : DLDS.Search.Circuit.Bits) (agree : ∀ i < l.inputs, data i = l.encode shape profiles fits index i) :
    let reading := structuredComponent (I := l.wordBits) l.basis graph productionList h w (suffixWires l.inputs (registerWidth h w))
    let prog := combinedProgram l graph productionList reading
    eval prog.oracle (inputTarget prog data target) = inputTarget prog data (target ^^
      (markedRegister productionList graph h w (fun i => data (l.inputs+i)) ||
       indexedFailure productionList graph (certificate l.shapes[shape].graph l.shapes[shape].keys profiles) index.val)) := by
  apply DLDS.Search.CombinedOracle.combined_oracle_xor _ _ _ _ _ _ _ _ _ sc ic wc support _ agree
  have eq := marked_congr productionList graph h w (a := fun i => linkValue (cleanInput (n := l.inputs+registerWidth h w) data)
    (inputLink (suffixWires l.inputs (registerWidth h w)) i)) (b := fun i => data (l.inputs+i))
    (fun i hi => by simp [inputLink,linkValue,cleanInput,suffixWires,hi])
  rw [← eq]
  exact reading_component_correct_with _ _ _ _ _ _ capacity entries _

/-- A valid graph and an accepted encoded certificate preserve the entire input for every suffix and index. -/
theorem structured_valid_identity {F} (l : Layout F) (graph : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (h w)
    (shape profiles fits index) (target : Bool)
    (sc : l.shapes.length ≤ 2^l.shapeBits) (ic : (positions graph).length ≤ 2^l.indexBits)
    (wc : ([]::graphWords l.shapes[shape].graph).length ≤ 2^l.wordBits)
    (support : ∀ v ∈ graph.NODES, ∃ i, l.basis i = v.FORMULA)
    (capacity : ([]::graphWords graph).length ≤ 2^l.wordBits)
    (entries : ∀ v p, (v,p) ∈ productionList → ∃ a, l.basis a = v.FORMULA)
    (data : DLDS.Search.Circuit.Bits) (agree : ∀ i < l.inputs, data i = l.encode shape profiles fits index i)
    (valid : DLDS.Flow.ValidWith productionList graph)
    (accepted : DLDS.Flow.Certificate.Accepted (DLDS.Flow.ProductionRows.kernel productionList) graph
      (certificate l.shapes[shape].graph l.shapes[shape].keys profiles)) :
    let reading := structuredComponent (I := l.wordBits) l.basis graph productionList h w (suffixWires l.inputs (registerWidth h w))
    let prog := combinedProgram l graph productionList reading
    eval prog.oracle (inputTarget prog data target) = inputTarget prog data target := by
  have xorLaw := combined_xor_with l graph productionList h w shape profiles fits index target sc ic wc support capacity entries data agree
  have clear := DLDS.Search.SelectorOracle.accepted_no_marked accepted index.val
  dsimp only at xorLaw ⊢
  simpa only [valid_register_clear_with valid,clear,Bool.false_or,Bool.xor_false] using xorLaw


end DLDS.Search.ReadingOracle
