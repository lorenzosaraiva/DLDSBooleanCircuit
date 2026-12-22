import DLDS.Search.Circuit.CombinedPrograms.Oracle
import DLDS.Search.Circuit.Permitted.ProgramBounds

 

open DLDS.Flow.Routes DLDS.Search.Circuit DLDS.Search.Circuit.Permitted DLDS.Search.Circuit.Shared
namespace DLDS.Flow.Circuit

theorem position_allocation {n F I} (basis : Fin F → Formula) (graph metadata : Graph)
    (keys : List Vertex) (productionList : DLDS.Flow.ProductionRows.ProductionEntries)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (R g : Nat)
    (cap : ∀ v, (inputs v).length ≤ R)
    (zero : ∀ v e, e ∈ inputs v → ZeroWork e)
    (labels : ∀ entry ∈ productionList, ∀ u ∈ entry.2.inputs, u.label.length ≤ g)
    (dictionary : ([]::graphWords metadata).length ≤ g) (position : _root_.DLDS.Search.AuthorizedPositions.Position) :
    Allocation (positionComponent basis graph metadata keys productionList inputs position)
      (positionBudget (resourceMass productionList) R g F I) := by
  have prior := DLDS.Search.Circuit.Permitted.position_allocation basis graph metadata keys productionList inputs R g cap zero labels dictionary position
  cases position with
  | structuralDomain =>
    apply allocation_weaken _ (allocation_expression _)
    simp only [work,positionBudget]
    omega
  | graphIdentity | rowKeyOrder | productionRow slot v | rootDischarge slot v => exact prior

theorem component_allocation {F} (l : Layout F) (graph : Graph)
    (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (g : Nat)
    (labels : ∀ entry ∈ productionList, ∀ u ∈ entry.2.inputs, u.label.length ≤ g)
    (dictionary : ∀ s ∈ l.shapes, ([]::graphWords s.graph).length ≤ g) :
    Allocation (component l graph productionList)
      (programBudget l.shapes.length (DLDS.Flow.Positions.positions graph).length
        (resourceMass productionList) l.slots g F l.wordBits l.indexBits l.shapeBits) := by
  let B := positionBudget (resourceMass productionList) l.slots g F l.wordBits
  have inner (shape : Fin l.shapes.length) :
      Allocation (selectComponent l.indexWires ((DLDS.Flow.Positions.positions graph).map fun position =>
        (positionComponent l.basis graph l.shapes[shape].graph l.shapes[shape].keys productionList (l.bank shape) position).not))
      (1+(DLDS.Flow.Positions.positions graph).length*(B+1+2*l.indexBits+6)) := by
    have h := allocation_select l.indexWires
      ((DLDS.Flow.Positions.positions graph).map fun position =>
        (positionComponent l.basis graph l.shapes[shape].graph l.shapes[shape].keys productionList (l.bank shape) position).not)
      (B+1) ?_
    · simpa only [List.length_map] using h
    intro c hc
    obtain ⟨position,_,rfl⟩ := List.mem_map.mp hc
    apply allocation_not
    exact position_allocation l.basis graph _ _ productionList (l.bank shape) l.slots g
      (fun v => (l.bank_pool shape v).1) (l.bank_zero shape) labels
      (dictionary _ (List.getElem_mem shape.isLt)) position
  have outer := allocation_select l.shapeWires
    (List.ofFn fun shape : Fin l.shapes.length =>
      selectComponent l.indexWires ((DLDS.Flow.Positions.positions graph).map fun position =>
        (positionComponent l.basis graph l.shapes[shape].graph l.shapes[shape].keys productionList (l.bank shape) position).not))
    (1+(DLDS.Flow.Positions.positions graph).length*(B+1+2*l.indexBits+6)) ?_
  · convert outer using 1
    simp only [List.length_ofFn,programBudget,B]
    ring
  intro c hc
  obtain ⟨shape,rfl⟩ := List.mem_ofFn.mp hc
  exact inner shape

def allocationBound {F} (l : Layout F) (graph : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries) :=
  programBudget l.shapes.length (DLDS.Flow.Positions.positions graph).length
    (resourceMass productionList) l.slots (dataBound l.shapes productionList) F l.wordBits l.indexBits l.shapeBits

theorem program_length_bound {F} (l : Layout F) (graph : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries) :
    (program l graph productionList).code.length ≤ allocationBound l graph productionList := by
  have h := component_allocation l graph productionList (dataBound l.shapes productionList)
    (dataBound_labels _ _) (dataBound_dictionary _ _) #[]
  simpa [program,DLDS.Search.Circuit.Permitted.Component.program,assemble_length,allocationBound] using h


end DLDS.Flow.Circuit
