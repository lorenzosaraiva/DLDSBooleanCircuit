import DLDS.Search.Circuit.CombinedPrograms.Bounds


open DLDS.Flow.Routes DLDS.Search.Circuit DLDS.Search.Circuit.Permitted DLDS.Search.Circuit.Shared
namespace DLDS.Flow.Circuit

def scale {F} (l : Layout F) (graph : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries) :=
  1+l.shapes.length+(DLDS.Flow.Positions.positions graph).length+
    resourceMass productionList+l.rows+l.slots+dataBound l.shapes productionList+
    F+l.wordBits+l.indexBits+l.shapeBits

def polynomial (N : Nat) :=
  183*N^9+728*N^8+1233*N^7+1239*N^6+842*N^5+
    363*N^4+84*N^3+14*N^2+7*N+1

theorem uniform_budget (N : Nat) :
    programBudget N N N N N N N N N = polynomial N := by
  unfold programBudget positionBudget rowBudget routeSlotBound routeSlotBudget
    routeAllocation guardAllocation lookupAllocation orderedWorkBound polynomial
  ring

theorem allocation_polynomial {F} (l : Layout F) (graph : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries) :
    allocationBound l graph productionList ≤ polynomial (scale l graph productionList) := by
  have bounds : l.shapes.length ≤ scale l graph productionList ∧
      (DLDS.Flow.Positions.positions graph).length ≤ scale l graph productionList ∧
      resourceMass productionList ≤ scale l graph productionList ∧ l.slots ≤ scale l graph productionList ∧
      dataBound l.shapes productionList ≤ scale l graph productionList ∧ F ≤ scale l graph productionList ∧
      l.wordBits ≤ scale l graph productionList ∧ l.indexBits ≤ scale l graph productionList ∧
      l.shapeBits ≤ scale l graph productionList := by dsimp [scale]; omega
  rw [← uniform_budget]
  unfold allocationBound programBudget positionBudget rowBudget routeSlotBound routeSlotBudget
    routeAllocation guardAllocation lookupAllocation orderedWorkBound
  gcongr <;> omega

theorem input_polynomial {F} (l : Layout F) (graph : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries) :
    l.inputs ≤ 2*scale l graph productionList+(scale l graph productionList)^3*(1+2*scale l graph productionList) := by
  have bounds : l.shapes.length ≤ scale l graph productionList ∧ l.rows ≤ scale l graph productionList ∧
      l.slots ≤ scale l graph productionList ∧ F ≤ scale l graph productionList ∧
      l.wordBits ≤ scale l graph productionList ∧ l.indexBits ≤ scale l graph productionList ∧
      l.shapeBits ≤ scale l graph productionList := by dsimp [scale]; omega
  rw [l.input_width]
  calc
    _ ≤ scale l graph productionList+scale l graph productionList+
      scale l graph productionList*scale l graph productionList*scale l graph productionList*
        (1+scale l graph productionList+scale l graph productionList) := by gcongr <;> omega
    _ = _ := by ring

/-- Bounds program length, oracle length and the number of wires by the stated expressions in the circuit scale. -/

theorem polynomial_resources {F} (l : Layout F) (graph : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries) :
    let N := scale l graph productionList
    (program l graph productionList).code.length ≤ polynomial N ∧
    (program l graph productionList).oracle.length ≤ 4*polynomial N+1 ∧
    (program l graph productionList).wires ≤ 2*N+N^3*(1+2*N)+polynomial N+1 := by
  dsimp only
  have bound := (program_length_bound l graph productionList).trans (allocation_polynomial l graph productionList)
  refine ⟨bound,(program l graph productionList).gate_bound.trans (by omega),?_⟩
  rw [Program.wire_count]
  have input := input_polynomial l graph productionList
  omega

end DLDS.Flow.Circuit
