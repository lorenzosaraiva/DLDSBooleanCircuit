import DLDS.Search.Circuit.Production.Bounds

 

open DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Search.Circuit.Permitted
open Shared
set_option maxHeartbeats 12000000

def programBudget (S P J R g F I b h : Nat) :=
  1+S*(P*(positionBudget J R g F I+2*b+7)+2*h+7)

theorem allocation_weaken {n} (c : Component n) (h : Allocation c A) (le : A ≤ B) :
    Allocation c B := fun code => (h code).trans (Nat.add_le_add_left le _)

theorem position_allocation {n F I} (basis : Fin F → Formula) (graph metadata : Graph)
    (keys : List Vertex) (productionList : DLDS.Flow.ProductionRows.ProductionEntries)
    (inputs : Vertex → List (RouteSlot n (1+(F+I)))) (R g : Nat)
    (cap : ∀ v, (inputs v).length ≤ R)
    (zero : ∀ v e, e ∈ inputs v → ZeroWork e)
    (labels : ∀ entry ∈ productionList, ∀ u ∈ entry.2.inputs, u.label.length ≤ g)
    (dictionary : ([]::graphWords metadata).length ≤ g) (position : DLDS.Search.AuthorizedPositions.Position) :
    Allocation (positionComponent basis graph metadata keys productionList inputs position)
      (positionBudget (resourceMass productionList) R g F I) := by
  cases position with
  | graphIdentity | rowKeyOrder | structuralDomain =>
    apply allocation_weaken _ (allocation_expression _)
    simp only [work,positionBudget]; omega
  | productionRow slot v =>
    exact allocation_weaken _ (production_allocation basis metadata inputs v productionList R g cap zero labels dictionary)
      (by dsimp [positionBudget]; omega)
  | rootDischarge slot v =>
    apply allocation_weaken _ (allocation_expression _)
    rw [root_work _ (zero v)]
    have := Nat.mul_le_mul_right (13+2*F+2*I) (cap v)
    dsimp [positionBudget]; omega


def labelMass (productionList : DLDS.Flow.ProductionRows.ProductionEntries) :=
  ((productionList.flatMap fun e => e.2.inputs).map fun u => u.label.length).sum
def dataBound (shapes : List Metadata) (productionList : DLDS.Flow.ProductionRows.ProductionEntries) :=
  1+(shapes.map fun s => DLDS.Flow.FlowSize.wordTotal s.graph).sum+labelMass productionList

theorem member_sum_bound (xs : List α) (f : α → Nat) (x : α) (h : x ∈ xs) :
    f x ≤ (xs.map f).sum := by
  induction xs with
  | nil => contradiction
  | cons a as ih =>
    simp only [List.mem_cons] at h
    simp only [List.map_cons,List.sum_cons]
    rcases h with rfl | h
    · omega
    · exact (ih h).trans (Nat.le_add_left _ _)

theorem dataBound_labels (shapes : List Metadata) (productionList : DLDS.Flow.ProductionRows.ProductionEntries)
    (entry) (he : entry ∈ productionList) (u) (hu : u ∈ entry.2.inputs) :
    u.label.length ≤ dataBound shapes productionList := by
  have h := member_sum_bound (productionList.flatMap fun e => e.2.inputs) (fun u => u.label.length)
    u (List.mem_flatMap.mpr ⟨entry,he,hu⟩)
  dsimp only at h
  dsimp [dataBound,labelMass]; omega

theorem dataBound_dictionary (shapes : List Metadata) (productionList : DLDS.Flow.ProductionRows.ProductionEntries)
    (s) (hs : s ∈ shapes) : ([]::graphWords s.graph).length ≤ dataBound shapes productionList := by
  have h := member_sum_bound shapes (fun s => DLDS.Flow.FlowSize.wordTotal s.graph) s hs
  dsimp only at h
  simp only [List.length_cons,graph_words_length,dataBound]
  omega


theorem Layout.input_width {F} (l : Layout F) :
    l.inputs = l.indexBits+l.shapeBits+l.shapes.length*l.rows*l.slots*(1+F+l.wordBits) := by
  simp only [DLDS.Search.Circuit.Permitted.Layout.inputs,DLDS.Search.Circuit.Permitted.Layout.bankWidth]; ring


end DLDS.Search.Circuit.Permitted
