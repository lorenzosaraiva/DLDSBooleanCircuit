import DLDS.Search.Circuit.CombinedPrograms.UniformCounts

open DLDS.Search.Circuit DLDS.Search.Circuit.Shared DLDS.Search.Circuit.Permitted

namespace DLDS.Search.Circuit.Permitted

private theorem lookup_length {n width} (rows : List (Vertex × List (RouteSlot n width)))
    (v : Vertex) (r : Nat) (h : ∀ row ∈ rows, row.2.length = r) :
    (lookupRouteSlots rows v).length = if (rows.map Prod.fst).contains v then r else 0 := by
  induction rows with
  | nil => simp [lookupRouteSlots]
  | cons a rows ih =>
    by_cases same : a.1 = v
    · simpa [lookupRouteSlots,List.find?,same] using h a (by simp)
    · have ab : (a.1 == v) = false := beq_eq_false_iff_ne.mpr same
      have ba : (v == a.1) = false := beq_eq_false_iff_ne.mpr (Ne.symm same)
      simpa only [lookupRouteSlots,List.find?_cons,ab,List.map_cons,List.contains_cons,ba,Bool.false_or,Bool.or_false,if_false,Bool.false_eq_true] using ih (fun x hx => h x (by simp [hx]))

theorem Layout.bank_length {F} (l : Layout F) (shape : Fin l.shapes.length) (v : Vertex) :
    (l.bank shape v).length = if l.shapes[shape].keys.contains v then l.slots else 0 := by
  unfold Layout.bank
  rw [List.length_map,lookup_length _ v l.slots]
  · have eq : (rowBank l.shapes[shape].keys l.slots F l.wordBits).map Prod.fst = l.shapes[shape].keys := by
      apply List.ext_getElem <;> simp [rowBank]
    rw [eq]
  · intro row member
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp member
    simp [profileRouteSlots]

end DLDS.Search.Circuit.Permitted
namespace DLDS.Flow.Circuit

def positionWeight {F} (w : InstructionWeight) (l : Layout F) (g : Graph) (tb : ProductionRows.ProductionEntries)
    (shape : Fin l.shapes.length) : DLDS.Search.AuthorizedPositions.Position → Nat
  | .graphIdentity => w.constant (decide (l.shapes[shape].graph = g))
  | .rowKeyOrder => w.constant (decide (l.shapes[shape].keys = g.NODES))
  | .structuralDomain => w.constant (wellFormedB g)
  | .rootDischarge _ v => w.expressionWeight (rootExpr (l.bank shape v))
  | .productionRow _ v =>
    let rowLength := fun (u : Vertex) => if l.shapes[shape].keys.contains u then l.slots else 0
    let raw := rawCount (I:=l.wordBits) w l.basis l.shapes[shape].graph tb rowLength v
    raw.2 + w.comparison (1+(F+l.wordBits)) raw.1 (rowLength v)

private theorem position_weighs {F} (w : InstructionWeight) (l : Layout F) (g : Graph) (tb : ProductionRows.ProductionEntries)
    (shape : Fin l.shapes.length) (p : DLDS.Search.AuthorizedPositions.Position) :
    w.Weighs (positionComponent l.basis g l.shapes[shape].graph l.shapes[shape].keys tb (l.bank shape) p)
      (positionWeight w l g tb shape p) := by
  cases p with
  | graphIdentity | rowKeyOrder | structuralDomain | rootDischarge =>
    exact w.ofExpr_weighs _
  | productionRow idx v =>
    intro code
    have raw := rawCount_eq w l.basis l.shapes[shape].graph tb (l.bank shape) v (fun u => (l.bank_pool shape u).2)
    simp only [Layout.bank_length] at raw
    have own : ((l.bank shape v).map w.slotWeight).sum = 0 := by
      have same : (l.bank shape v).map w.slotWeight = List.replicate (l.bank shape v).length 0 := by
        apply List.map_eq_replicate_iff.mpr
        intro e he
        rw [← relocate_slot_weight w (fun _ => (0 : Fin 1)),direct_relocate e ((l.bank_pool shape v).2 e he)]
        simp [InstructionWeight.slotWeight,referenceSlot,InstructionWeight.expressionWeight]
      rw [same,List.sum_replicate_nat,Nat.mul_zero]
    change w.total l.inputs (assembly _ _ _ _ v code).2 = _
    rw [w.assembly_total,own,positionWeight,raw]
    simp only [Nat.add_zero,Layout.bank_length,Nat.add_assoc]

/-- Count two nested selectors, grouping identical premise slots in each generated production. -/
def programWeight {F} (w : InstructionWeight) (l : Layout F) (g : Graph) (tb : ProductionRows.ProductionEntries) :=
  w.selection l.shapeWires (List.ofFn fun s : Fin l.shapes.length =>
    w.selection l.indexWires ((Positions.positions g).map fun p => positionWeight w l g tb s p + w.neg))

theorem component_weighs {F} (w : InstructionWeight) (l : Layout F) (g : Graph) (tb : ProductionRows.ProductionEntries) :
    w.Weighs (component l g tb) (programWeight w l g tb) := by
  apply w.selection_weighs
  apply List.forall₂_of_length_eq_of_get (by simp)
  intro i h1 h2
  simp only [List.get_eq_getElem,List.getElem_ofFn]
  apply w.selection_weighs
  apply List.forall₂_of_length_eq_of_get (by simp)
  intro j h3 h4
  simp only [List.get_eq_getElem,List.getElem_map]
  exact w.not_weighs (position_weighs w l g tb _ _)

theorem gateCount_by_weight {F} (l : Layout F) (g : Graph) (tb : ProductionRows.ProductionEntries) :
    gateCount l g tb = 2 * programWeight InstructionWeight.gates l g tb + 1 := by
  have eq := component_weighs InstructionWeight.gates l g tb #[]
  simp only [InstructionWeight.gates_total, Array.toList_empty, countInstructions, Nat.zero_add] at eq
  exact congrArg (fun x : Nat => 2*x+1) eq

theorem wireCount_by_weight {F} (l : Layout F) (g : Graph) (tb : ProductionRows.ProductionEntries) :
    wireCount l g tb = l.inputs + programWeight InstructionWeight.steps l g tb + 1 := by
  have eq := component_weighs InstructionWeight.steps l g tb #[]
  simp only [InstructionWeight.steps_total,Array.size_empty,Nat.zero_add] at eq
  unfold wireCount
  rw [eq]

end DLDS.Flow.Circuit
