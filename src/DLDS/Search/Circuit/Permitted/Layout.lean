import DLDS.Search.Circuit.Permitted.Inputs
import DLDS.Search.Circuit.Permitted.Reversible

 

open DLDS.Flow.Routes DLDS.Flow.Certificate
namespace DLDS.Search.Circuit.Permitted
set_option maxHeartbeats 4000000

/-- Capacities and a finite metadata dictionary, independent of route values. -/
structure Layout (F : Nat) where
  shapes : List Metadata
  rows : Nat
  slots : Nat
  wordBits : Nat
  indexBits : Nat
  shapeBits : Nat
  basis : Fin F → Formula
  rowCapacity : ∀ s ∈ shapes, s.keys.length ≤ rows

def Layout.bankWidth {F} (l : Layout F) := l.rows * (l.slots * (1+(F+l.wordBits)))
def Layout.inputs {F} (l : Layout F) := l.indexBits + l.shapeBits + l.shapes.length*l.bankWidth
def Layout.offset {F} (l : Layout F) (shape : Fin l.shapes.length) :=
  l.indexBits+l.shapeBits+shape.val*l.bankWidth

/-- Assigns index bit i to input wire i. -/
def Layout.indexWires {F} (l : Layout F) (i : Fin l.indexBits) : Fin l.inputs :=
  ⟨i.val,by have := i.isLt; simp only [DLDS.Search.Circuit.Permitted.Layout.inputs]; omega⟩
/-- Assigns shape bit i to the input wire at the index-bit count plus i. -/
def Layout.shapeWires {F} (l : Layout F) (i : Fin l.shapeBits) : Fin l.inputs :=
  ⟨l.indexBits+i.val,by have := i.isLt; simp only [DLDS.Search.Circuit.Permitted.Layout.inputs]; omega⟩

/-- Adds the selected shape’s offset to a row-local wire index, obtaining a wire within the input layout. -/
def Layout.rowWire {F} (l : Layout F) (shape : Fin l.shapes.length)
    (i : Fin (l.shapes[shape].keys.length*(l.slots*(1+(F+l.wordBits))))) : Fin l.inputs :=
  ⟨l.offset shape+i.val,by
    have cap := Nat.mul_le_mul_right (l.slots*(1+(F+l.wordBits)))
      (l.rowCapacity l.shapes[shape] (List.getElem_mem shape.isLt))
    have next := Nat.mul_le_mul_right l.bankWidth (Nat.succ_le_of_lt shape.isLt)
    have := i.isLt
    simp only [DLDS.Search.Circuit.Permitted.Layout.offset,DLDS.Search.Circuit.Permitted.Layout.inputs,DLDS.Search.Circuit.Permitted.Layout.bankWidth,Nat.succ_mul] at *
    omega⟩

def Layout.bank {F} (l : Layout F) (shape : Fin l.shapes.length) (v : Vertex) :
    List (RouteSlot l.inputs (1+(F+l.wordBits))) :=
  (lookupRouteSlots (rowBank l.shapes[shape].keys l.slots F l.wordBits) v).map
    (relocateRouteSlot (l.rowWire shape))

def Layout.Fits {F} (l : Layout F) (shape : Fin l.shapes.length)
    (profiles : Fin l.shapes[shape].keys.length → List _root_.DLDS.Flow.Routes.Route) : Prop :=
  ∀ i, ProfileFits l.slots l.wordBits l.basis (graphWords l.shapes[shape].graph) (profiles i)

/-- Writes the index and shape fields followed by the encoded rows in the selected shape’s bank. Wires outside those fields and rows are false. -/
def Layout.encode {F} (l : Layout F) (shape : Fin l.shapes.length)
    (profiles : Fin l.shapes[shape].keys.length → List _root_.DLDS.Flow.Routes.Route) (fits : l.Fits shape profiles)
    (index : Fin (2^l.indexBits)) : Bits := fun wire =>
  if wire < l.indexBits then (BitVec.ofNat l.indexBits index.val).getLsbD wire
  else if wire < l.indexBits+l.shapeBits then (BitVec.ofNat l.shapeBits shape.val).getLsbD (wire-l.indexBits)
  else if l.offset shape ≤ wire ∧ wire < l.offset shape + l.shapes[shape].keys.length*(l.slots*(1+(F+l.wordBits)))
    then encodeRows l.shapes[shape].keys l.slots l.wordBits l.basis
      (graphWords l.shapes[shape].graph) profiles fits (wire-l.offset shape)
    else false

theorem Layout.encode_index {F} (l : Layout F) (shape profiles fits index) (i : Fin l.indexBits) :
    l.encode shape profiles fits index (l.indexWires i) = (BitVec.ofNat l.indexBits index.val).getLsbD i := by
  simp [DLDS.Search.Circuit.Permitted.Layout.encode,DLDS.Search.Circuit.Permitted.Layout.indexWires,i.isLt]

theorem Layout.encode_shape {F} (l : Layout F) (shape profiles fits index) (i : Fin l.shapeBits) :
    l.encode shape profiles fits index (l.shapeWires i) = (BitVec.ofNat l.shapeBits shape.val).getLsbD i := by
  simp [DLDS.Search.Circuit.Permitted.Layout.encode,DLDS.Search.Circuit.Permitted.Layout.shapeWires,i.isLt,show ¬ l.indexBits+i.val < l.indexBits by omega]

theorem Layout.encode_rows {F} (l : Layout F) (shape profiles fits index)
    (i : Fin (l.shapes[shape].keys.length*(l.slots*(1+(F+l.wordBits))))) :
    l.encode shape profiles fits index (l.rowWire shape i) =
      encodeRows l.shapes[shape].keys l.slots l.wordBits l.basis
        (graphWords l.shapes[shape].graph) profiles fits i := by
  have bound := i.isLt
  have low : l.indexBits+l.shapeBits ≤ l.offset shape := by simp [DLDS.Search.Circuit.Permitted.Layout.offset]
  simp only [DLDS.Search.Circuit.Permitted.Layout.encode,DLDS.Search.Circuit.Permitted.Layout.rowWire]
  rw [if_neg (by omega),if_neg (by omega),if_pos (by constructor <;> omega)]
  simp

theorem Layout.encode_clean {F} (l : Layout F) (shape profiles fits index) (wire : Nat)
    (outside : l.inputs ≤ wire) : l.encode shape profiles fits index wire = false := by
  have cap := Nat.mul_le_mul_right (l.slots*(1+(F+l.wordBits)))
    (l.rowCapacity l.shapes[shape] (List.getElem_mem shape.isLt))
  have next := Nat.mul_le_mul_right l.bankWidth (Nat.succ_le_of_lt shape.isLt)
  simp only [DLDS.Search.Circuit.Permitted.Layout.inputs,DLDS.Search.Circuit.Permitted.Layout.offset,DLDS.Search.Circuit.Permitted.Layout.bankWidth,Nat.succ_mul] at *
  simp only [DLDS.Search.Circuit.Permitted.Layout.encode,DLDS.Search.Circuit.Permitted.Layout.offset,DLDS.Search.Circuit.Permitted.Layout.bankWidth]
  split <;> try omega
  split <;> try omega
  split <;> try omega
  rfl

theorem Layout.cleanInput_encode {F} (l : Layout F) (shape profiles fits index) :
    cleanInput (n := l.inputs) (l.encode shape profiles fits index) = l.encode shape profiles fits index := by
  funext wire
  by_cases h : wire < l.inputs
  · simp [cleanInput,h]
  · simp [cleanInput,h,l.encode_clean shape profiles fits index wire (by omega)]

theorem Layout.bank_correct {F} (l : Layout F) (shape profiles fits index) (v : Vertex) :
    Encodes l.basis (graphWords l.shapes[shape].graph) (l.encode shape profiles fits index)
      (l.bank shape v) (_root_.DLDS.Flow.Certificate.row (certificate l.shapes[shape].graph l.shapes[shape].keys profiles) v) :=
  relocate_encodes (l.rowWire shape) _ _ _ _ (l.encode_rows shape profiles fits index) _ _
    (rowBank_correct _ _ _ _ _ _ profiles fits v)


end DLDS.Search.Circuit.Permitted
