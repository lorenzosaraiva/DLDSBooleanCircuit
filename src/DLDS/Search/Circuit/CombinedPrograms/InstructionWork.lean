import DLDS.Search.Circuit.CombinedPrograms.Counts
import DLDS.Search.Circuit.Shared.Bounds

namespace DLDS.Search.Circuit.Shared

/-- Weights for the primitive instructions emitted by the expression compiler. -/
structure InstructionWeight where
  constant : Bool → Nat
  neg : Nat
  conj : Nat
  copy : Nat

namespace InstructionWeight

variable (w : InstructionWeight)

def steps : InstructionWeight := ⟨fun _ => 1,1,1,1⟩
def gates : InstructionWeight := ⟨fun b => if b then 1 else 0,2,1,1⟩

def step {n} : Step n → Nat
  | .constant b => w.constant b
  | .neg _ => w.neg
  | .conj .. => w.conj
  | .copy _ => w.copy

def list (base : Nat) : List Instruction → Nat
  | [] => 0
  | op :: rest => w.step (op.resolve base) + list (base+1) rest

def total (n : Nat) (code : Store) := w.list n code.toList

private theorem list_snoc (base : Nat) (xs : List Instruction) (x : Instruction) :
    w.list base (xs ++ [x]) = w.list base xs + w.step (x.resolve (base + xs.length)) := by
  induction xs generalizing base with
  | nil => simp [list]
  | cons a xs ih =>
    simp only [List.cons_append,list,ih,List.length_cons]
    rw [show base+1+xs.length = base+(xs.length+1) by omega]; omega

theorem emitted (base : Nat) (op : Instruction) (code : Store) :
    w.total base (emit base op code).2 = w.total base code + w.step (op.resolve (base+code.size)) := by
  simp [total,emit,list_snoc]

def expressionWeight {n} : Expr n → Nat
  | .bit _ => 0
  | .constant b => w.constant b
  | .neg e => expressionWeight e + w.neg
  | .conj e f => expressionWeight e + expressionWeight f + w.conj

theorem expression_total {n} (base : Nat) (e : Expr n) (code : Store) (hn : n ≤ base+code.size) :
    w.total base (expression base e code).2 = w.total base code + w.expressionWeight e := by
  induction e generalizing code with
  | bit => simp [expression,expressionWeight]
  | constant => simp [expression,expressionWeight,emitted,Instruction.resolve,step]
  | neg e ih =>
    have hb := (expression_correct base e code hn (fun _ => false)).2.1
    simp only [expression,emitted,expressionWeight,Instruction.resolve,dif_pos hb,step,ih code hn]
    omega
  | conj a b ia ib =>
    let l := expression base a code
    let r := expression base b l.2
    have hl := expression_correct base a code hn (fun _ => false)
    have next := hn.trans (Nat.add_le_add_left hl.1.size_le base)
    have hr := expression_correct base b l.2 next (fun _ => false)
    have hb : l.1 < base+r.2.size := hl.2.1.trans_le (Nat.add_le_add_left hr.1.size_le base)
    change w.total base (emit base (.conj l.1 r.1) r.2).2 = _
    rw [emitted]
    have hrBound : r.1 < base+r.2.size := hr.2.1
    simp only [Instruction.resolve,dif_pos hb,dif_pos hrBound,step,expressionWeight]
    have x := ia code hn
    have y := ib l.2 next
    change w.total base l.2 = _ at x
    change w.total base r.2 = _ at y
    omega

def slotWeight {scope width} (e : RouteSlot scope width) :=
  w.expressionWeight e.live + ∑ i, w.expressionWeight (e.payload i)

theorem vector_total {n} (base k : Nat) (f : Fin k → Expr n) (code : Store) (hn : n ≤ base+code.size) :
    w.total base (vector base k f code).2 = w.total base code + ∑ i, w.expressionWeight (f i) := by
  induction k generalizing code with
  | zero => simp [vector]
  | succ k ih =>
    have le := (expression_correct base (f 0) code hn (fun _ => false)).1.size_le
    simp only [vector]
    rw [ih _ _ (hn.trans (Nat.add_le_add_left le base)),expression_total w base _ code hn, Fin.sum_univ_succ]
    omega

theorem slot_total {n width} (base : Nat) (e : RouteSlot n width) (code : Store) (hn : n ≤ base+code.size) :
    w.total base (routeSlot base e code).2 = w.total base code + w.slotWeight e := by
  have le := (expression_correct base e.live code hn (fun _ => false)).1.size_le
  simp only [routeSlot,slotWeight,vector_total w _ _ _ _ (hn.trans (Nat.add_le_add_left le base)),
    expression_total w base _ code hn]
  omega

theorem slots_total {n width} (base : Nat) (es : List (RouteSlot n width)) (code : Store) (hn : n ≤ base+code.size) :
    w.total base (routeSlots base es code).2 = w.total base code + (es.map w.slotWeight).sum := by
  induction es generalizing code with
  | nil => simp [routeSlots]
  | cons e es ih =>
    have le := (routeSlot_correct base e code hn (fun _ => false)).1.size_le
    simp only [routeSlots,List.map_cons,List.sum_cons,ih _ (hn.trans (Nat.add_le_add_left le base)),slot_total w _ _ _ hn]
    omega

theorem steps_total (n : Nat) (code : Store) : steps.total n code = code.size := by
  have aux (xs : List Instruction) (base : Nat) : steps.list base xs = xs.length := by
    induction xs generalizing base with
    | nil => rfl
    | cons x xs ih =>
      simp only [list,ih,List.length_cons]
      cases x.resolve base <;> simp [steps,step,Nat.add_comm]
  simpa [total] using aux code.toList n

theorem gates_total (base : Nat) (code : Store) : gates.total base code = countInstructions base 0 code.toList := by
  have aux (xs : List Instruction) (b acc : Nat) : acc + gates.list b xs = countInstructions b acc xs := by
    induction xs generalizing b acc with
    | nil => simp [list,countInstructions]
    | cons op xs ih =>
      simp only [list,countInstructions,← ih]
      cases op.resolve b <;> simp [step,gates,Step.gateCount,Nat.add_assoc]
  simpa [total] using aux code.toList base 0

end InstructionWeight
end DLDS.Search.Circuit.Shared
