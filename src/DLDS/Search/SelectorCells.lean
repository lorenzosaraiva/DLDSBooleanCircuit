import DLDS.Search.SelectorRegister
import DLDS.Search.Circuit.Shared.Cost


namespace DLDS.Search.ReadingOracle

open DLDS.Search.Circuit DLDS.Search.Circuit.Shared DLDS.Search.Circuit.Permitted

/-- Select between two branches, folding a pair of constant outputs before allocation. -/
def branch {n} (test : Expr n) : Expr n → Expr n → Expr n
  | .constant a,.constant b => if a = b then .constant a else if a then test else test.neg
  | yes,no => test.choose yes no

/-- Folding constant branches preserves the value selected at every input. -/
theorem branch_value {n} (test yes no : Expr n) (state : DLDS.Search.Circuit.Bits) :
    (branch test yes no).value state = if test.value state then yes.value state else no.value state := by
  cases yes <;> cases no <;> first | apply _root_.DLDS.ProofSearch.GridSearch.choose_value | rename_i a b; cases a <;> cases b <;> cases h : test.value state <;> simp [branch,Expr.value,h]

/-- Folding a constant pair costs no more than the ordinary Boolean selection. -/
theorem branch_work {n} (test yes no : Expr n) :
    work (branch test yes no) ≤ 2*work test + work yes + work no + 7 := by
  cases yes <;> cases no <;> first | exact (work_choose ..).le | rename_i a b; cases a <;> cases b <;> simp [branch,work] <;> omega


/-- Worst-case instruction allowance for a local multiplexer with constant or single-wire operands. -/
def multiplexCost : Nat → Nat
  | 0 => 1
  | k+1 => 2 * multiplexCost k + 9


/-- Missing wires represent false, as do unused child cells below the height limit. -/
def linkExpr (scope : Nat) : Option Nat → Expr scope
  | none => .constant false
  | some i => reference scope i

/-- Read one stored or missing wire. -/
def linkValue (state : DLDS.Search.Circuit.Bits) (wire : Option Nat) := wire.any state

/-- Every connected wire lies below the indicated workspace boundary. -/
def InScope (scope : Nat) (wire : Option Nat) := ∀ i ∈ wire, i < scope

/-- Enlarging the workspace preserves the validity of references already allocated. -/
theorem inScope_mono {a b wire} (hw : InScope a wire) (le : a ≤ b) : InScope b wire :=
  fun i hi => (hw i hi).trans_le le

/-- A local expression reads its wire or the missing-input default. -/
theorem linkExpr_value {scope wire} (hw : InScope scope wire) (state : DLDS.Search.Circuit.Bits) :
    (linkExpr scope wire).value state = linkValue state wire := by
  cases wire with
  | none => rfl
  | some i => exact reference_value _ _ _ (hw i rfl)

/-- A single reference or padding bit costs at most one instruction. -/
theorem linkExpr_work (scope wire) : work (linkExpr scope wire) ≤ 1 := by
  cases wire with
  | none => exact Nat.le_refl 1
  | some i => by_cases h : i < scope <;> simp [linkExpr,reference,h,work]

 
theorem link_stable {a b : Store} (ex : Extends a b) (n) (state : DLDS.Search.Circuit.Bits) {wire}
    (hw : InScope (n+a.size) wire) :
    linkValue (memory n b state) wire = linkValue (memory n a state) wire := by
  cases wire with
  | none => rfl
  | some i => exact ex.stable n state i (hw i rfl)

/-- Flatten three consecutive fields in the order header, left payload, right payload. -/
def bundle {α : Type} {a b : Nat} (x : Fin a → α) (l r : Fin b → α) : Fin (a+(b+b)) → α :=
  Fin.addCases x (Fin.addCases l r)


/-- A per-cell instruction bound for the header width and the stored payload width. -/
def cellCost (a b : Nat) := b * multiplexCost (a+(b+b))


end DLDS.Search.ReadingOracle

