import DLDS.Search.Circuit.ReversibleGates

 

namespace DLDS.Search.Circuit

set_option maxHeartbeats 3000000

/-- A controlled copy between a computation and its inverse restores every wire
except the fresh target. This statement also covers dirty initial work wires. -/
theorem conjugate_gate (circuit : Circuit) (gate : Gate) (state : Bits)
    (fresh : gate.target ∉ support circuit) :
    eval (circuit ++ [gate] ++ inverse circuit) state =
      Function.update state gate.target
        (state gate.target ^^ gate.enabled (eval circuit state)) := by
  simp only [eval_append, eval]
  unfold Gate.eval
  rw [eval_update _ _ _ _ (by simpa only [support_inverse] using fresh), inverse_undoes]
  rw [outside_support circuit state gate.target fresh]

theorem compute_copy_uncompute (circuit : Circuit) (source target : Nat) (state : Bits)
    (separate : target ≠ source) (fresh : target ∉ support circuit) :
    eval (circuit ++ [Gate.cnot source target separate] ++ inverse circuit) state =
      Function.update state target (state target ^^ eval circuit state source) := by
  simpa only [Gate.enabled, Gate.cnot, List.all_cons, List.all_nil, Bool.and_true] using
    conjugate_gate circuit (Gate.cnot source target separate) state fresh


def Expr.disj {n : Nat} (left right : Expr n) : Expr n := .neg (.conj (.neg left) (.neg right))
def Expr.all {n : Nat} (values : List (Expr n)) : Expr n := values.foldr Expr.conj (.constant true)
def Expr.any {n : Nat} (values : List (Expr n)) : Expr n := values.foldr Expr.disj (.constant false)

theorem Expr.value_disj {n : Nat} (left right : Expr n) (state : Bits) :
    (left.disj right).value state = (left.value state || right.value state) := by
  simp [Expr.disj, Expr.value, Bool.not_and]

theorem Expr.value_all {n : Nat} (values : List (Expr n)) (state : Bits) :
    (Expr.all values).value state = values.all (fun e => e.value state) := by
  induction values with
  | nil => rfl
  | cons head rest ih =>
    change (head.value state && (Expr.all rest).value state) = _
    rw [ih]
    rfl

theorem Expr.value_any {n : Nat} (values : List (Expr n)) (state : Bits) :
    (Expr.any values).value state = values.any (fun e => e.value state) := by
  induction values with
  | nil => rfl
  | cons head rest ih =>
    change (head.disj (Expr.any rest)).value state = _
    rw [Expr.value_disj, ih]
    rfl

def equalConstant {n k : Nat} (wires : Fin k → Fin n) (constant : Fin k → Bool) : Expr n :=
  Expr.all ((List.finRange k).map fun i => if constant i then .bit (wires i) else .neg (.bit (wires i)))

theorem equalConstant_value {n k : Nat} (wires : Fin k → Fin n) (constant : Fin k → Bool) (state : Bits) :
    (equalConstant wires constant).value state =
      (List.finRange k).all (fun i => state (wires i).val == constant i) := by
  rw [equalConstant, Expr.value_all, List.all_map]
  apply all_congr_mem
  intro i _
  cases h : constant i <;> simp [h, Expr.value]

def Expr.choose {n : Nat} (test yes no : Expr n) : Expr n :=
  Expr.disj (.conj test yes) (.conj (.neg test) no)

end DLDS.Search.Circuit
