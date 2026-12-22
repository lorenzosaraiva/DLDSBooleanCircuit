import DLDS.ProofSearch.GridSearch.Selection
import DLDS.Search.Circuit.RouteOperations

 

namespace DLDS.Search.Circuit

set_option maxHeartbeats 6000000


structure RouteSlot (n width : Nat) where
  live : Expr n
  payload : Fin width → Expr n

def RouteSlot.value {n width : Nat} (candidate : RouteSlot n width) (state : Bits) :
    Bool × (Fin width → Bool) :=
  (candidate.live.value state, fun i => (candidate.payload i).value state)

def selected {α : Type} (values : List (Bool × α)) : List α :=
  values.filterMap fun entry => if entry.1 then some entry.2 else none

@[simp] theorem selected_nil {α : Type} : selected ([] : List (Bool × α)) = [] := rfl

theorem selected_cons {α : Type} (head : Bool × α) (rest : List (Bool × α)) :
    selected (head :: rest) = if head.1 then head.2 :: selected rest else selected rest := by
  by_cases active : head.1 = true <;> simp [selected, active]

/-- Suppress later occurrences of an active candidate, retaining their slots. -/
def suppress {n width : Nat} (pivot entry : RouteSlot n width) : RouteSlot n width :=
  ⟨entry.live.conj ((pivot.live.conj (fieldEqual pivot.payload entry.payload)).neg), entry.payload⟩

/-- First-occurrence flags. The list length and candidate order are unchanged. -/
def firstOccurrences {n width : Nat} : List (RouteSlot n width) → List (RouteSlot n width)
  | [] => []
  | head :: rest => head :: firstOccurrences (rest.map (suppress head))
termination_by values => values.length


theorem selected_suppress {n width : Nat} (pivot : RouteSlot n width)
    (values : List (RouteSlot n width)) (state : Bits) :
    selected ((values.map (suppress pivot)).map (fun e => e.value state)) =
      (selected (values.map (fun e => e.value state))).filter
        (fun payload => !(pivot.live.value state && decide ((pivot.value state).2 = payload))) := by
  induction values with
  | nil => rfl
  | cons head rest ih =>
    simp only [List.map_cons, selected, List.filterMap_cons, suppress, RouteSlot.value,
      Expr.value, fieldEqual_value, List.filter_cons] at *
    by_cases headActive : head.live.value state = true <;>
      by_cases pivotActive : pivot.live.value state = true <;>
      by_cases equal : (fun i => (pivot.payload i).value state) = (fun i => (head.payload i).value state) <;>
      simp_all

theorem firstOccurrences_correct {n width : Nat} (values : List (RouteSlot n width)) (state : Bits) :
    selected ((firstOccurrences values).map (fun e => e.value state)) =
      (selected (values.map (fun e => e.value state))).eraseDups := by
  induction values using firstOccurrences.induct with
  | case1 => simp [firstOccurrences, selected]
  | case2 head rest ih =>
    have step : selected ((firstOccurrences (rest.map (suppress head))).map (fun e => e.value state)) =
        (selected ((rest.map (suppress head)).map (fun e => e.value state))).eraseDups := by simpa using ih
    have suppressed := selected_suppress head rest state
    dsimp only [RouteSlot.value] at step suppressed
    simp only [firstOccurrences, List.map_cons, selected_cons, RouteSlot.value]
    by_cases active : head.live.value state = true
    · simp only [active, ite_true]
      rw [step, suppressed, List.eraseDups_cons]
      simp [RouteSlot.value, active, Bool.beq_eq_decide_eq, eq_comm]
    · simp only [Bool.eq_false_iff.mpr active, Bool.false_eq_true, ite_false]
      rw [step, suppressed]
      simp [RouteSlot.value, active]

/-- Equality of two selected streams. Inactive slots are skipped; active slots
are compared in order. The consumed output position is the rank of the first
occurrence among preceding active first-occurrence flags. -/
def orderedExpression {n width : Nat} :
    List (RouteSlot n width) → List (RouteSlot n width) → Expr n
  | [], right => Expr.all (right.map fun entry => entry.live.neg)
  | left, [] => Expr.all (left.map fun entry => entry.live.neg)
  | head :: rest, other :: tail =>
      head.live.choose
        (other.live.choose
          ((fieldEqual head.payload other.payload).conj (orderedExpression rest tail))
          (orderedExpression (head :: rest) tail))
        (orderedExpression rest (other :: tail))
termination_by left right => left.length + right.length

theorem selected_empty_iff {α : Type} (values : List (Bool × α)) :
    selected values = [] ↔ ∀ entry ∈ values, entry.1 = false := by
  simp only [selected, List.filterMap_eq_nil_iff]
  constructor
  · intro empty entry member
    have h := empty entry member
    exact (by simpa using h)
  · intro empty entry member
    simp [empty entry member]

theorem orderedExpression_correct {n width : Nat}
    (left right : List (RouteSlot n width)) (state : Bits) :
    (orderedExpression left right).value state =
      decide (selected (left.map (fun e => e.value state)) =
        selected (right.map (fun e => e.value state))) := by
  induction left, right using orderedExpression.induct with
  | case1 right =>
    apply Bool.eq_iff_iff.mpr
    simp only [orderedExpression, Expr.value_all, List.all_map, Function.comp_def,
      List.all_eq_true, Expr.value, Bool.not_eq_true', decide_eq_true_eq,
      List.map_nil, selected_nil]
    rw [eq_comm, selected_empty_iff]
    simp [RouteSlot.value, Expr.value]
  | case2 left nonempty =>
    apply Bool.eq_iff_iff.mpr
    simp only [orderedExpression, Expr.value_all, List.all_map, List.all_eq_true, Expr.value,
      Bool.not_eq_true', decide_eq_true_eq, List.map_nil]
    change _ ↔ selected _ = []
    rw [selected_empty_iff]
    simp [RouteSlot.value, Expr.value]
  | case3 head rest other tail both skipRight skipLeft =>
    simp only [orderedExpression, _root_.DLDS.ProofSearch.GridSearch.choose_value, Expr.value, fieldEqual_value,
      both, skipRight, skipLeft]
    by_cases headActive : head.live.value state = true <;>
      by_cases otherActive : other.live.value state = true <;>
      simp [selected, RouteSlot.value, headActive, otherActive]


end DLDS.Search.Circuit
