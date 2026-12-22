import DLDS.Search.Circuit.Gadgets
import DLDS.ProofSearch.GridSearch.Encoding


open DLDS.Search.Circuit.Expr (choose)


 

namespace DLDS.ProofSearch.GridSearch
open DLDS.Flow.Semantic DLDS.Flow.Semantic.BranchingGrid DLDS.Search.Circuit

@[simp] theorem choose_value {n : Nat} (test yes no : Expr n) (bits : Bits) :
    (choose test yes no).value bits =
      if test.value bits then yes.value bits else no.value bits := by
  simp only [choose, Expr.value_disj, Expr.value]
  cases test.value bits <;> simp

def selectFirst {n : Nat} {α : Type} (keys : List α) (test value : α → Expr n)
    (fallback : Expr n := .constant false) : Expr n :=
  keys.foldr (fun key rest => choose (test key) (value key) rest) fallback

theorem selectFirst_value {n : Nat} {α : Type} (keys : List α)
    (test value : α → Expr n) (fallback : Expr n) (bits : Bits) :
    (selectFirst keys test value fallback).value bits =
      ((keys.find? (fun key => (test key).value bits)).map
        (fun key => (value key).value bits)).getD (fallback.value bits) := by
  induction keys with
  | nil => rfl
  | cons head tail ih =>
    simp only [selectFirst, List.foldr_cons, choose_value] at *
    rw [ih]
    simp only [List.find?_cons]
    cases (test head).value bits <;> rfl

def firstFlag {n count : Nat} (fields : Fin count → Expr n) (key : Fin count) : Expr n :=
  selectFirst (List.finRange count) fields (fun i => .constant (decide (i = key)))

theorem firstFlag_value {n count : Nat} (fields : Fin count → Expr n) (key : Fin count)
    (bits : Bits) :
    (firstFlag fields key).value bits =
      decide (firstSet (fun i => (fields i).value bits) = some key) := by
  rw [firstFlag, selectFirst_value]
  change ((firstSet (fun i => (fields i).value bits)).map
    (fun i => decide (i = key))).getD false = _
  cases firstSet (fun i => (fields i).value bits) <;> simp

def present {n count : Nat} (fields : Fin count → Expr n) : Expr n :=
  Expr.any ((List.finRange count).map fields)

theorem present_value {n count : Nat} (fields : Fin count → Expr n) (bits : Bits) :
    (present fields).value bits =
      (firstSet (fun i => (fields i).value bits)).isSome := by
  simp only [present, Expr.value_any, List.any_map, Function.comp_def, firstSet]
  rw [List.isSome_find?]

def lookup {n count : Nat} (selector : Fin count → Expr n) (values : Fin count → Expr n) : Expr n :=
  Expr.any ((List.finRange count).map fun i => .conj (selector i) (values i))

theorem lookup_value {n count : Nat} (selector values : Fin count → Expr n)
    (bits : Bits) (key : Option (Fin count))
    (selects : ∀ i, (selector i).value bits = decide (key = some i)) :
    (lookup selector values).value bits =
      (key.map fun i => (values i).value bits).getD false := by
  simp only [lookup, Expr.value_any, List.any_map, Function.comp_def, Expr.value]
  simp_rw [selects]
  cases key with
  | none => simp
  | some i =>
    simp only [Option.some.injEq, Option.map_some, Option.getD_some]
    cases h : (values i).value bits
    · apply Bool.eq_false_iff.mpr
      intro bad
      obtain ⟨j, _, hj⟩ := List.any_eq_true.mp bad
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hj
      have equal := hj.1
      have value := hj.2
      rw [← equal, h] at value
      cases value
    · apply List.any_eq_true.mpr
      exact ⟨i, List.mem_finRange i, by simp [h]⟩

def equivalent {n count : Nat} (left right : Fin count → Expr n) : Expr n :=
  lookup left right

theorem equivalent_value {n count : Nat} (left right : Fin count → Expr n)
    (bits : Bits) (a b : Option (Fin count))
    (hl : ∀ i, (left i).value bits = decide (a = some i))
    (hr : ∀ i, (right i).value bits = decide (b = some i)) :
    (equivalent left right).value bits =
      (a.isSome && decide (a = b)) := by
  rw [equivalent, lookup_value left right bits a hl]
  cases a with
  | none => simp
  | some i =>
    simp only [Option.map_some, Option.getD_some, Option.isSome_some, Bool.true_and, hr]
    congr 1
    exact propext eq_comm

end DLDS.ProofSearch.GridSearch
