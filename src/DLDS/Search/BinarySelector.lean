import DLDS.Search.LocalTests


namespace DLDS.Search.BinarySelector

open DLDS.Flow.Positions DLDS.Flow.Certificate
open DLDS.Flow.Certificate (Accepted)
open DLDS.Flow (Kernel)

/-- The least binary width whose selector space covers every listed position. -/
def selectorWidth (d : Graph) := Nat.clog 2 (positions d).length

/-- Runs one listed check by binary index and accepts padding indices. -/
def binaryTest (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate)
    (i : Fin (2 ^ selectorWidth d)) : Bool :=
  match (positions d)[i.val]? with
  | some p => check k d c p
  | none => true

/-- Every listed position passes exactly when every binary selector passes. -/
theorem accepted_iff_binary (k : _root_.DLDS.Flow.Kernel) (d : Graph) (c : _root_.DLDS.Flow.Certificate) :
    _root_.DLDS.Flow.Certificate.Accepted k d c ↔ ∀ i, binaryTest k d c i = true := by
  rw [← positions_pass_iff]
  constructor
  · intro allPass i
    cases h : (positions d)[i.val]? with
    | none => simp [binaryTest, h]
    | some p => exact (by simpa [binaryTest, h] using allPass p (List.mem_iff_getElem?.mpr ⟨_, h⟩))
  · intro allPass p mem
    obtain ⟨j, hj, eq⟩ := List.mem_iff_getElem.mp mem
    let i : Fin (2 ^ selectorWidth d) := ⟨j, lt_of_lt_of_le hj (Nat.le_pow_clog (by decide : 1 < 2) _)⟩
    have atPos : (positions d)[j]? = some p := by simp [List.getElem?_eq_getElem hj, eq]
    simpa [binaryTest, i, atPos] using allPass i

/-- Binary padding leaves the selector space strictly smaller than twice the position count. -/
theorem selector_space_lt (d : Graph) : 2 ^ selectorWidth d < 2 * (positions d).length := by
  have count := position_count d
  have hn : 1 < (positions d).length := by omega
  have width := Nat.clog_pos (by decide : 1 < 2) hn
  have small := Nat.pow_pred_clog_lt_self (by decide : 1 < 2) hn
  change 2 ^ (Nat.clog 2 (positions d).length - 1) < (positions d).length at small
  unfold selectorWidth
  conv_lhs => rw [show Nat.clog 2 (positions d).length = (Nat.clog 2 (positions d).length - 1) + 1 by omega, pow_succ]
  omega


/-- Fixing one failing selector bounds the number of pairs by the selector count times the number of failures. -/
theorem failed_selector_count {X : Type*} [Fintype X] {n : Nat} (C : X → Bool)
    (test : Fin n → Bool) (i : Fin n) (hi : test i = false) :
    Fintype.card (X × Fin n) ≤ n * Fintype.card {p : X × Fin n // (C p.1 && test p.2) = false} := by
  let dummy : Unit → Bool := fun _ => true
  let e : {p // LocalTests.combinedTest C test dummy p = false} ≃
      {p : X × Fin n // (C p.1 && test p.2) = false} := {
    toFun := fun p => ⟨(p.val.1, p.val.2.1), by simpa [LocalTests.combinedTest, dummy] using p.property⟩
    invFun := fun p => ⟨(p.val.1, p.val.2, ()), by simpa [LocalTests.combinedTest, dummy] using p.property⟩
    left_inv := fun _ => rfl
    right_inv := fun _ => rfl }
  have h := LocalTests.zeros_of_local_failure C test dummy i hi
  rw [Fintype.card_congr e] at h
  simpa only [Fintype.card_prod, Fintype.card_unit, Fintype.card_fin, Nat.mul_one] using h

/-- A rejected certificate gives at least one failing binary choice per slice of the first coordinate. -/
theorem rejected_binary_density {X : Type*} [Fintype X] (C : X → Bool) (k : _root_.DLDS.Flow.Kernel)
    (d : Graph) (c : _root_.DLDS.Flow.Certificate) (h : ¬ _root_.DLDS.Flow.Certificate.Accepted k d c) :
    Fintype.card (X × Fin (2 ^ selectorWidth d)) ≤ 2 * (positions d).length *
      Fintype.card {p : X × Fin (2 ^ selectorWidth d) // (C p.1 && binaryTest k d c p.2) = false} := by
  classical
  obtain ⟨i, hi⟩ := Classical.not_forall.mp (fun pass => h ((accepted_iff_binary k d c).mpr pass))
  exact (failed_selector_count C _ i (by simpa using hi)).trans
    (Nat.mul_le_mul_right _ (selector_space_lt d).le)

end DLDS.Search.BinarySelector
