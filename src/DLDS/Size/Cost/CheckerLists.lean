import Mathlib.Analysis.Normed.Ring.Lemmas

 

namespace DLDS.Size.CheckerCost

@[elab_as_elim] theorem length_induction {motive : List α → Prop}
    (ind : ∀ xs, (∀ ys, ys.length < xs.length → motive ys) → motive xs)
    (xs : List α) : motive xs :=
  (measure (fun ys : List α => ys.length)).wf.induction xs ind

def filterRun (test : α → Bool × Nat) : List α → List α × Nat
  | [] => ([],8)
  | x::xs =>
      let c := test x
      let t := filterRun test xs
      (if c.1 then x::t.1 else t.1,8+c.2+t.2)

theorem filter_result (test : α → Bool × Nat) (xs : List α) :
    (filterRun test xs).1 = xs.filter (fun x => (test x).1) := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp only [filterRun,List.filter_cons,ih]

theorem filter_bound (test : α → Bool × Nat) (xs : List α) (C : Nat)
    (h : ∀ x ∈ xs, (test x).2 ≤ C) :
    (filterRun test xs).2 ≤ xs.length*(C+8)+8 := by
  induction xs with
  | nil => simp [filterRun]
  | cons x xs ih =>
    have hx := h x (by simp)
    have ht := ih (fun y hy => h y (by simp [hy]))
    simp only [filterRun,List.length_cons]
    nlinarith

def dedupRun (eq : α → α → Bool × Nat) : (xs : List α) → List α × Nat
  | [] => ([],8)
  | x::xs =>
      let f := filterRun (fun y => let c := eq y x; (!c.1,c.2+8)) xs
      let t := dedupRun eq f.1
      (x::t.1,8+f.2+t.2)
termination_by xs => xs.length
decreasing_by
  rw [filter_result]
  have := List.length_filter_le (fun y => !(eq y x).1) xs
  simp only [List.length_cons]
  omega

theorem dedup_result [BEq α] (eq : α → α → Bool × Nat)
    (correct : ∀ x y, (eq x y).1 = (x == y)) (xs : List α) :
    (dedupRun eq xs).1 = xs.eraseDups := by
  induction xs using length_induction with
  | ind xs ih =>
    cases xs with
    | nil => simp [dedupRun]
    | cons x xs =>
      simp only [dedupRun,filter_result,correct,List.eraseDups_cons]
      rw [ih (xs.filter fun y => !(y == x)) (by
        have := List.length_filter_le (fun y => !(y == x)) xs
        simp only [List.length_cons]; omega)]

theorem dedup_bound (eq : α → α → Bool × Nat) (xs : List α) (C : Nat)
    (h : ∀ x ∈ xs, ∀ y ∈ xs, (eq x y).2 ≤ C) :
    (dedupRun eq xs).2 ≤ (xs.length+1)^2*(C+32) := by
  induction xs using length_induction with
  | ind xs ih =>
    cases xs with
    | nil => simp [dedupRun]
    | cons x xs =>
      let f := filterRun (fun y => let c := eq y x; (!c.1,c.2+8)) xs
      have fl : f.1.length ≤ xs.length := by
        dsimp [f]; rw [filter_result]; exact List.length_filter_le _ _
      have fm : ∀ y ∈ f.1, y ∈ xs := by
        intro y hy; dsimp [f] at hy; rw [filter_result] at hy
        exact (List.mem_filter.mp hy).1
      have fc : f.2 ≤ xs.length*(C+16)+8 := by
        have hf := filter_bound (fun y => let c := eq y x; (!c.1,c.2+8)) xs (C+8)
          (fun y hy => Nat.add_le_add_right (h y (by simp [hy]) x (by simp)) 8)
        simpa [f,Nat.add_assoc] using hf
      have tc := ih f.1 (by simp only [List.length_cons]; omega)
        (fun a ha b hb => h a (by simp [fm a ha]) b (by simp [fm b hb]))
      have tb : (dedupRun eq f.1).2 ≤ (xs.length+1)^2*(C+32) := tc.trans (by gcongr)
      rw [dedupRun]
      change 8+f.2+(dedupRun eq f.1).2 ≤ (List.length (x::xs)+1)^2*(C+32)
      simp only [List.length_cons]
      nlinarith [Nat.zero_le (xs.length*C)]

end DLDS.Size.CheckerCost
