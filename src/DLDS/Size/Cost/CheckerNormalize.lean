import DLDS.Size.Cost.CheckerLists
import DLDS.Size.Cost.CheckerOrder

 

open DLDS.Encoding.BitCost DLDS.Size.VerifyCost
namespace DLDS.Size.CheckerCost

def mergeRun (cmp : α → α → Bool × Nat) : List α → List α → List α × Nat
  | [],ys => (ys,8)
  | xs,[] => (xs,8)
  | x::xs,y::ys =>
      let c := cmp x y
      if c.1 then
        let t := mergeRun cmp xs (y::ys)
        (x::t.1,8+c.2+t.2)
      else
        let t := mergeRun cmp (x::xs) ys
        (y::t.1,8+c.2+t.2)
termination_by xs ys => xs.length+ys.length

theorem merge_result (cmp : α → α → Bool × Nat) (xs ys : List α) :
    (mergeRun cmp xs ys).1 = xs.merge ys (fun a b => (cmp a b).1) := by
  induction xs generalizing ys with
  | nil => simp [mergeRun,List.merge]
  | cons x xs ih =>
    induction ys with
    | nil => simp [mergeRun,List.merge]
    | cons y ys jh => simp only [mergeRun,List.merge]; split <;> simp [ih,jh]

theorem merge_bound (cmp : α → α → Bool × Nat) (xs ys : List α) (C : Nat)
    (h : ∀ x ∈ xs, ∀ y ∈ ys, (cmp x y).2 ≤ C) :
    (mergeRun cmp xs ys).2 ≤ (xs.length+ys.length)*(C+8)+8 := by
  induction xs generalizing ys with
  | nil => simp [mergeRun]
  | cons x xs ih =>
    induction ys with
    | nil => simp [mergeRun]
    | cons y ys jh =>
      have cc := h x (by simp) y (by simp)
      have left := ih (y::ys) (fun a ha b hb => h a (by simp [ha]) b hb)
      have right := jh (fun a ha b hb => h a ha b (by simp [hb]))
      simp only [List.length_cons] at left right
      simp only [mergeRun,List.length_cons]
      split <;> dsimp only <;> nlinarith

def lengthCharge : List α → Nat
  | [] => 8
  | _::xs => 16+16*(xs.length+1).size+lengthCharge xs

def splitCharge : Nat → List α → Nat
  | 0,_ => 8
  | _,[] => 8
  | n+1,_::xs => 32+16*(n+1).size+splitCharge n xs

theorem lengthCharge_bound (xs : List α) : lengthCharge xs ≤ 32*(xs.length+1)^2 := by
  induction xs with
  | nil => simp [lengthCharge]
  | cons x xs ih =>
    have h := DLDS.Encoding.BitCost.Decode.size_self (xs.length+1)
    simp only [lengthCharge,List.length_cons]; nlinarith

theorem splitCharge_bound (n : Nat) (xs : List α) :
    splitCharge n xs ≤ (xs.length+1)*(40+16*n.size) := by
  induction n generalizing xs with
  | zero => simp [splitCharge]; omega
  | succ n ih =>
    cases xs with
    | nil => simp [splitCharge]; omega
    | cons x xs =>
      have h := ih xs
      have sz := Nat.size_le_size (Nat.le_succ n)
      have b : splitCharge n xs ≤ (xs.length+1)*(40+16*(n+1).size) := h.trans (by gcongr)
      simp only [splitCharge,List.length_cons]; nlinarith

def splitterCharge (xs : List α) :=
  lengthCharge xs+32*(1+xs.length.size)+splitCharge ((xs.length+1)/2) xs

theorem splitterCharge_bound (xs : List α) : splitterCharge xs ≤ 128*(xs.length+1)^2 := by
  have l := lengthCharge_bound xs
  have s := splitCharge_bound ((xs.length+1)/2) xs
  have hsz : ((xs.length+1)/2).size ≤ xs.length+1 :=
    (DLDS.Encoding.BitCost.Decode.size_self _).trans (Nat.div_le_self _ _)
  have sb : splitCharge ((xs.length+1)/2) xs ≤ (xs.length+1)*(40+16*(xs.length+1)) := s.trans (by gcongr)
  have sz := DLDS.Encoding.BitCost.Decode.size_self xs.length
  unfold splitterCharge; nlinarith

def sortRun (cmp : α → α → Bool × Nat) : (xs : List α) → List α × Nat
  | [] => ([],8)
  | [a] => ([a],8)
  | a::b::xs =>
      let lr := List.MergeSort.Internal.splitInTwo ⟨a::b::xs,rfl⟩
      have hl := lr.1.2
      have hr := lr.2.2
      let l := sortRun cmp lr.1.1
      let r := sortRun cmp lr.2.1
      let m := mergeRun cmp l.1 r.1
      (m.1,splitterCharge (a::b::xs)+l.2+r.2+m.2)
termination_by xs => xs.length
decreasing_by
  all_goals
    have h1 := (List.MergeSort.Internal.splitInTwo ⟨a::b::xs,rfl⟩).1.2
    have h2 := (List.MergeSort.Internal.splitInTwo ⟨a::b::xs,rfl⟩).2.2
    simp only [List.length_cons] at *
    omega

theorem sort_result (cmp : α → α → Bool × Nat) (xs : List α) :
    (sortRun cmp xs).1 = xs.mergeSort (fun a b => (cmp a b).1) := by
  induction xs using length_induction with
  | ind xs ih =>
    cases xs with
    | nil => simp [sortRun]
    | cons a xs =>
      cases xs with
      | nil => simp [sortRun]
      | cons b xs =>
        let lr := List.MergeSort.Internal.splitInTwo ⟨a::b::xs,rfl⟩
        have hl := lr.1.2
        have hr := lr.2.2
        have il := ih lr.1.1 (by simp only [List.length_cons] at *; omega)
        have ir := ih lr.2.1 (by simp only [List.length_cons] at *; omega)
        rw [sortRun,List.mergeSort]
        change (mergeRun cmp (sortRun cmp lr.1.1).1 (sortRun cmp lr.2.1).1).1 = _
        rw [merge_result,il,ir]

theorem sort_bound (cmp : α → α → Bool × Nat) (xs : List α) (C : Nat)
    (h : ∀ x ∈ xs, ∀ y ∈ xs, (cmp x y).2 ≤ C) :
    (sortRun cmp xs).2 ≤ (xs.length+1)^3*(C+128) := by
  induction xs using length_induction with
  | ind xs ih =>
    cases xs with
    | nil => simp [sortRun]
    | cons a xs =>
      cases xs with
      | nil => simp [sortRun]
      | cons b xs =>
        let lr := List.MergeSort.Internal.splitInTwo ⟨a::b::xs,rfl⟩
        have hl := lr.1.2
        have hr := lr.2.2
        have lm : ∀ x ∈ lr.1.1, x ∈ a::b::xs := by
          intro x hx
          change x ∈ ((a::b::xs).splitAt (((a::b::xs).length+1)/2)).1 at hx
          rw [List.splitAt_eq] at hx
          exact List.mem_of_mem_take hx
        have rm : ∀ x ∈ lr.2.1, x ∈ a::b::xs := by
          intro x hx
          change x ∈ ((a::b::xs).splitAt (((a::b::xs).length+1)/2)).2 at hx
          rw [List.splitAt_eq] at hx
          exact List.mem_of_mem_drop hx
        have il := ih lr.1.1 (by simp only [List.length_cons] at *; omega)
          (fun x hx y hy => h x (lm x hx) y (lm y hy))
        have ir := ih lr.2.1 (by simp only [List.length_cons] at *; omega)
          (fun x hx y hy => h x (rm x hx) y (rm y hy))
        have sl : (sortRun cmp lr.1.1).1.length = lr.1.1.length := by rw [sort_result,List.length_mergeSort]
        have sr : (sortRun cmp lr.2.1).1.length = lr.2.1.length := by rw [sort_result,List.length_mergeSort]
        have mc := merge_bound cmp (sortRun cmp lr.1.1).1 (sortRun cmp lr.2.1).1 C (by
          intro x hx y hy
          rw [sort_result,List.mem_mergeSort] at hx hy
          exact h x (lm x hx) y (rm y hy))
        rw [sl,sr] at mc
        have sum : lr.1.1.length+lr.2.1.length = xs.length+2 := by
          simp only [List.length_cons] at hl hr; omega
        have lp : 1 ≤ lr.1.1.length := by simp only [List.length_cons] at hl; omega
        have rp : 1 ≤ lr.2.1.length := by simp only [List.length_cons] at hr; omega
        have prod : 1 ≤ lr.1.1.length*lr.2.1.length := by nlinarith
        have power : (lr.1.1.length+1)^3+(lr.2.1.length+1)^3+
            (xs.length+3)^2+(xs.length+2) ≤ (xs.length+3)^3 := by
          have ha : lr.1.1.length-1+1=lr.1.1.length := Nat.sub_add_cancel lp
          have mul := Nat.mul_le_mul_left (lr.1.1.length-1) rp
          have ab : lr.1.1.length+lr.2.1.length ≤ lr.1.1.length*lr.2.1.length+1 := by nlinarith
          have mul2 := Nat.mul_le_mul_left (lr.1.1.length+lr.2.1.length) ab
          have heq : xs.length+3 = lr.1.1.length+lr.2.1.length+1 := by omega
          rw [heq,← sum]
          nlinarith
        have bc := Nat.mul_le_mul_right (C+128) power
        have splitCost := splitterCharge_bound (a::b::xs)
        simp only [List.length_cons] at splitCost
        rw [sortRun]
        change splitterCharge (a::b::xs)+(sortRun cmp lr.1.1).2+(sortRun cmp lr.2.1).2+
          (mergeRun cmp (sortRun cmp lr.1.1).1 (sortRun cmp lr.2.1).1).2 ≤ _
        simp only [List.length_cons]
        nlinarith

def normalizeRun (xs : List Formula) : List Formula × Nat :=
  let d := dedupRun formulaRun xs
  let s := sortRun leRun d.1
  (s.1,8+d.2+s.2)

theorem normalize_result (xs : List Formula) : (normalizeRun xs).1 = _root_.DLDS.Flow.normalizeDep xs := by
  simp only [normalizeRun,sort_result,le_result]
  rw [dedup_result formulaRun (fun a b => by simpa using formula_result a b)]
  rfl

end DLDS.Size.CheckerCost
