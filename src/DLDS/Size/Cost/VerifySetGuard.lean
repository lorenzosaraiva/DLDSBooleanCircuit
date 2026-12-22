import DLDS.Size.Cost.VerifyEquality

 

open DLDS.Encoding.BitCost
namespace DLDS.Size.VerifyCost

/-- These combinators short-circuit and charge dispatch/call/result cells. -/
def anyRun (test : α → Bool × Nat) : List α → Bool × Nat
  | [] => (false,8)
  | x::xs =>
      let c := test x
      if c.1 then (true,8+c.2)
      else let t := anyRun test xs; (t.1,8+c.2+t.2)

def allRun (test : α → Bool × Nat) : List α → Bool × Nat
  | [] => (true,8)
  | x::xs =>
      let c := test x
      if c.1 then let t := allRun test xs; (t.1,8+c.2+t.2)
      else (false,8+c.2)

theorem any_result (f : α → Bool × Nat) (xs : List α) :
    (anyRun f xs).1 = xs.any (fun x => (f x).1) := by
  induction xs with
  | nil => rfl
  | cons x xs ih => cases h : (f x).1 <;> simp [anyRun,h,ih]

theorem all_result (f : α → Bool × Nat) (xs : List α) :
    (allRun f xs).1 = xs.all (fun x => (f x).1) := by
  induction xs with
  | nil => rfl
  | cons x xs ih => cases h : (f x).1 <;> simp [allRun,h,ih]

theorem any_bound (f : α → Bool × Nat) (xs : List α) (K : Nat)
    (h : ∀ x ∈ xs, (f x).2 ≤ K) : (anyRun f xs).2 ≤ xs.length*(8+K)+8 := by
  induction xs with
  | nil => simp [anyRun]
  | cons x xs ih =>
    have hx := h x (by simp)
    have ht := ih (fun y hy => h y (by simp [hy]))
    cases e : (f x).1 <;> simp only [anyRun,e,Bool.false_eq_true,if_false,if_true,List.length_cons] <;> nlinarith

theorem all_bound (f : α → Bool × Nat) (xs : List α) (K : Nat)
    (h : ∀ x ∈ xs, (f x).2 ≤ K) : (allRun f xs).2 ≤ xs.length*(8+K)+8 := by
  induction xs with
  | nil => simp [allRun]
  | cons x xs ih =>
    have hx := h x (by simp)
    have ht := ih (fun y hy => h y (by simp [hy]))
    cases e : (f x).1 <;> simp only [allRun,e,Bool.false_eq_true,if_false,if_true,List.length_cons] <;> nlinarith

def subsetRun (xs ys : List Formula) :=
  allRun (fun x => anyRun (fun y => formulaRun y x) ys) xs

def setGuardRun (xs ys : List Formula) : Bool × Nat :=
  let p := subsetRun xs ys
  if p.1 then let q := subsetRun ys xs; (q.1,8+p.2+q.2)
  else (false,8+p.2)

theorem subset_result (xs ys : List Formula) :
    (subsetRun xs ys).1 = xs.all (fun x => ys.any (fun y => decide (y=x))) := by
  simp [subsetRun,all_result,any_result,formula_result]

theorem setGuard_result (xs ys : List Formula) :
    (setGuardRun xs ys).1 = DLDS.Flow.Routes.depSetEq xs ys := by
  simp only [setGuardRun,subset_result,DLDS.Flow.Routes.depSetEq]
  cases h : xs.all (fun x => ys.any (fun y => decide (y=x))) <;>
    simp [h]

theorem subset_bound (xs ys : List Formula) (K : Nat)
    (hx : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula xs ≤ K) (hy : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula ys ≤ K) :
    (subsetRun xs ys).2 ≤ K*(16+K*(8+64*K))+8 := by
  have nx := list_count DLDS.Encoding.BitCost.Cost.formula formula_positive xs
  have ny := list_count DLDS.Encoding.BitCost.Cost.formula formula_positive ys
  have lx : xs.length ≤ K := by unfold DLDS.Encoding.BitCost.Cost.list at hx; omega
  have ly : ys.length ≤ K := by unfold DLDS.Encoding.BitCost.Cost.list at hy; omega
  have h : (subsetRun xs ys).2 ≤ xs.length*(8+(ys.length*(8+64*K)+8))+8 := by
    apply all_bound
    intro x hmem
    apply any_bound
    intro y hmem'
    have ax := (member_cost DLDS.Encoding.BitCost.Cost.formula xs x hmem).trans hx
    have ay := (member_cost DLDS.Encoding.BitCost.Cost.formula ys y hmem').trans hy
    exact (formula_bound y x).trans (by omega)
  apply h.trans
  calc
    _ ≤ K*(8+(K*(8+64*K)+8))+8 := by gcongr
    _ = K*(16+K*(8+64*K))+8 := by ring

theorem setGuard_bound (xs ys : List Formula) :
    (setGuardRun xs ys).2 ≤ 160*(1+DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula xs+DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula ys)^3 := by
  let K := DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula xs+DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula ys
  have hx : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula xs ≤ K := by dsimp [K]; omega
  have hy : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula ys ≤ K := by dsimp [K]; omega
  have hp := subset_bound xs ys K hx hy
  have hq := subset_bound ys xs K hy hx
  simp only [setGuardRun]
  split <;> dsimp only
  all_goals
    simp only [Nat.add_assoc]
    change _ ≤ 160*(1+K)^3
    nlinarith [Nat.zero_le (K^2),Nat.zero_le (K^3)]

end DLDS.Size.VerifyCost
