import DLDS.Size.Cost.VerifyEquality

 

open DLDS.Encoding.BitCost DLDS.Size.VerifyCost
namespace DLDS.Size.CheckerCost

def ltRun : Formula → Formula → Bool × Nat
  | .atom s,.atom t => (decide (compare s t = .lt),32*(1+s.length+t.length))
  | .atom _,.implication _ _ => (true,8)
  | .implication _ _,.atom _ => (false,8)
  | .implication a b,.implication c d =>
      let l := ltRun a c
      let e := formulaRun a c
      let r := ltRun b d
      (l.1 || (e.1 && r.1),8+l.2+e.2+r.2)

theorem lt_result (a b : Formula) : (ltRun a b).1 = decide (a < b) := by
  induction a generalizing b with
  | atom s => cases b <;> simp [ltRun,LT.lt,Formula.lt]
  | implication l r hl hr =>
    cases b <;> simp [ltRun,LT.lt,Formula.lt,hl,hr,formula_result]
    apply Bool.eq_iff_iff.mpr
    simp

theorem lt_bound (a b : Formula) :
    (ltRun a b).2 ≤ 64*(DLDS.Encoding.BitCost.Cost.formula a+DLDS.Encoding.BitCost.Cost.formula b)^2 := by
  induction a generalizing b with
  | atom s =>
    cases b with
    | atom t =>
      have := string_count s; have := string_count t
      simp only [ltRun,DLDS.Encoding.BitCost.Cost.formula]
      nlinarith
    | implication c d =>
      simp only [ltRun]
      have h : 0 < (DLDS.Encoding.BitCost.Cost.formula (.atom s)+DLDS.Encoding.BitCost.Cost.formula (.implication c d))^2 := by
        have := formula_positive (.atom s); positivity
      omega
  | implication l r hl hr =>
    cases b with
    | atom s =>
      simp only [ltRun]
      have h : 0 < (DLDS.Encoding.BitCost.Cost.formula (.implication l r)+DLDS.Encoding.BitCost.Cost.formula (.atom s))^2 := by
        have := formula_positive (.atom s); positivity
      omega
    | implication c d =>
      have := hl c; have := hr d; have := formula_bound l c
      have hp := formula_positive r; have hq := formula_positive d
      simp only [ltRun,DLDS.Encoding.BitCost.Cost.formula]
      nlinarith [Nat.zero_le ((DLDS.Encoding.BitCost.Cost.formula l+DLDS.Encoding.BitCost.Cost.formula c)*(DLDS.Encoding.BitCost.Cost.formula r+DLDS.Encoding.BitCost.Cost.formula d))]

def leRun (a b : Formula) : Bool × Nat :=
  let l := ltRun a b
  let e := formulaRun a b
  (l.1 || e.1,8+l.2+e.2)

theorem le_result (a b : Formula) : (leRun a b).1 = Formula.leB a b := by
  simp [leRun,lt_result,formula_result,Formula.leB]

theorem le_bound (a b : Formula) :
    (leRun a b).2 ≤ 128*(1+DLDS.Encoding.BitCost.Cost.formula a+DLDS.Encoding.BitCost.Cost.formula b)^2 := by
  have := lt_bound a b; have := formula_bound a b
  simp only [leRun]
  nlinarith

end DLDS.Size.CheckerCost
