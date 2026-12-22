import DLDS.Compression.Driver.IndexedScheduler
import DLDS.Size.Bits.DecodeBudget

 

open DLDS.Encoding.BitCost
namespace DLDS.Size.VerifyCost

theorem list_count (f : α → Nat) (pos : ∀ x, 1 ≤ f x) (xs : List α) :
    xs.length ≤ (xs.map f).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih => have := pos x; simp only [List.length_cons,List.map_cons,List.sum_cons]; omega

theorem member_cost (f : α → Nat) (xs : List α) (x : α) (h : x ∈ xs) :
    f x ≤ DLDS.Encoding.BitCost.Cost.list f xs := by
  have : f x ≤ (xs.map f).sum := by
    induction xs with
    | nil => simp at h
    | cons y ys ih =>
      simp only [List.mem_cons] at h
      rcases h with rfl | h
      · simp
      · have := ih h; simp only [List.map_cons,List.sum_cons]; omega
  unfold DLDS.Encoding.BitCost.Cost.list; omega

theorem string_count (s : String) : s.length ≤ DLDS.Encoding.BitCost.Cost.list (fun c : Char => DLDS.Encoding.BitCost.Cost.numeral c.toNat) s.toList := by
  have := list_count (fun c : Char => DLDS.Encoding.BitCost.Cost.numeral c.toNat)
    (fun c => DLDS.Encoding.BitCost.Decode.numeral_positive c.toNat) s.toList
  simp only [String.length_toList] at this
  unfold DLDS.Encoding.BitCost.Cost.list; omega

def formulaRun : Formula → Formula → Bool × Nat
  | .atom s, .atom t => (decide (s=t),32*(1+s.length+t.length))
  | .implication a b, .implication c d =>
      let p := formulaRun a c
      let q := formulaRun b d
      (p.1 && q.1,8+p.2+q.2)
  | _,_ => (false,8)

theorem formula_result (a b : Formula) : (formulaRun a b).1 = decide (a=b) := by
  induction a generalizing b with
  | atom s => cases b <;> simp [formulaRun]
  | implication l r ha hb => cases b <;> simp [formulaRun,ha,hb]

theorem formula_positive (a : Formula) : 1 ≤ DLDS.Encoding.BitCost.Cost.formula a := by cases a <;> simp only [DLDS.Encoding.BitCost.Cost.formula] <;> omega

theorem formula_bound (a b : Formula) :
    (formulaRun a b).2 ≤ 32*(DLDS.Encoding.BitCost.Cost.formula a+DLDS.Encoding.BitCost.Cost.formula b) := by
  induction a generalizing b with
  | atom s =>
    cases b with
    | atom t => have := string_count s; have := string_count t; simp only [formulaRun,DLDS.Encoding.BitCost.Cost.formula]; omega
    | implication c d => simp only [formulaRun,DLDS.Encoding.BitCost.Cost.formula]; omega
  | implication l r ha hb =>
    cases b with
    | atom s => simp only [formulaRun,DLDS.Encoding.BitCost.Cost.formula]; omega
    | implication c d => have := ha c; have := hb d; simp only [formulaRun,DLDS.Encoding.BitCost.Cost.formula]; omega

/-- Natural comparisons pay binary operand widths, including zero. -/
def natRun (a b : Nat) : Bool × Nat := (decide (a=b),8*(1+a.size+b.size))

def naturalsRun : List Nat → List Nat → Bool × Nat
  | [],[] => (true,8)
  | a::as,b::bs =>
      let p := natRun a b
      let q := naturalsRun as bs
      (p.1 && q.1,8+p.2+q.2)
  | _,_ => (false,8)

theorem naturals_result (as bs : List Nat) : (naturalsRun as bs).1 = decide (as=bs) := by
  induction as generalizing bs with
  | nil => cases bs <;> simp [naturalsRun]
  | cons a as ih => cases bs <;> simp [naturalsRun,natRun,ih]

theorem naturals_bound (as bs : List Nat) :
    (naturalsRun as bs).2 ≤ 16*(1+(as.map DLDS.Encoding.BitCost.Cost.numeral).sum+(bs.map DLDS.Encoding.BitCost.Cost.numeral).sum) := by
  induction as generalizing bs with
  | nil => cases bs <;> simp [naturalsRun]; omega
  | cons a as ih =>
    cases bs with
    | nil => simp [naturalsRun]; omega
    | cons b bs =>
      have := ih bs
      simp only [naturalsRun,natRun,List.map_cons,List.sum_cons,DLDS.Encoding.BitCost.Cost.numeral] at *
      omega

/-- Compares vertex numbers, levels, formulas, flags and past-number lists, returning equality and the sum of the component costs plus sixteen. -/
def vertexRun (a b : Vertex) : Bool × Nat :=
  let n := natRun a.NUMBER b.NUMBER
  let l := natRun a.LEVEL b.LEVEL
  let f := formulaRun a.FORMULA b.FORMULA
  let p := naturalsRun a.PAST b.PAST
  (n.1 && l.1 && f.1 && decide (a.HYPOTHESIS=b.HYPOTHESIS) &&
    decide (a.COLLAPSED=b.COLLAPSED) && p.1,16+n.2+l.2+f.2+p.2)

theorem vertex_result (a b : Vertex) : (vertexRun a b).1 = decide (a=b) := by
  simp only [vertexRun,natRun,formula_result,naturals_result]
  cases a; cases b
  simp [Vertex.node.injEq,Bool.and_assoc]

theorem vertex_bound (a b : Vertex) :
    (vertexRun a b).2 ≤ 32*(DLDS.Encoding.BitCost.Cost.vertex a+DLDS.Encoding.BitCost.Cost.vertex b) := by
  have := formula_bound a.FORMULA b.FORMULA
  have := naturals_bound a.PAST b.PAST
  simp only [vertexRun,natRun,DLDS.Encoding.BitCost.Cost.vertex,DLDS.Encoding.BitCost.Cost.list,DLDS.Encoding.BitCost.Cost.numeral]
  omega

end DLDS.Size.VerifyCost
