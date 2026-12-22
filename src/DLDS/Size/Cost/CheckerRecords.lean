import DLDS.Size.Cost.CheckerPayload
import DLDS.Size.Cost.ProductionListBounds

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Encoding.BitCost DLDS.Size.VerifyCost
namespace DLDS.Size.CheckerCost

def listEqRun (eq : α → α → Bool × Nat) : List α → List α → Bool × Nat
  | [],[] => (true,8)
  | x::xs,y::ys =>
      let c := eq x y
      let t := listEqRun eq xs ys
      (c.1 && t.1,8+c.2+t.2)
  | _,_ => (false,8)

theorem listEq_result [DecidableEq α] (eq : α → α → Bool × Nat)
    (correct : ∀ x y, (eq x y).1 = decide (x=y)) (xs ys : List α) :
    (listEqRun eq xs ys).1 = decide (xs=ys) := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp [listEqRun]
  | cons x xs ih => cases ys <;> simp [listEqRun,correct,ih]

theorem listEq_bound (eq : α → α → Bool × Nat) (w : α → Nat) (C : Nat)
    (positive : ∀ x, 1 ≤ w x) (charge : ∀ x y, (eq x y).2 ≤ C*(w x+w y))
    (xs ys : List α) :
    (listEqRun eq xs ys).2 ≤ (C+8)*(1+mass w xs+mass w ys) := by
  have base (n : Nat) : 8 ≤ (C+8)*(1+n) := calc
    8 ≤ (C+8)*1 := by omega
    _ ≤ (C+8)*(1+n) := Nat.mul_le_mul_left _ (by omega)
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => simp [listEqRun,mass]
    | cons y ys => simpa [listEqRun,mass] using base (mass w (y::ys))
  | cons x xs ih =>
    cases ys with
    | nil => simpa [listEqRun,mass] using base (mass w (x::xs))
    | cons y ys =>
      have ht := ih ys; have hc := charge x y
      have hx := positive x; have hy := positive y
      simp only [listEqRun,mass,List.map_cons,List.sum_cons] at *
      nlinarith

def formulasRun := listEqRun formulaRun

theorem formulas_result (xs ys : Dep) : (formulasRun xs ys).1 = decide (xs=ys) :=
  listEq_result _ formula_result _ _

theorem formulas_bound (xs ys : Dep) :
    (formulasRun xs ys).2 ≤ 40*(1+DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula xs+DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula ys) := by
  have h := listEq_bound formulaRun DLDS.Encoding.BitCost.Cost.formula 32 formula_positive formula_bound xs ys
  unfold DLDS.Encoding.BitCost.Cost.list mass at *
  exact h.trans (by omega)

def routeRun (a b : _root_.DLDS.Flow.Routes.Route) : Bool × Nat :=
  let d := formulasRun a.1 b.1
  let w := naturalsRun a.2 b.2
  (d.1 && w.1,8+d.2+w.2)

theorem route_result (a b : _root_.DLDS.Flow.Routes.Route) : (routeRun a b).1 = decide (a=b) := by
  simp only [routeRun,formulas_result,naturals_result]
  cases a; cases b; simp

theorem route_beq (a b : _root_.DLDS.Flow.Routes.Route) : (routeRun a b).1 = (a==b) := by
  rw [route_result]
  apply Bool.eq_iff_iff.mpr
  simp only [decide_eq_true_eq,beq_iff_eq]

theorem route_bound (a b : _root_.DLDS.Flow.Routes.Route) :
    (routeRun a b).2 ≤ 64*(DLDS.Encoding.BitCost.Cost.route a+DLDS.Encoding.BitCost.Cost.route b) := by
  have h := formulas_bound a.1 b.1
  have n := naturals_bound a.2 b.2
  dsimp only [routeRun]
  unfold DLDS.Encoding.BitCost.Cost.route DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral at *
  omega

def routesRun := listEqRun routeRun

theorem routes_result (xs ys : List _root_.DLDS.Flow.Routes.Route) : (routesRun xs ys).1 = decide (xs=ys) :=
  listEq_result _ route_result _ _

theorem routes_bound (xs ys : List _root_.DLDS.Flow.Routes.Route) :
    (routesRun xs ys).2 ≤ 72*(1+DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.route xs+DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.route ys) := by
  have h := listEq_bound routeRun DLDS.Encoding.BitCost.Cost.route 64 route_positive route_bound xs ys
  unfold DLDS.Encoding.BitCost.Cost.list mass at *
  exact h.trans (by omega)

def deductionRun (a b : Deduction) : Bool × Nat :=
  let s := vertexRun a.START b.START
  let t := vertexRun a.END b.END
  let c := natRun a.COLOUR b.COLOUR
  let d := formulasRun a.DEPENDENCY b.DEPENDENCY
  (s.1 && t.1 && c.1 && d.1,8+s.2+t.2+c.2+d.2)

theorem deduction_result (a b : Deduction) : (deductionRun a b).1 = decide (a=b) := by
  simp only [deductionRun,vertex_result,natRun,formulas_result]
  cases a; cases b; simp [Deduction.edge.injEq,Bool.and_assoc]

theorem deduction_bound (a b : Deduction) :
    (deductionRun a b).2 ≤ 64*(DLDS.Encoding.BitCost.Cost.deduction a+DLDS.Encoding.BitCost.Cost.deduction b) := by
  have := vertex_bound a.START b.START
  have := vertex_bound a.END b.END
  have := formulas_bound a.DEPENDENCY b.DEPENDENCY
  dsimp only [deductionRun,natRun]
  unfold DLDS.Encoding.BitCost.Cost.deduction DLDS.Encoding.BitCost.Cost.numeral at *
  omega

def ancestorRun (a b : Ancestral) : Bool × Nat :=
  let s := vertexRun a.START b.START
  let t := vertexRun a.END b.END
  let w := naturalsRun a.COLOURS b.COLOURS
  (s.1 && t.1 && w.1,8+s.2+t.2+w.2)

theorem ancestor_result (a b : Ancestral) : (ancestorRun a b).1 = decide (a=b) := by
  simp only [ancestorRun,vertex_result,naturals_result]
  cases a; cases b; simp [Ancestral.path.injEq,Bool.and_assoc]

theorem ancestor_bound (a b : Ancestral) :
    (ancestorRun a b).2 ≤ 64*(DLDS.Encoding.BitCost.Cost.ancestor a+DLDS.Encoding.BitCost.Cost.ancestor b) := by
  have := vertex_bound a.START b.START
  have := vertex_bound a.END b.END
  have := naturals_bound a.COLOURS b.COLOURS
  dsimp only [ancestorRun]
  unfold DLDS.Encoding.BitCost.Cost.ancestor DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral at *
  omega

end DLDS.Size.CheckerCost
