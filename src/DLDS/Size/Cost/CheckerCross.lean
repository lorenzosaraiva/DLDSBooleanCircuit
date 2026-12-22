import DLDS.Size.Cost.VerifySetGuard

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Encoding.BitCost DLDS.Size.VerifyCost
namespace DLDS.Size.CheckerCost

def mapRun (f : α → β × Nat) : List α → List β × Nat
  | [] => ([],8)
  | x::xs => let h := f x; let t := mapRun f xs; (h.1::t.1,8+h.2+t.2)

theorem map_result (f : α → β × Nat) (xs : List α) :
    (mapRun f xs).1 = xs.map (fun x => (f x).1) := by
  induction xs <;> simp [mapRun, *]

theorem map_bound (f : α → β × Nat) (xs : List α) (C : Nat)
    (h : ∀ x ∈ xs, (f x).2 ≤ C) : (mapRun f xs).2 ≤ xs.length*(C+8)+8 := by
  induction xs with
  | nil => simp [mapRun]
  | cons x xs ih =>
    have hx := h x (by simp); have ht := ih (fun y hy => h y (by simp [hy]))
    dsimp only [mapRun]; simp only [List.length_cons]; nlinarith

def flatMapRun (f : α → List β × Nat) : List α → List β × Nat
  | [] => ([],8)
  | x::xs => let h := f x; let t := flatMapRun f xs
             (h.1++t.1,8+8*h.1.length+h.2+t.2)

theorem flatMap_result (f : α → List β × Nat) (xs : List α) :
    (flatMapRun f xs).1 = xs.flatMap (fun x => (f x).1) := by
  induction xs <;> simp [flatMapRun, *]

theorem flatMap_bound (f : α → List β × Nat) (xs : List α) (C L : Nat)
    (hc : ∀ x ∈ xs, (f x).2 ≤ C) (hl : ∀ x ∈ xs, (f x).1.length ≤ L) :
    (flatMapRun f xs).2 ≤ xs.length*(C+8*L+8)+8 := by
  induction xs with
  | nil => simp [flatMapRun]
  | cons x xs ih =>
    have hx := hc x (by simp); have lx := hl x (by simp)
    have ht := ih (fun y hy => hc y (by simp [hy])) (fun y hy => hl y (by simp [hy]))
    dsimp only [flatMapRun]; simp only [List.length_cons]; nlinarith

def consumeRun (colour : Nat) : ColourPath → Option ColourPath × Nat
  | [] => let c := natRun colour 0; (if c.1 then some [] else none,8+c.2)
  | h::t => let c := natRun colour h; (if c.1 then some t else none,8+c.2)


theorem consume_bound (c : Nat) (w : ColourPath) (K : Nat)
    (hc : DLDS.Encoding.BitCost.Cost.numeral c ≤ K) (hw : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral w ≤ K) :
    (consumeRun c w).2 ≤ 16+16*K := by
  cases w with
  | nil => dsimp [consumeRun,natRun]; unfold DLDS.Encoding.BitCost.Cost.numeral at hc; simp; omega
  | cons h t =>
    have hh := (member_cost DLDS.Encoding.BitCost.Cost.numeral (h::t) h (by simp)).trans hw
    dsimp [consumeRun,natRun]; unfold DLDS.Encoding.BitCost.Cost.numeral at hc hh; omega

def crossRun (u : Use Vertex) (r : _root_.DLDS.Flow.Routes.Route) : Option ColourPath × Nat :=
  let g := if u.label.isEmpty then (true,8) else setGuardRun r.1 u.label
  if g.1 then
    let c := consumeRun u.colour r.2
    (c.1,8+g.2+c.2)
  else (none,8+g.2)

theorem cross_result (u : Use Vertex) (r : _root_.DLDS.Flow.Routes.Route) : (crossRun u r).1 = cross u r := by
  cases he : u.label.isEmpty <;> cases hg : depSetEq r.1 u.label <;> cases hw : r.2 <;>
    simp [crossRun,DLDS.Flow.ProductionFlow.cross,consumeRun,natRun,consume,setGuard_result,he,hg,hw]

def crossBudget (K : Nat) := 32+16*K+160*(1+2*K)^3

theorem cross_bound (u : Use Vertex) (r : _root_.DLDS.Flow.Routes.Route) (K : Nat)
    (hu : DLDS.Encoding.BitCost.Cost.use u ≤ K) (hr : DLDS.Encoding.BitCost.Cost.route r ≤ K) :
    (crossRun u r).2 ≤ crossBudget K := by
  have hl : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula u.label ≤ K := by unfold DLDS.Encoding.BitCost.Cost.use at hu; omega
  have hd : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula r.1 ≤ K := by unfold DLDS.Encoding.BitCost.Cost.route at hr; omega
  have hw : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral r.2 ≤ K := by unfold DLDS.Encoding.BitCost.Cost.route at hr; omega
  have hn : DLDS.Encoding.BitCost.Cost.numeral u.colour ≤ K := by unfold DLDS.Encoding.BitCost.Cost.use at hu; omega
  have cc := consume_bound u.colour r.2 K hn hw
  have gc : (setGuardRun r.1 u.label).2 ≤ 160*(1+2*K)^3 :=
    (setGuard_bound _ _).trans (Nat.mul_le_mul_left 160
      (Nat.pow_le_pow_left (by omega) 3))
  unfold crossRun
  split <;> rename_i he
  all_goals dsimp only
  · simp; unfold crossBudget; omega
  · split <;> dsimp only <;> unfold crossBudget <;> omega

end DLDS.Size.CheckerCost
