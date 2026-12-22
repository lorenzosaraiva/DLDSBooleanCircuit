import DLDS.Size.Bits.ResidualSuffixes
import DLDS.Size.Cost.CheckerNormalize

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Encoding.BitCost DLDS.Size.VerifyCost
namespace DLDS.Size.CheckerCost

def mass (w : α → Nat) (xs : List α) := (xs.map w).sum

theorem mass_filter (w : α → Nat) (test : α → Bool) (xs : List α) :
    mass w (xs.filter test) ≤ mass w xs := by
  induction xs with
  | nil => simp [mass]
  | cons x xs ih => cases h : test x <;> simp [mass,List.filter_cons,h] at * <;> omega

theorem mass_dedup [BEq α] (w : α → Nat) (xs : List α) : mass w xs.eraseDups ≤ mass w xs := by
  induction xs using length_induction with
  | ind xs ih =>
    cases xs with
    | nil => simp [mass]
    | cons x xs =>
      have hf := mass_filter w (fun y => !(y == x)) xs
      have hl := List.length_filter_le (fun y => !(y == x)) xs
      have ht := ih (xs.filter fun y => !(y == x)) (by simp only [List.length_cons]; omega)
      rw [List.eraseDups_cons]
      simp only [mass,List.map_cons,List.sum_cons] at *
      omega

theorem normalize_mass (xs : Dep) : mass DLDS.Encoding.BitCost.Cost.formula (_root_.DLDS.Flow.normalizeDep xs) ≤ mass DLDS.Encoding.BitCost.Cost.formula xs := by
  have hp := (List.mergeSort_perm xs.eraseDups Formula.leB).map DLDS.Encoding.BitCost.Cost.formula
  have hs := hp.sum_eq
  change mass DLDS.Encoding.BitCost.Cost.formula (xs.eraseDups.mergeSort Formula.leB) ≤ _
  unfold mass
  rw [hs]
  exact mass_dedup _ _

theorem normalize_size (xs : Dep) : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula (_root_.DLDS.Flow.normalizeDep xs) ≤ DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula xs := by
  have hm := normalize_mass xs
  have hl : (_root_.DLDS.Flow.normalizeDep xs).length ≤ xs.length := by
    simp only [_root_.DLDS.Flow.normalizeDep,List.length_mergeSort]
    exact DLDS.Search.Circuit.eraseDups_length_le _
  have hw := Nat.size_le_size hl
  unfold DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral mass at *
  omega

theorem literal_filter (w : α → Nat) (f : α → Bool) (xs : List α) :
    DLDS.Encoding.BitCost.Cost.list w (xs.filter f) ≤ DLDS.Encoding.BitCost.Cost.list w xs := by
  have hm := mass_filter w f xs
  have hw := Nat.size_le_size (List.length_filter_le f xs)
  unfold DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral mass at *
  omega

theorem remove_size (xs : Dep) (a : Formula) : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula (depRemove xs a) ≤ DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula xs :=
  (normalize_size _).trans (literal_filter _ _ _)

theorem literal_append (w : α → Nat) (positive : ∀ x, 1 ≤ w x) (xs ys : List α) :
    DLDS.Encoding.BitCost.Cost.list w (xs++ys) ≤ 3*(DLDS.Encoding.BitCost.Cost.list w xs+DLDS.Encoding.BitCost.Cost.list w ys)+1 := by
  have hx := list_count w positive xs
  have hy := list_count w positive ys
  have hs := DLDS.Encoding.BitCost.Decode.size_self (xs.length+ys.length)
  simp only [DLDS.Encoding.BitCost.Cost.list,DLDS.Encoding.BitCost.Cost.numeral,List.length_append,List.map_append,List.sum_append]
  omega

theorem combinedRoutes_size (xs ys : Dep) : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula (mergeDependencies xs ys) ≤
    3*(DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula xs+DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula ys)+1 :=
  (normalize_size _).trans (literal_append _ formula_positive xs ys)

theorem literal_sublist (w : α → Nat) {xs ys : List α} (h : xs.Sublist ys) :
    DLDS.Encoding.BitCost.Cost.list w xs ≤ DLDS.Encoding.BitCost.Cost.list w ys := by
  have hm : mass w xs ≤ mass w ys := by
    induction h with
    | slnil => simp [mass]
    | cons a h ih => simp only [mass,List.map_cons,List.sum_cons] at *; omega
    | cons₂ a h ih => simp only [mass,List.map_cons,List.sum_cons] at *; omega
  have hw := Nat.size_le_size h.length_le
  unfold DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral mass at *
  omega

theorem crossing_size (u : Use Vertex) (r : _root_.DLDS.Flow.Routes.Route) (tail : ColourPath)
    (h : cross u r = some tail) : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral tail ≤ DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.numeral r.2 :=
  literal_sublist _ (DLDS.Flow.ProductionFlow.cross_suffix u r h).sublist

theorem stored_size (c : _root_.DLDS.Flow.Certificate) (v : Vertex) :
    DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.route (_root_.DLDS.Flow.Certificate.row c v) ≤ DLDS.Encoding.BitCost.Cost.certificate c+1 := by
  unfold _root_.DLDS.Flow.Certificate.row DLDS.Flow.Kernel.lookup _root_.DLDS.Flow.Routes.Rows.lookup?
  cases h : c.rows.find? (fun e => e.1 == v) with
  | none => simp [DLDS.Encoding.BitCost.Cost.list,DLDS.Encoding.BitCost.Cost.numeral]
  | some e =>
    have he : e ∈ c.rows := List.mem_of_find?_eq_some h
    have hc := member_cost DLDS.Encoding.BitCost.Cost.row c.rows e he
    have hs : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.route e.2 ≤ DLDS.Encoding.BitCost.Cost.row e := by unfold DLDS.Encoding.BitCost.Cost.row; omega
    simp only [Option.map_some,Option.getD_some]
    unfold DLDS.Encoding.BitCost.Cost.certificate
    omega

def normalBudget (K : Nat) := 8+(K+1)^2*(64*K+32)+
  (K+1)^3*(128*(1+2*K)^2+128)

theorem normalBudget_mono : Monotone normalBudget := by
  intro a b h; unfold normalBudget; gcongr

theorem normalize_bound (xs : Dep) (K : Nat) (size : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula xs ≤ K) :
    (normalizeRun xs).2 ≤ normalBudget K := by
  have nx := list_count DLDS.Encoding.BitCost.Cost.formula formula_positive xs
  have nl : xs.length ≤ K := by unfold DLDS.Encoding.BitCost.Cost.list at size; omega
  have fm : ∀ f ∈ xs, DLDS.Encoding.BitCost.Cost.formula f ≤ K := fun f hf => (member_cost _ _ _ hf).trans size
  have dc := dedup_bound formulaRun xs (64*K) (by
    intro a ha b hb; have := fm a ha; have := fm b hb
    exact (formula_bound a b).trans (by omega))
  have de := dedup_result formulaRun (fun a b => by simpa using formula_result a b) xs
  have dl : (dedupRun formulaRun xs).1.length ≤ K := by
    rw [de]; exact (DLDS.Search.Circuit.eraseDups_length_le _).trans nl
  have sc := sort_bound leRun (dedupRun formulaRun xs).1 (128*(1+2*K)^2) (by
    intro a ha b hb
    rw [de,List.mem_eraseDups] at ha hb
    have hfa := fm a ha; have hfb := fm b hb
    apply (le_bound a b).trans
    have hb : 1+DLDS.Encoding.BitCost.Cost.formula a+DLDS.Encoding.BitCost.Cost.formula b ≤ 1+2*K := by omega
    exact Nat.mul_le_mul_left 128 (Nat.pow_le_pow_left hb 2))
  have db : (dedupRun formulaRun xs).2 ≤ (K+1)^2*(64*K+32) := dc.trans (by gcongr)
  have sb : (sortRun leRun (dedupRun formulaRun xs).1).2 ≤
      (K+1)^3*(128*(1+2*K)^2+128) := sc.trans (by gcongr)
  dsimp only [normalizeRun]
  unfold normalBudget
  omega

def removeRun (xs : Dep) (a : Formula) : Dep × Nat :=
  let f := filterRun (fun x => let e := formulaRun x a; (!e.1,e.2+8)) xs
  let n := normalizeRun f.1
  (n.1,8+f.2+n.2)

theorem remove_result (xs : Dep) (a : Formula) : (removeRun xs a).1 = depRemove xs a := by
  simp [removeRun,normalize_result,filter_result,formula_result,depRemove,List.removeAll]

def combinedRoutesRun (xs ys : Dep) : Dep × Nat :=
  let n := normalizeRun (xs++ys)
  (n.1,8+8*xs.length+n.2)

theorem combinedRoutes_result (xs ys : Dep) : (combinedRoutesRun xs ys).1 = mergeDependencies xs ys := normalize_result _

theorem remove_bound (xs : Dep) (a : Formula) (K : Nat)
    (hx : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula xs ≤ K) (ha : DLDS.Encoding.BitCost.Cost.formula a ≤ K) :
    (removeRun xs a).2 ≤ 16+K*(64*K+16)+normalBudget K := by
  have nx := list_count DLDS.Encoding.BitCost.Cost.formula formula_positive xs
  have nl : xs.length ≤ K := by unfold DLDS.Encoding.BitCost.Cost.list at hx; omega
  have f := filter_bound (fun x => let e := formulaRun x a; (!e.1,e.2+8)) xs (64*K+8) (by
    intro x hmem; have hc := (member_cost _ _ _ hmem).trans hx
    have := formula_bound x a; dsimp only; omega)
  have ns : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula (filterRun (fun x => let e := formulaRun x a; (!e.1,e.2+8)) xs).1 ≤ K := by
    rw [filter_result]; exact (literal_filter _ _ _).trans hx
  have n := normalize_bound _ K ns
  have fc : (filterRun (fun x => let e := formulaRun x a; (!e.1,e.2+8)) xs).2 ≤ K*(64*K+16)+8 :=
    f.trans (by gcongr)
  dsimp only [removeRun]
  dsimp only at fc n
  omega

theorem combinedRoutes_bound (xs ys : Dep) (K : Nat)
    (hx : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula xs ≤ K) (hy : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula ys ≤ K) :
    (combinedRoutesRun xs ys).2 ≤ 8+8*K+normalBudget (6*K+1) := by
  have nx := list_count DLDS.Encoding.BitCost.Cost.formula formula_positive xs
  have nl : xs.length ≤ K := by unfold DLDS.Encoding.BitCost.Cost.list at hx; omega
  have sz := literal_append DLDS.Encoding.BitCost.Cost.formula formula_positive xs ys
  have h : DLDS.Encoding.BitCost.Cost.list DLDS.Encoding.BitCost.Cost.formula (xs++ys) ≤ 6*K+1 := by omega
  have hn := normalize_bound (xs++ys) (6*K+1) h
  dsimp only [combinedRoutesRun]
  omega

end DLDS.Size.CheckerCost
