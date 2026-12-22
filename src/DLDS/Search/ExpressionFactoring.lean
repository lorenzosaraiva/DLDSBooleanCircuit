import DLDS.Search.Circuit.Production.Bounds

namespace DLDS.Search.ReadingOracle.Factoring
open DLDS.Search.Circuit DLDS.Search.Circuit.Shared
deriving instance DecidableEq for Expr

abbrev Pairs (n : Nat) := List (Expr n × Expr n)

private def prefer {n} (key current : Expr n) (p : Expr n × Expr n) : Expr n :=
  if p.1=key ∧ work p.2 ≤ work current then p.2 else current

private def best {n} (key : Expr n) (ps : Pairs n) (x : Expr n) := ps.foldl (prefer key) x

private theorem best_le {n} (key : Expr n) (ps : Pairs n) (x : Expr n) : work (best key ps x) ≤ work x := by
  induction ps generalizing x with
  | nil => rfl
  | cons p ps ih =>
    apply (ih (prefer key x p)).trans
    unfold prefer; split <;> simp_all

private theorem best_hit {n} (key b x : Expr n) (ps : Pairs n) (hit : (key,b) ∈ ps) :
    work (best key ps x) ≤ work b := by
  induction ps generalizing x with
  | nil => simp_all
  | cons p ps ih =>
    rcases List.mem_cons.mp hit with he | he
    · subst p; apply (best_le key ps (prefer key x (key,b))).trans
      by_cases h : work b ≤ work x
      · simp [prefer,h]
      · simpa [prefer,h] using (Nat.le_of_lt (Nat.lt_of_not_ge h))
    · exact ih (prefer key x p) he

/-- Replace matching subexpressions bottom-up and retain the cheaper of the rebuilt node and the stored replacements. -/
def factor {n} (ps : Pairs n) : Expr n → Expr n
  | .bit i => best (.bit i) ps (.bit i)
  | .constant b => best (.constant b) ps (.constant b)
  | .neg x => best (.neg x) ps (factor ps x).neg
  | .conj x y => best (.conj x y) ps ((factor ps x).conj (factor ps y))

abbrev cost {n} (ps : Pairs n) (x : Expr n) := work (factor ps x)

def Sound {n} (ps : Pairs n) := ∀ p ∈ ps, ∀ s, p.1.value s = p.2.value s

private theorem best_value {n} {ps : Pairs n} (sound : Sound ps) (s) (key x : Expr n)
    (eq : x.value s=key.value s) : (best key ps x).value s = key.value s := by
  induction ps generalizing x with
  | nil => exact eq
  | cons p ps ih =>
    apply ih (fun p hp => sound p (List.mem_cons_of_mem _ hp)) (prefer key x p)
    unfold prefer; split
    next h => exact (sound p (by simp) s).symm.trans (congrArg (fun e : Expr n => e.value s) h.1)
    next => exact eq

theorem factor_value {n} {ps : Pairs n} (sound : Sound ps) (s) (e : Expr n) : (factor ps e).value s = e.value s := by
  induction e with
  | bit i => exact best_value sound s _ _ rfl
  | constant b => exact best_value sound s _ _ rfl
  | neg x ih => exact best_value sound s _ _ (by simp [Expr.value,ih])
  | conj x y hx hy => exact best_value sound s _ _ (by simp [Expr.value,hx,hy])

theorem neg_cost {n} (ps : Pairs n) (x : Expr n) : cost ps x.neg ≤ cost ps x + 1 := best_le .. 

theorem conj_cost {n} (ps : Pairs n) (x y : Expr n) : cost ps (x.conj y) ≤ cost ps x + cost ps y + 1 := best_le ..

theorem raw_cost {n} (ps : Pairs n) (x : Expr n) : cost ps x ≤ work x := by
  induction x with
  | bit i => exact best_le ..
  | constant b => exact best_le ..
  | neg x hx => exact (neg_cost ..).trans (by simp only [work]; omega)
  | conj x y hx hy => exact (conj_cost ..).trans (by simp only [work]; omega)

theorem hit_cost {n} (ps : Pairs n) (x y : Expr n) (hit : (x,y) ∈ ps) : cost ps x ≤ work y := by
  cases x <;> exact best_hit _ y _ ps hit

theorem disj_cost {n} (ps : Pairs n) (x y : Expr n) : cost ps (x.disj y) ≤ cost ps x+cost ps y+4 := by
  have a := neg_cost ps x; have b := neg_cost ps y
  have c := conj_cost ps x.neg y.neg; exact (neg_cost ps _).trans (by omega)

theorem eq_cost {n} (ps : Pairs n) (x y : Expr n) : cost ps (x.equivalent y) ≤ 2*cost ps x+2*cost ps y+8 := by
  have a := neg_cost ps x; have b := neg_cost ps y
  have c := conj_cost ps x y; have d := conj_cost ps x.neg y.neg
  exact (disj_cost ps _ _).trans (by omega)

theorem all_cost {n} (ps : Pairs n) (xs : List (Expr n)) : cost ps (Expr.all xs) ≤ 1+xs.length+(xs.map (cost ps)).sum := by
  induction xs with
  | nil => exact raw_cost .. 
  | cons a xs ih =>
    apply (conj_cost ps a (Expr.all xs)).trans
    simp only [List.length_cons,List.map_cons,List.sum_cons]; omega


theorem field_cost {n k} (ps : Pairs n) (x y : Fin k → Expr n) (B C)
    (hx : ∀ i,cost ps (x i) ≤ B) (hy : ∀ i,cost ps (y i) ≤ C) :
    cost ps (fieldEqual x y) ≤ 1+k*(2*B+2*C+9) := by
  apply (all_cost ps _).trans
  simp only [List.length_map,List.length_finRange,List.map_map,Function.comp_def]
  have h := sum_map_bound (List.finRange k) (fun i => cost ps ((x i).equivalent (y i))) (2*B+2*C+8)
    (fun i _ => (eq_cost ..).trans (by have := hx i; have := hy i; omega))
  simp only [List.length_finRange] at h; nlinarith

end DLDS.Search.ReadingOracle.Factoring
