import DLDS.ProofSearch.GridSearch.Slots


open DLDS.Search.Circuit.Expr (choose)


 

namespace DLDS.ProofSearch.GridSearch
open DLDS.Search.Circuit

theorem size_disj {scope : Nat} (a b : Expr scope) :
    (a.disj b).size = 4 + a.size + b.size := by simp [Expr.disj, Expr.size]; omega

theorem size_choose {scope : Nat} (t a b : Expr scope) :
    (choose t a b).size = 7 + 2*t.size + a.size + b.size := by
  simp [choose, size_disj, Expr.size]; omega

theorem size_all {scope : Nat} (xs : List (Expr scope)) (B : Nat)
    (bound : ∀ x ∈ xs, x.size ≤ B) :
    (Expr.all xs).size ≤ 1 + xs.length*(1+B) := by
  induction xs with
  | nil => simp [Expr.all, Expr.size]
  | cons head tail ih =>
    have hh := bound head (by simp)
    have ht := ih (fun x hx => bound x (by simp [hx]))
    change 1 + head.size + (Expr.all tail).size ≤ _
    simp only [List.length_cons]
    nlinarith

theorem size_any {scope : Nat} (xs : List (Expr scope)) (B : Nat)
    (bound : ∀ x ∈ xs, x.size ≤ B) :
    (Expr.any xs).size ≤ 1 + xs.length*(4+B) := by
  induction xs with
  | nil => simp [Expr.any, Expr.size]
  | cons head tail ih =>
    have hh := bound head (by simp)
    have ht := ih (fun x hx => bound x (by simp [hx]))
    change (head.disj (Expr.any tail)).size ≤ _
    rw [size_disj]
    simp only [List.length_cons]
    nlinarith

theorem size_selectFirst {scope : Nat} {α : Type} (keys : List α)
    (test value : α → Expr scope) (fallback : Expr scope) (T V : Nat)
    (ht : ∀ k ∈ keys, (test k).size ≤ T) (hv : ∀ k ∈ keys, (value k).size ≤ V) :
    (selectFirst keys test value fallback).size ≤ fallback.size + keys.length*(7+2*T+V) := by
  induction keys with
  | nil => simp [selectFirst]
  | cons head tail ih =>
    have h1 := ht head (by simp)
    have h2 := hv head (by simp)
    have h3 := ih (fun k hk => ht k (by simp [hk])) (fun k hk => hv k (by simp [hk]))
    change (choose (test head) (value head) (selectFirst tail test value fallback)).size ≤ _
    rw [size_choose]
    simp only [List.length_cons]
    nlinarith

theorem size_firstFlag {scope count : Nat} (fields : Fin count → Expr scope)
    (key : Fin count) (B : Nat) (hb : ∀ i, (fields i).size ≤ B) :
    (firstFlag fields key).size ≤ 1 + count*(8+2*B) := by
  simpa [firstFlag, Expr.size, show 7+2*B+1 = 8+2*B by omega] using size_selectFirst (List.finRange count) fields
    (fun i => .constant (decide (i = key))) (.constant false) B 1
    (fun i _ => hb i) (by intros; rfl)

theorem size_present {scope count : Nat} (fields : Fin count → Expr scope)
    (B : Nat) (hb : ∀ i, (fields i).size ≤ B) :
    (present fields).size ≤ 1 + count*(4+B) := by
  simpa [present] using size_any ((List.finRange count).map fields) B (by
    intro x hx; obtain ⟨i, _, rfl⟩ := List.mem_map.mp hx; exact hb i)

theorem size_lookup {scope count : Nat} (selector values : Fin count → Expr scope)
    (A B : Nat) (ha : ∀ i, (selector i).size ≤ A) (hb : ∀ i, (values i).size ≤ B) :
    (lookup selector values).size ≤ 1 + count*(5+A+B) := by
  have h := size_any ((List.finRange count).map fun i => Expr.conj (selector i) (values i))
    (1+A+B) (by
      intro x hx
      obtain ⟨i, _, rfl⟩ := List.mem_map.mp hx
      simp only [Expr.size]
      have := ha i; have := hb i; omega)
  simpa [lookup, show 4+(1+A+B) = 5+A+B by omega] using h

theorem size_relation {scope count : Nat} (a b c : Fin count → Expr scope)
    (productionList : Fin count → Fin count → Fin count → Bool) (B : Nat)
    (ha : ∀ i, (a i).size ≤ B) (hb : ∀ i, (b i).size ≤ B) (hc : ∀ i, (c i).size ≤ B) :
    (relation a b c productionList).size ≤
      1+count*(5+B+(1+count*(5+B+(1+count*(6+B))))) := by
  apply size_lookup _ _ B _ ha
  intro i
  apply size_lookup _ _ B _ hb
  intro j
  simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using
    size_lookup c (fun k => .constant (productionList i j k)) B 1 hc (by intro k; rfl)

def Slot.SizeBound {n scope : Nat} (s : Slot n (Expr scope)) (B : Nat) : Prop :=
  s.live.size ≤ B ∧ (∀ i, (s.formula i).size ≤ B) ∧ (∀ i, (s.dependency i).size ≤ B)

theorem Slot.SizeBound.mono {n scope A B : Nat} {s : Slot n (Expr scope)}
    (h : s.SizeBound A) (le : A ≤ B) : s.SizeBound B :=
  ⟨h.1.trans le, fun i => (h.2.1 i).trans le, fun i => (h.2.2 i).trans le⟩

theorem size_selectSlot {n K scope : Nat} (keys : Fin K → Expr scope)
    (slots : Fin K → Slot n (Expr scope)) (A B : Nat)
    (hk : ∀ i, (keys i).size ≤ A) (hs : ∀ i, (slots i).SizeBound B) :
    (selectSlot keys slots).SizeBound (1+K*(5+A+B)) :=
  ⟨size_lookup _ _ A B hk (fun i => (hs i).1),
   fun j => size_lookup _ _ A B hk (fun i => (hs i).2.1 j),
   fun j => size_lookup _ _ A B hk (fun i => (hs i).2.2 j)⟩

theorem size_chooseSlot {n scope : Nat} (test : Expr scope) (a b : Slot n (Expr scope))
    (T A B : Nat) (ht : test.size ≤ T) (ha : a.SizeBound A) (hb : b.SizeBound B) :
    (chooseSlot test a b).SizeBound (7+2*T+A+B) := by
  have bound (x y : Expr scope) (hx : x.size ≤ A) (hy : y.size ≤ B) :
      (choose test x y).size ≤ 7+2*T+A+B := by rw [size_choose]; omega
  exact ⟨bound _ _ ha.1 hb.1, fun i => bound _ _ (ha.2.1 i) (hb.2.1 i),
    fun i => bound _ _ (ha.2.2 i) (hb.2.2 i)⟩

theorem size_absent {n scope : Nat} : (absent : Slot n (Expr scope)).SizeBound 1 :=
  ⟨Nat.le_refl _, fun _ => Nat.le_refl _, fun _ => Nat.le_refl _⟩

def _root_.DLDS.selectorFieldBound (n K : Nat) := 1+10*(6+n+K)
def selectionBound (n K : Nat) := 1+K*(6+_root_.DLDS.selectorFieldBound n K)
def equalityBound (n K : Nat) := 1+K*(5+2*_root_.DLDS.selectorFieldBound n K)
def relationInputBound (n K : Nat) := 1+selectionBound n K+_root_.DLDS.selectorFieldBound n K
def relationBound (n K : Nat) :=
  let B := relationInputBound n K
  1+n*(5+B+(1+n*(5+B+(1+n*(6+B)))))
def operationBound (n K : Nat) :=
  1+_root_.DLDS.selectorFieldBound n K+selectionBound n K+equalityBound n K+relationBound n K
def validityBound (n K : Nat) := 20+10*operationBound n K
def dependencyBound (n K : Nat) :=
  10+_root_.DLDS.selectorFieldBound n K+2*selectionBound n K+(1+n*(6+_root_.DLDS.selectorFieldBound n K))
def stepBound (n K : Nat) :=
  100+10*validityBound n K+10*_root_.DLDS.selectorFieldBound n K+5*dependencyBound n K
def modeBound (n K : Nat) :=
  1+5*(1+_root_.DLDS.selectorFieldBound n K+(1+5*(6+n+K)))
def rowBound (n K : Nat) :=
  6+5*(7+2*modeBound n K+stepBound n K)
def finalCheckBound (n K : Nat) := 4+K*(9+10*n)

end DLDS.ProofSearch.GridSearch
