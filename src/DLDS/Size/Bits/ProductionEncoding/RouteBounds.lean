import DLDS.Flow.Grid.Support

 

open DLDS.Flow.Semantic DLDS.Flow.Routes
namespace DLDS.Size.AuthorizedRouteBounds
open scoped BigOperators

def routes (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (fuel : Nat) (v : Vertex) : Finset _root_.DLDS.Flow.Routes.Route :=
  (DLDS.Flow.ProductionRows.evaluate productionList d fuel v).toFinset

def fibre (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (fuel : Nat) (v : Vertex) (word : ColourPath) :=
  (routes productionList d fuel v).filter (fun r => r.2 = word)

def kappa (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (fuel : Nat) (v : Vertex) : Nat :=
  (DLDS.Flow.FlowSize.residuals d).toFinset.sup (fun word => (fibre productionList d fuel v word).card)

theorem route_canonical (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (fuel : Nat)
    (v : Vertex) (r : _root_.DLDS.Flow.Routes.Route) (member : r ∈ routes productionList d fuel v) : CanonicalDep r.1 :=
  (DLDS.Flow.ProductionRows.evaluate_basis_represented productionList d fuel v r (List.mem_toFinset.mp member)).1

theorem route_eq_of_same_set_word (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (fuel : Nat)
    (v : Vertex) (r s : _root_.DLDS.Flow.Routes.Route) (hr : r ∈ routes productionList d fuel v) (hs : s ∈ routes productionList d fuel v)
    (deps : depSetEq r.1 s.1 = true) (word : r.2 = s.2) : r = s :=
  Prod.ext (canonicalDep_eq_of_depSetEq (route_canonical productionList d fuel v r hr)
    (route_canonical productionList d fuel v s hs) deps) word


theorem fibre_le_kappa (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (fuel : Nat)
    (v : Vertex) (word : ColourPath) :
    (fibre productionList d fuel v word).card ≤ kappa productionList d fuel v := by
  by_cases h : word ∈ (DLDS.Flow.FlowSize.residuals d).toFinset
  · exact Finset.le_sup (f := fun w => (fibre productionList d fuel v w).card) h
  · have empty : fibre productionList d fuel v word = ∅ := by
      apply Finset.eq_empty_iff_forall_notMem.mpr
      intro r hr
      obtain ⟨hr,hw⟩ := Finset.mem_filter.mp hr
      have mem := DLDS.Flow.ProductionRows.evaluate_residual_dictionary productionList d fuel v r (List.mem_toFinset.mp hr)
      exact h (List.mem_toFinset.mpr (hw ▸ mem))
    rw [empty]; simp

theorem distinct_dictionary_bound (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (fuel : Nat)
    (v : Vertex) (K : Nat) (bound : ∀ word, (fibre productionList d fuel v word).card ≤ K) :
    (routes productionList d fuel v).card ≤ K*(DLDS.Flow.FlowSize.residuals d).toFinset.card := by
  have maps : (↑(routes productionList d fuel v) : Set _root_.DLDS.Flow.Routes.Route).MapsTo Prod.snd
      (DLDS.Flow.FlowSize.residuals d).toFinset := by
    intro r hr
    exact List.mem_toFinset.mpr (DLDS.Flow.ProductionRows.evaluate_residual_dictionary productionList d fuel v r
      (List.mem_toFinset.mp hr))
  calc
    _ = ∑ word ∈ (DLDS.Flow.FlowSize.residuals d).toFinset, (fibre productionList d fuel v word).card :=
      Finset.card_eq_sum_card_fiberwise maps
    _ ≤ ∑ _word ∈ (DLDS.Flow.FlowSize.residuals d).toFinset, K :=
      Finset.sum_le_sum fun word _ => bound word
    _ = _ := by simp [Nat.mul_comm]

theorem distinct_word_bound (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (fuel : Nat)
    (v : Vertex) (K : Nat) (bound : ∀ word, (fibre productionList d fuel v word).card ≤ K) :
    (routes productionList d fuel v).card ≤ K*(1+DLDS.Flow.FlowSize.wordTotal d) :=
  (distinct_dictionary_bound productionList d fuel v K bound).trans
    (Nat.mul_le_mul_left K ((List.toFinset_card_le _).trans_eq (DLDS.Flow.FlowSize.residuals_length d)))

theorem distinct_kappa_bound (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (fuel : Nat) (v : Vertex) :
    (routes productionList d fuel v).card ≤ kappa productionList d fuel v*(1+DLDS.Flow.FlowSize.wordTotal d) :=
  distinct_word_bound productionList d fuel v _ (fibre_le_kappa productionList d fuel v)


theorem evaluate_nodup (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (fuel : Nat) (v : Vertex) :
    (DLDS.Flow.ProductionRows.evaluate productionList d fuel v).Nodup := by
  cases fuel with
  | zero => exact List.nodup_nil
  | succ fuel => exact DLDS.Flow.Semantic.List.eraseDups_nodup' _


theorem raw_length_eq_distinct (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (fuel : Nat) (v : Vertex) :
    (DLDS.Flow.ProductionRows.evaluate productionList d fuel v).length = (routes productionList d fuel v).card :=
  (List.toFinset_card_of_nodup (evaluate_nodup productionList d fuel v)).symm

theorem raw_length_bound (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (d : Graph) (fuel : Nat)
    (v : Vertex) (K : Nat) (bound : kappa productionList d fuel v ≤ K) :
    (DLDS.Flow.ProductionRows.evaluate productionList d fuel v).length ≤ K*(1+DLDS.Flow.FlowSize.wordTotal d) := by
  rw [raw_length_eq_distinct]
  exact (distinct_kappa_bound productionList d fuel v).trans (Nat.mul_le_mul_right _ bound)


end DLDS.Size.AuthorizedRouteBounds
