import Mathlib.Tactic.Lemma

 

 


namespace DLDS.Certificate.Local


def ListSetEq {α : Type} [BEq α] (xs ys : List α) : Prop :=
  ∀ x, x ∈ xs ↔ x ∈ ys

lemma ListSetEq.refl {α : Type} [BEq α] (xs : List α) : ListSetEq xs xs := by
  intro x
  rfl


lemma ListSetEq.trans {α : Type} [BEq α] {xs ys zs : List α}
    (hxy : ListSetEq xs ys) (hyz : ListSetEq ys zs) : ListSetEq xs zs := by
  intro x
  exact (hxy x).trans (hyz x)


end DLDS.Certificate.Local
