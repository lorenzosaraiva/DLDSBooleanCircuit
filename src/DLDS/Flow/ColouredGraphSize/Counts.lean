import Mathlib.Algebra.Order.BigOperators.Group.Finset
import DLDS.Graph.DeductionGraph


namespace DLDS.Size.ColouredGraphSize


def pathsAt (d : Graph) (u v : Vertex) : Finset (List Nat) :=
  (d.PATHS.toFinset.filter (fun a => a.START = u ∧ a.END = v)).image Ancestral.COLOURS

def PathMultiplicity (d : Graph) (multiplicity : Nat) : Prop :=
  ∀ u v, (pathsAt d u v).card ≤ multiplicity


theorem path_fibre_bound (d : Graph) (u v : Vertex) :
    (d.PATHS.toFinset.filter (fun a => (a.START,a.END) = (u,v))).card ≤
      (pathsAt d u v).card := by
  classical
  apply Finset.card_le_card_of_injOn Ancestral.COLOURS
  · intro a ha
    obtain ⟨member, same⟩ := Finset.mem_filter.mp ha
    exact Finset.mem_image.mpr ⟨a, Finset.mem_filter.mpr
      ⟨member, congrArg Prod.fst same, congrArg Prod.snd same⟩, rfl⟩
  · intro a ha b hb same
    have ae := (Finset.mem_filter.mp ha).2
    have be := (Finset.mem_filter.mp hb).2
    have hs := (congrArg Prod.fst ae).trans (congrArg Prod.fst be).symm
    have ht := (congrArg Prod.snd ae).trans (congrArg Prod.snd be).symm
    cases a
    cases b
    simp_all

theorem ancestors_bound (d : Graph) (multiplicity : Nat)
    (nodup : d.PATHS.Nodup) (bounded : PathMultiplicity d multiplicity)
    (supported : ∀ a ∈ d.PATHS, a.START ∈ d.NODES ∧ a.END ∈ d.NODES) :
    d.PATHS.length ≤ d.NODES.length ^ 2 * multiplicity := by
  classical
  have bound : d.PATHS.toFinset.card ≤
      multiplicity * (d.NODES.toFinset ×ˢ d.NODES.toFinset).card := by
    apply Finset.card_le_mul_card_image_of_maps_to (f := fun a : Ancestral => (a.START,a.END))
    · intro a ha
      have endpoints := supported a (List.mem_toFinset.mp ha)
      exact Finset.mem_product.mpr ⟨List.mem_toFinset.mpr endpoints.1,
        List.mem_toFinset.mpr endpoints.2⟩
    · intro pair hp
      exact (path_fibre_bound d pair.1 pair.2).trans (bounded pair.1 pair.2)
  rw [List.toFinset_card_of_nodup nodup, Finset.card_product] at bound
  calc
    d.PATHS.length ≤ multiplicity * (d.NODES.toFinset.card * d.NODES.toFinset.card) := bound
    _ ≤ multiplicity * (d.NODES.length ^ 2) := by
      apply Nat.mul_le_mul_left
      simpa [pow_two] using Nat.mul_self_le_mul_self (List.toFinset_card_le d.NODES)
    _ = _ := Nat.mul_comm _ _

end DLDS.Size.ColouredGraphSize
