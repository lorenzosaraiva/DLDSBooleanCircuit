import Mathlib.Analysis.Normed.Ring.Lemmas

 

namespace DLDS.Search.Circuit


theorem eraseDups_length_le {α : Type} [BEq α] (xs : List α) : xs.eraseDups.length ≤ xs.length := by
  cases xs with
  | nil => simp
  | cons head tail =>
    rw [List.eraseDups_cons]
    have recursive := eraseDups_length_le (tail.filter (fun x => !(x == head)))
    have filtered := List.length_filter_le (l := tail) (fun x => !(x == head))
    simpa only [List.length_cons] using Nat.add_le_add_right (recursive.trans filtered) 1
termination_by xs.length
decreasing_by have h := List.length_filter_le (l := tail) (fun x => !(x == head)); simp; omega


theorem sum_map_bound {α : Type} (xs : List α) (f : α → Nat) (bound : Nat)
    (each : ∀ x ∈ xs, f x ≤ bound) : (xs.map f).sum ≤ xs.length * bound := by
  induction xs with
  | nil => simp
  | cons head rest ih =>
    have h := each head (by simp)
    have t := ih (fun x hx => each x (by simp [hx]))
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    nlinarith


end DLDS.Search.Circuit
