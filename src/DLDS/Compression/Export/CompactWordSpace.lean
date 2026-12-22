import Mathlib.Tactic.Linarith
import DLDS.Flow.Routes.RouteFlow.Model


open DLDS.Flow.Routes
namespace DLDS.Flow.Compact

def wordSpace (colours : List Nat) : Nat → List ColourPath
  | 0 => [[]]
  | n+1 => [] :: colours.flatMap (fun c => (wordSpace colours n).map (c :: ·))

theorem wordSpace_member (colours : List Nat) (n : Nat) (word : ColourPath)
    (length : word.length ≤ n) (support : ∀ c ∈ word, c ∈ colours) :
    word ∈ wordSpace colours n := by
  induction n generalizing word with
  | zero => cases word <;> simp_all [wordSpace]
  | succ n ih =>
    cases word with
    | nil => simp [wordSpace]
    | cons c tail =>
      apply List.mem_cons_of_mem
      apply List.mem_flatMap.mpr
      refine ⟨c,support c (by simp),List.mem_map.mpr ⟨tail,?_,rfl⟩⟩
      exact ih tail (by simpa using length) (fun x hx => support x (by simp [hx]))

theorem wordSpace_length (colours : List Nat) (n : Nat) :
    (wordSpace colours n).length ≤ (colours.length+1)^n := by
  induction n with
  | zero => simp [wordSpace]
  | succ n ih =>
    have positive : 1 ≤ (colours.length+1)^n := Nat.one_le_pow _ _ (by omega)
    have flat : (colours.flatMap (fun c => (wordSpace colours n).map (c :: ·))).length =
        colours.length*(wordSpace colours n).length := by
      simp only [List.length_flatMap,List.length_map]
      simp
    simp only [wordSpace,List.length_cons,flat,pow_succ]
    nlinarith


end DLDS.Flow.Compact
