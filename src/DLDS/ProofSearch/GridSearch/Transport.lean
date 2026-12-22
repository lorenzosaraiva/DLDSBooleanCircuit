import DLDS.ProofSearch.GridSearch.Slots

 

namespace DLDS.ProofSearch.GridSearch
open DLDS.Flow.Semantic DLDS.Flow.Semantic.BranchingGrid DLDS.Search.Circuit

def StepRepresents {n K scope : Nat} (expressions : SymbolicStep n K scope)
    (bits : Bits) (result : StepResult n K) : Prop :=
  Represents expressions.slots bits result.state ∧ expressions.error.value bits = result.error

@[simp] theorem project_carrier {n K : Nat} (t : BranchToken n K) (c : Fin K) :
    project (some { t with carrier := c }) = project (some t) := rfl

@[simp] theorem project_aged_token {n K : Nat} (t : BranchToken n K) (level : Nat) :
    project (some (ageToken level t)) = project (some t) := rfl

@[simp] theorem project_none {n K : Nat} :
    project (none : Option (BranchToken n K)) =
      ⟨false, fun _ => false, fun _ => false⟩ := rfl

@[simp] theorem project_map_age {n K : Nat} (t : Option (BranchToken n K)) (level : Nat) :
    project (t.map (ageToken level)) = project t := by cases t <;> rfl

theorem stop_correct {K scope : Nat} (fs : List Formula) (level : Nat)
    (state : BranchState fs.length K) (slots : Fin K → Slot fs.length (Expr scope))
    (source : Fin K → Expr scope) (bits : Bits) (c : Fin K)
    (rep : Represents slots bits state)
    (sel : ∀ i, (source i).value bits = decide (c = i)) :
    StepRepresents (stopStep source slots) bits (executeInstruction fs level state (.stop c)) := by
  have live := selected_live source slots bits state rep c sel
  constructor
  · intro i
    simp only [stopStep, denotes_choose, Expr.value, live, sel]
    cases hc : state c with
    | none =>
      simpa [executeInstruction, ageState, hc] using rep i
    | some token =>
      by_cases equal : i = c
      · subst i; simp [executeInstruction, ageState, hc, BranchState.set, denotes_absent]
      · have ne : c ≠ i := Ne.symm equal
        simp only [Option.isSome_some, Bool.true_and, decide_eq_true_eq]
        rw [if_neg ne]
        simpa [executeInstruction, ageState, hc, BranchState.set, equal, project_map_age] using rep i
  · cases hc : state c <;>
      simp [stopStep, Expr.value, live, executeInstruction, ageState, hc]

theorem move_correct {K scope : Nat} (fs : List Formula) (level : Nat)
    (state : BranchState fs.length K) (slots : Fin K → Slot fs.length (Expr scope))
    (source target : Fin K → Expr scope) (bits : Bits) (a b : Fin K)
    (rep : Represents slots bits state)
    (hs : ∀ i, (source i).value bits = decide (a = i))
    (ht : ∀ i, (target i).value bits = decide (b = i)) :
    StepRepresents (moveStep source target slots) bits (executeInstruction fs level state (.move a b)) := by
  have live := selected_live source slots bits state rep a hs
  have targetLive := selected_live target slots bits state rep b ht
  have equal := equivalent_selected source target bits a b hs ht
  have selected := (denotes_selected source slots bits a hs).trans (rep a)
  constructor
  · intro i
    simp only [moveStep, denotes_choose, Expr.value, Expr.value_disj, live, targetLive, equal, hs, ht]
    cases ha : state a with
    | none => simpa [executeInstruction, ageState, ha] using rep i
    | some token =>
      by_cases same : a = b
      · subst b
        by_cases isA : i = a
        · subst i; simp [ha, selected, executeInstruction, ageState, carrierAvailableAfterOne, BranchState.set]
        · simpa [ha, isA, Ne.symm isA, executeInstruction, ageState,
            carrierAvailableAfterOne, BranchState.set, project_map_age] using rep i
      · cases hb : state b with
        | some occupied =>
          simpa [ha, hb, same, Ne.symm same, executeInstruction, ageState,
            carrierAvailableAfterOne] using rep i
        | none =>
          by_cases isB : i = b
          · subst i
            simp [ha, hb, same, Ne.symm same, selected, executeInstruction, ageState,
              carrierAvailableAfterOne, BranchState.set]
          · by_cases isA : i = a
            · subst i
              simp [ha, hb, same, Ne.symm same, executeInstruction, ageState,
                carrierAvailableAfterOne, BranchState.set, denotes_absent]
            · simpa [ha, hb, same, Ne.symm same, isA, isB, Ne.symm isA, Ne.symm isB,
                executeInstruction, ageState, carrierAvailableAfterOne, BranchState.set,
                project_map_age] using rep i
  · cases ha : state a with
    | none => simp [moveStep, Expr.value, Expr.value_disj, live, targetLive, equal,
        ha, executeInstruction, ageState]
    | some t =>
      cases hb : state b <;> by_cases same : a = b <;>
        simp [moveStep, Expr.value, Expr.value_disj, live, targetLive, equal,
          ha, hb, same, Ne.symm, executeInstruction, ageState, carrierAvailableAfterOne]

end DLDS.ProofSearch.GridSearch
