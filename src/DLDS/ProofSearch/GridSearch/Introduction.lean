import DLDS.Compression.Driver.IndexedScheduler
import DLDS.ProofSearch.GridSearch.Invariant
import DLDS.ProofSearch.GridSearch.Transport

 

namespace DLDS.ProofSearch.GridSearch
open DLDS.Flow.Semantic DLDS.Flow.Semantic.BranchingGrid DLDS.Search.Circuit DLDS.Flow.GridCertificateSoundness

theorem fork_correct {K scope : Nat} (fs : List Formula) (level : Nat)
    (state : BranchState fs.length K) (slots : Fin K → Slot fs.length (Expr scope))
    (source target : Fin K → Expr scope) (bits : Bits) (a b : Fin K)
    (rep : Represents slots bits state)
    (hs : ∀ i, (source i).value bits = decide (a = i))
    (ht : ∀ i, (target i).value bits = decide (b = i)) :
    StepRepresents (forkStep source target slots) bits (executeInstruction fs level state (.fork a b)) := by
  have live := selected_live source slots bits state rep a hs
  have targetLive := selected_live target slots bits state rep b ht
  have equal := equivalent_selected source target bits a b hs ht
  have selected := (denotes_selected source slots bits a hs).trans (rep a)
  constructor
  · intro i
    simp only [forkStep, denotes_choose, Expr.value, live, targetLive, equal, hs, ht]
    cases ha : state a with
    | none => simpa [executeInstruction, ageState, ha] using rep i
    | some token =>
      by_cases same : a = b
      · subst b; simpa [ha, executeInstruction, ageState] using rep i
      · cases hb : state b with
        | some occupied =>
          simpa [ha, hb, same, executeInstruction, ageState] using rep i
        | none =>
          by_cases isB : i = b
          · subst i
            simp [ha, hb, same, selected, executeInstruction, ageState, BranchState.set]
          · simpa [ha, hb, same, isB, Ne.symm isB,
              executeInstruction, ageState, BranchState.set] using rep i
  · cases ha : state a with
    | none => simp [forkStep, Expr.value, live, targetLive, equal, ha, executeInstruction, ageState]
    | some t =>
      cases hb : state b <;> by_cases same : a = b <;>
        simp [forkStep, Expr.value, live, targetLive, equal,
          ha, hb, same, executeInstruction, ageState]

theorem selected_formula {n K scope : Nat} (source : Fin K → Expr scope)
    (slots : Fin K → Slot n (Expr scope)) (bits : Bits) (state : BranchState n K)
    (rep : Represents slots bits state) (a : Fin K) (token : BranchToken n K)
    (found : state a = some token)
    (hs : ∀ i, (source i).value bits = decide (a = i)) (i : Fin n) :
    ((selectSlot source slots).formula i).value bits = decide (token.formulaColumn = i) := by
  have h := (denotes_selected source slots bits a hs).trans (rep a)
  exact congrArg (fun s => s.formula i) (h.trans (by rw [found]))


theorem intro_output {K scope d : Nat} (fs : List Formula)
    (selected : Slot fs.length (Expr scope)) (antecedent conclusion : Fin fs.length → Expr scope)
    (bits : Bits) (token : BranchToken fs.length K) (result : Fin K) (a c : Fin fs.length)
    (level : Nat) (valid : TokenInvariant fs d token)
    (represented : denotes bits selected = project (some token))
    (ha : ∀ i, (antecedent i).value bits = decide (a = i))
    (hc : ∀ i, (conclusion i).value bits = decide (c = i)) :
    denotes bits
      (⟨.constant true, conclusion, fun i => .conj (selected.dependency i)
        (.neg (lookup antecedent (fun j => .constant (decide (fs.get i = fs.get j)))))⟩) =
      project (some (mkToken fs result c level
        (.intro (fs.get a) (fs.get token.formulaColumn) token.tree))) := by
  have dep (i : Fin fs.length) :
      (selected.dependency i).value bits = token.dependency.get i :=
    congrArg (fun s => s.dependency i) represented
  simp only [denotes, Slot.map, Expr.value, project, mkToken]
  congr 1
  · funext i; exact hc i
  · funext i
    rw [dep, lookup_selected _ _ bits a ha, valid.dependency]
    simp [Expr.value, depVector_get, DLDS.NaturalDeduction.Tree.dependencies, List.mem_filter, Bool.and_comm]

theorem intro_correct {K scope d : Nat} (fs : List Formula) (level : Nat)
    (state : BranchState fs.length K) (slots : Fin K → Slot fs.length (Expr scope))
    (source target : Fin K → Expr scope) (antecedent conclusion : Fin fs.length → Expr scope)
    (bits : Bits) (p r : Fin K) (a c : Fin fs.length)
    (valid : StateInvariant fs d state) (rep : Represents slots bits state)
    (hs : ∀ i, (source i).value bits = decide (p = i))
    (ht : ∀ i, (target i).value bits = decide (r = i))
    (ha : ∀ i, (antecedent i).value bits = decide (a = i))
    (hc : ∀ i, (conclusion i).value bits = decide (c = i)) :
    StepRepresents (introStep fs source target antecedent conclusion slots) bits
      (executeInstruction fs level state (.intro p r a c)) := by
  have live := selected_live source slots bits state rep p hs
  have targetLive := selected_live target slots bits state rep r ht
  have equal := equivalent_selected source target bits p r hs ht
  have selected := (denotes_selected source slots bits p hs).trans (rep p)
  cases hp : state p with
  | none =>
    constructor
    · intro i
      simpa [introStep, denotes_choose, Expr.value, live, hp,
        executeInstruction, ageState] using rep i
    · simp [introStep, Expr.value, live, hp, executeInstruction, ageState]
  | some token =>
    have formula := selected_formula source slots bits state rep p token hp hs
    have shape := relation_value conclusion antecedent (selectSlot source slots).formula
      (fun c a p => decide (fs.get c = fs.get a >> fs.get p)) bits c a token.formulaColumn hc ha formula
    have output := intro_output fs (selectSlot source slots) antecedent conclusion bits token r a c level
      (valid p token hp) (by simpa [hp] using selected) ha hc
    constructor
    · intro i
      simp only [introStep, denotes_choose, Expr.value, Expr.value_disj, live, targetLive,
        equal, hs, ht, shape, hp, Option.isSome_some, Bool.true_and]
      by_cases correct : fs[c.val] = fs[a.val] >> fs[token.formulaColumn.val]
      · cases hr : state r with
        | none =>
          by_cases atResult : i = r
          · subst i
            simpa [correct, hr, executeInstruction, ageState, hp, ageToken, carrierAvailableAfterOne,
              BranchState.set] using output
          · by_cases atPremise : i = p
            · subst i
              simp [correct, hr, Ne.symm atResult, atResult, executeInstruction, ageState, hp,
                ageToken, carrierAvailableAfterOne, BranchState.set]
            · simpa [correct, hr, Ne.symm atResult, Ne.symm atPremise, atResult, atPremise,
                executeInstruction, ageState, hp, ageToken, carrierAvailableAfterOne, BranchState.set] using rep i
        | some occupied =>
          by_cases same : p = r
          · subst r
            by_cases atPremise : i = p
            · subst i
              simpa [correct, executeInstruction, ageState, hp, ageToken, carrierAvailableAfterOne,
                BranchState.set] using output
            · simpa [correct, Ne.symm atPremise, atPremise, executeInstruction, ageState,
                hp, ageToken, carrierAvailableAfterOne, BranchState.set] using rep i
          · simpa [correct, hr, same, Ne.symm same, executeInstruction, ageState, hp,
              ageToken, carrierAvailableAfterOne] using rep i
      · simpa [correct, executeInstruction, ageState, ageToken, hp] using rep i
    · simp only [introStep, Expr.value, Expr.value_disj, live, targetLive, equal, shape,
        executeInstruction, ageState, hp, Option.map_some, ageToken,
        Option.isSome_some, Bool.true_and, carrierAvailableAfterOne]
      cases hr : state r <;> by_cases same : p = r <;>
        by_cases correct : fs[c.val] = fs[a.val] >> fs[token.formulaColumn.val] <;>
        simp [hr, same, Ne.symm, correct]

end DLDS.ProofSearch.GridSearch
