import DLDS.Flow.Validity.BranchingGridSoundness
import DLDS.ProofSearch.GridSearch.Invariant

 

namespace DLDS.ProofSearch.GridSearch
open DLDS.Flow.Semantic DLDS.Flow.Semantic.BranchingGrid DLDS.Flow.GridCertificateSoundness

theorem TokenInvariant.valid {fs : List Formula} {d K : Nat}
    {token : BranchToken fs.length K} (h : TokenInvariant fs d token) :
    tokenValidB fs token = true := by
  simp only [tokenValidB, Bool.and_eq_true, beq_iff_eq]
  refine ⟨⟨⟨h.wellFormed, h.conclusion⟩, h.dependency⟩, ?_⟩
  apply List.all_eq_true.mpr
  intro f hf
  simpa using h.supported f hf

theorem TokenInvariant.accepts {fs : List Formula} {height K : Nat}
    {token : BranchToken fs.length K} (h : TokenInvariant fs height token) (goal : Formula) :
    tokenAcceptsB fs goal height token =
      ((fs.get token.formulaColumn == goal) &&
        token.dependency.toList.all (fun bit => bit = false)) := by
  simp only [tokenAcceptsB, h.valid, Bool.true_and, ← h.conclusion,
    h.height, decide_true, Bool.and_true]

def compactAccepts (fs : List Formula) (goal : Formula) {K : Nat}
    (token : Option (BranchToken fs.length K)) : Bool :=
  match token with
  | none => false
  | some t => (fs.get t.formulaColumn == goal) &&
      t.dependency.toList.all (fun bit => bit = false)

theorem find_accepts_eq (fs : List Formula) (goal : Formula) {height K : Nat}
    (state : BranchState fs.length K) (valid : StateInvariant fs height state) :
    (acceptedToken? fs goal height state).isSome =
      (List.finRange K).any (fun c => compactAccepts fs goal (state c)) := by
  simp only [acceptedToken?, List.isSome_find?, liveTokens]
  rw [List.any_filterMap]
  apply List.any_congr rfl
  intro c
  cases h : state c with
  | none => rfl
  | some token =>
    exact (valid c token h).accepts goal

theorem occurrence_marked_compact (fs : List Formula) (goal : Formula) (height K : Nat)
    (assignment : OccurrenceAssignment fs.length height K) :
    occurrenceMarkedB fs goal height K assignment =
      (!(evalOccurrence fs height K assignment).error &&
       (List.finRange K).any (fun c =>
         compactAccepts fs goal ((evalOccurrence fs height K assignment).state c))) := by
  rw [occurrenceMarkedB, find_accepts_eq fs goal _
    (occurrence_invariant fs height K assignment)]

end DLDS.ProofSearch.GridSearch
