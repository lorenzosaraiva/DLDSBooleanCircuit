import DLDS.Flow.Grid.Branching

 

namespace DLDS.ProofSearch.GridSearch
open DLDS.Flow.Semantic DLDS.Flow.Semantic.BranchingGrid DLDS.Flow.GridCertificateSoundness

structure TokenInvariant (fs : List Formula) (depth : Nat) {K : Nat}
    (token : BranchToken fs.length K) : Prop where
  wellFormed : token.tree.wellFormedB = true
  conclusion : fs.get token.formulaColumn = token.tree.conclusion
  dependency : token.dependency = depVector fs token.tree.dependencies
  supported : ∀ f ∈ token.tree.dependencies, f ∈ fs
  height : token.tree.height ≤ depth

def StateInvariant (fs : List Formula) (depth : Nat) {K : Nat}
    (state : BranchState fs.length K) : Prop :=
  ∀ carrier token, state carrier = some token → TokenInvariant fs depth token

theorem TokenInvariant.mono {fs : List Formula} {d e K : Nat}
    {token : BranchToken fs.length K} (h : TokenInvariant fs d token) (le : d ≤ e) :
    TokenInvariant fs e token := { h with height := h.height.trans le }

theorem TokenInvariant.age {fs : List Formula} {d K : Nat}
    {token : BranchToken fs.length K} (h : TokenInvariant fs d token) (level : Nat) :
    TokenInvariant fs d (ageToken level token) :=
  { wellFormed := h.wellFormed, conclusion := h.conclusion, dependency := h.dependency,
    supported := h.supported, height := h.height }

theorem TokenInvariant.carrier {fs : List Formula} {d K : Nat}
    {token : BranchToken fs.length K} (h : TokenInvariant fs d token) (carrier : Fin K) :
    TokenInvariant fs d { token with carrier := carrier } :=
  { wellFormed := h.wellFormed, conclusion := h.conclusion, dependency := h.dependency,
    supported := h.supported, height := h.height }

theorem StateInvariant.mono {fs : List Formula} {d e K : Nat}
    {state : BranchState fs.length K} (h : StateInvariant fs d state) (le : d ≤ e) :
    StateInvariant fs e state := fun c t ht => (h c t ht).mono le

theorem StateInvariant.age {fs : List Formula} {d K : Nat}
    {state : BranchState fs.length K} (h : StateInvariant fs d state) (level : Nat) :
    StateInvariant fs d (ageState level state) := by
  intro c t ht
  simp only [ageState, Option.map_eq_some_iff] at ht
  obtain ⟨prior, found, rfl⟩ := ht
  exact (h c prior found).age level

theorem StateInvariant.set {fs : List Formula} {d K : Nat}
    {state : BranchState fs.length K} (h : StateInvariant fs d state)
    (carrier : Fin K) (value : Option (BranchToken fs.length K))
    (valid : ∀ token, value = some token → TokenInvariant fs d token) :
    StateInvariant fs d (state.set carrier value) := by
  intro c t ht
  by_cases same : c = carrier
  · subst c; exact valid t (by simpa using ht)
  · exact h c t (by simpa [BranchState.set, same] using ht)

theorem initial_invariant (fs : List Formula) (K level : Nat) :
    StateInvariant fs 0 (initialState fs K level) := by
  intro c t ht
  unfold initialState at ht
  split at ht
  · cases ht
    constructor
    · rfl
    · rfl
    · rfl
    · intro f hf
      simp only [mkToken, DLDS.NaturalDeduction.Tree.dependencies, List.mem_singleton] at hf
      subst f; exact List.get_mem _ _
    · simp [mkToken, DLDS.NaturalDeduction.Tree.height]
  · contradiction

theorem TokenInvariant.intro {fs : List Formula} {d K : Nat}
    {token : BranchToken fs.length K} (h : TokenInvariant fs d token)
    (target : Fin K) (a c : Fin fs.length) (level : Nat)
    (formula : fs.get c = fs.get a >> fs.get token.formulaColumn) :
    TokenInvariant fs (d+1) (mkToken fs target c level
      (.intro (fs.get a) (fs.get token.formulaColumn) token.tree)) := by
  constructor
  · simpa only [mkToken, DLDS.NaturalDeduction.Tree.wellFormedB, h.wellFormed, Bool.true_and, beq_iff_eq] using h.conclusion.symm
  · exact formula
  · rfl
  · intro f hf
    simp only [mkToken, DLDS.NaturalDeduction.Tree.dependencies, List.mem_eraseDups, List.mem_filter] at hf
    exact h.supported f hf.1
  · simpa only [mkToken, DLDS.NaturalDeduction.Tree.height] using Nat.add_le_add_right h.height 1

theorem TokenInvariant.elim {fs : List Formula} {d K : Nat}
    {major minor : BranchToken fs.length K}
    (hm : TokenInvariant fs d major) (hn : TokenInvariant fs d minor)
    (target : Fin K) (c : Fin fs.length) (level : Nat) (a b : Formula)
    (majorFormula : fs.get major.formulaColumn = a >> b)
    (minorFormula : fs.get minor.formulaColumn = a)
    (resultFormula : fs.get c = b) :
    TokenInvariant fs (d+1) (mkToken fs target c level (.elim a b major.tree minor.tree)) := by
  constructor
  · have em : major.tree.conclusion = a >> b := hm.conclusion.symm.trans majorFormula
    have en : minor.tree.conclusion = a := hn.conclusion.symm.trans minorFormula
    simp [mkToken, DLDS.NaturalDeduction.Tree.wellFormedB, hm.wellFormed, hn.wellFormed, em, en]
  · exact resultFormula
  · rfl
  · intro f hf
    simp only [mkToken, DLDS.NaturalDeduction.Tree.dependencies, List.mem_eraseDups, List.mem_append] at hf
    exact hf.elim (hm.supported f) (hn.supported f)
  · simp only [mkToken, DLDS.NaturalDeduction.Tree.height]
    exact Nat.add_le_add_right (max_le hm.height hn.height) 1

theorem execute_invariant (fs : List Formula) {K d : Nat} (level : Nat)
    (state : BranchState fs.length K) (instruction : BranchInstruction fs.length K)
    (valid : StateInvariant fs d state) :
    StateInvariant fs (d+1) (executeInstruction fs level state instruction).state := by
  have aged := valid.age level
  have next := aged.mono (Nat.le_succ d)
  have clear (s : BranchState fs.length K) (h : StateInvariant fs (d+1) s) (c : Fin K) :
      StateInvariant fs (d+1) (s.set c none) := h.set c none (by simp)
  cases instruction with
  | idle => exact next
  | stop c =>
    simp only [executeInstruction]
    split
    · exact next
    · exact clear _ next c
  | move source target =>
    simp only [executeInstruction]
    split
    · exact next
    · rename_i token found
      split
      · exact (clear _ next source).set target _ (by
          intro t ht; cases ht; exact (next source token found).carrier target)
      · exact next
  | fork parent child =>
    simp only [executeInstruction]
    split
    · exact next
    · rename_i token found
      split
      · exact next
      · exact next.set child _ (by
          intro t ht; cases ht; exact (next parent token found).carrier child)
  | intro premise result antecedent conclusion =>
    simp only [executeInstruction]
    split
    · exact next
    · rename_i token found
      split
      · rename_i accepted
        simp only [Bool.and_eq_true, decide_eq_true_eq] at accepted
        have formula := accepted.1
        exact (clear _ next premise).set result _ (by
          intro t ht; cases ht
          exact (aged premise token found).intro result antecedent conclusion level formula)
      · exact next
  | elim major minor result conclusion =>
    simp only [executeInstruction]
    split
    · rename_i mt nt hm hn
      split
      · exact next
      · split
        · exact next
        · rename_i a b formula
          split
          · rename_i accepted
            simp only [Bool.and_eq_true, decide_eq_true_eq] at accepted
            exact (clear _ (clear _ next major) minor).set result _ (by
              intro t ht; cases ht
              exact (aged major mt hm).elim (aged minor nt hn) result conclusion level a b
                formula accepted.1.1 accepted.1.2)
          · exact next
    · exact next

theorem program_invariant (fs : List Formula) {K d : Nat}
    (level : Nat) (state : BranchState fs.length K) (error : Bool)
    (program : List (BranchInstruction fs.length K)) (valid : StateInvariant fs d state) :
    StateInvariant fs (d + program.length) (evalProgramList fs level state error program).state := by
  induction program generalizing d level state error with
  | nil => simpa [evalProgramList] using valid
  | cons head tail ih =>
    have step := execute_invariant fs (level-1) state head valid
    simpa [evalProgramList, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using
      ih (level-1) (executeInstruction fs (level-1) state head).state
        (error || (executeInstruction fs (level-1) state head).error) step

theorem occurrence_invariant (fs : List Formula) (height K : Nat)
    (assignment : OccurrenceAssignment fs.length height K) :
    StateInvariant fs height (evalOccurrence fs height K assignment).state := by
  simpa [evalOccurrence, occurrenceProgram] using
    program_invariant fs height (initialState fs K height) (decide (K < fs.length))
      (occurrenceProgram assignment) (initial_invariant fs K height)

end DLDS.ProofSearch.GridSearch
