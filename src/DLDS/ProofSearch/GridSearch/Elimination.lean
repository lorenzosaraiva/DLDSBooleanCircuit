import DLDS.ProofSearch.GridSearch.Introduction

 

namespace DLDS.ProofSearch.GridSearch
open DLDS.Flow.Semantic DLDS.Flow.Semantic.BranchingGrid DLDS.Search.Circuit DLDS.Flow.GridCertificateSoundness

theorem elimination_form {K : Nat} (fs : List Formula) (level : Nat)
    (state : BranchState fs.length K) (m q r : Fin K) (c : Fin fs.length)
    (major minor : BranchToken fs.length K)
    (hm : state m = some major) (hn : state q = some minor) :
    executeInstruction fs level state (.elim m q r c) =
      if decide (m ≠ q) && decide (fs.get major.formulaColumn =
          fs.get minor.formulaColumn >> fs.get c) &&
          carrierAvailableAfterTwo state m q r then
        { state := (((ageState level state).set m none).set q none).set r
            (some (mkToken fs r c level
              (.elim (fs.get minor.formulaColumn) (fs.get c) major.tree minor.tree)))
          error := false }
      else { state := ageState level state, error := true } := by
  simp only [executeInstruction, ageState, hm, hn, Option.map_some, ageToken]
  by_cases same : m = q
  · simp [same]
  · cases shape : fs.get major.formulaColumn with
    | atom text => simp [same, shape]
    | implication a b =>
      by_cases left : fs[minor.formulaColumn.val] = a
      · by_cases right : fs[c.val] = b
        · simp [same, shape, left, right, carrierAvailableAfterTwo, ageState]
        · simp [same, left, right, Ne.symm right]
      · simp [same, left, Ne.symm left]

theorem elim_output {K scope d : Nat} (fs : List Formula)
    (major minor : Slot fs.length (Expr scope)) (conclusion : Fin fs.length → Expr scope)
    (bits : Bits) (mt nt : BranchToken fs.length K) (result : Fin K) (c : Fin fs.length)
    (level : Nat) (hm : TokenInvariant fs d mt) (hn : TokenInvariant fs d nt)
    (rm : denotes bits major = project (some mt))
    (rn : denotes bits minor = project (some nt))
    (hc : ∀ i, (conclusion i).value bits = decide (c = i)) :
    denotes bits
      (⟨.constant true, conclusion, fun i => (major.dependency i).disj (minor.dependency i)⟩) =
      project (some (mkToken fs result c level
        (.elim (fs.get nt.formulaColumn) (fs.get c) mt.tree nt.tree))) := by
  have dm (i : Fin fs.length) : (major.dependency i).value bits = mt.dependency.get i :=
    congrArg (fun s => s.dependency i) rm
  have dn (i : Fin fs.length) : (minor.dependency i).value bits = nt.dependency.get i :=
    congrArg (fun s => s.dependency i) rn
  simp only [denotes, Slot.map, Expr.value, project, mkToken]
  congr 1
  · funext i; exact hc i
  · funext i
    rw [Expr.value_disj, dm, dn, hm.dependency, hn.dependency]
    simp [depVector_get, DLDS.NaturalDeduction.Tree.dependencies]

theorem elim_correct {K scope d : Nat} (fs : List Formula) (level : Nat)
    (state : BranchState fs.length K) (slots : Fin K → Slot fs.length (Expr scope))
    (source minor target : Fin K → Expr scope) (conclusion : Fin fs.length → Expr scope)
    (bits : Bits) (m q r : Fin K) (c : Fin fs.length)
    (valid : StateInvariant fs d state) (rep : Represents slots bits state)
    (hs : ∀ i, (source i).value bits = decide (m = i))
    (hn : ∀ i, (minor i).value bits = decide (q = i))
    (ht : ∀ i, (target i).value bits = decide (r = i))
    (hc : ∀ i, (conclusion i).value bits = decide (c = i)) :
    StepRepresents (elimStep fs source minor target conclusion slots) bits
      (executeInstruction fs level state (.elim m q r c)) := by
  have live := selected_live source slots bits state rep m hs
  have minorLive := selected_live minor slots bits state rep q hn
  have targetLive := selected_live target slots bits state rep r ht
  have equalST := equivalent_selected source target bits m r hs ht
  have equalNT := equivalent_selected minor target bits q r hn ht
  have equalSN := equivalent_selected source minor bits m q hs hn
  cases hm : state m with
  | none =>
    constructor
    · intro i
      simpa [elimStep, denotes_choose, Expr.value, live, hm, executeInstruction, ageState] using rep i
    · simp [elimStep, Expr.value, live, hm, executeInstruction, ageState]
  | some mt =>
    cases hq : state q with
    | none =>
      constructor
      · intro i
        simpa [elimStep, denotes_choose, Expr.value, live, minorLive, hm, hq,
          executeInstruction, ageState] using rep i
      · simp [elimStep, Expr.value, live, minorLive, hm, hq, executeInstruction, ageState]
    | some nt =>
      have fm := selected_formula source slots bits state rep m mt hm hs
      have fn := selected_formula minor slots bits state rep q nt hq hn
      have shape := relation_value (selectSlot source slots).formula (selectSlot minor slots).formula conclusion
        (fun m p c => decide (fs.get m = fs.get p >> fs.get c)) bits
        mt.formulaColumn nt.formulaColumn c fm fn hc
      have output := elim_output fs (selectSlot source slots) (selectSlot minor slots) conclusion
        bits mt nt r c level (valid m mt hm) (valid q nt hq)
        (by simpa [hm] using (denotes_selected source slots bits m hs).trans (rep m))
        (by simpa [hq] using (denotes_selected minor slots bits q hn).trans (rep q)) hc
      rw [elimination_form fs level state m q r c mt nt hm hq]
      let accepted := decide (m ≠ q) &&
        decide (fs.get mt.formulaColumn = fs.get nt.formulaColumn >> fs.get c) &&
        carrierAvailableAfterTwo state m q r
      have condition :
        (Expr.conj (selectSlot source slots).live
          (.conj (selectSlot minor slots).live
          (.conj (.neg (equivalent source minor))
          (.conj (relation (selectSlot source slots).formula (selectSlot minor slots).formula conclusion
            (fun m p c => decide (fs.get m = fs.get p >> fs.get c)))
            (((equivalent source target).disj (equivalent minor target)).disj
              (.neg (selectSlot target slots).live)))))).value bits = accepted := by
        simp only [Expr.value, Expr.value_disj, live, minorLive, targetLive, equalST, equalNT,
          equalSN, shape, hm, hq, Option.isSome_some, Bool.true_and]
        simp [accepted, carrierAvailableAfterTwo, eq_comm, Bool.and_assoc]
      have combine (e : Expr scope) : (Expr.conj (Expr.conj (selectSlot source slots).live
          (.conj (selectSlot minor slots).live
          (.conj (.neg (equivalent source minor))
          (.conj (relation (selectSlot source slots).formula (selectSlot minor slots).formula conclusion
            (fun m p c => decide (fs.get m = fs.get p >> fs.get c)))
            (((equivalent source target).disj (equivalent minor target)).disj
              (.neg (selectSlot target slots).live)))))) e).value bits = (accepted && e.value bits) := by
        change ((Expr.conj (selectSlot source slots).live
          (.conj (selectSlot minor slots).live
          (.conj (.neg (equivalent source minor))
          (.conj (relation (selectSlot source slots).formula (selectSlot minor slots).formula conclusion
            (fun m p c => decide (fs.get m = fs.get p >> fs.get c)))
            (((equivalent source target).disj (equivalent minor target)).disj
              (.neg (selectSlot target slots).live)))))).value bits && e.value bits) = _
        rw [condition]
      constructor
      · intro i
        simp only [elimStep, denotes_choose, combine, Expr.value_disj, hs, hn, ht]
        change (if accepted && decide (r = i) then _ else
          if accepted && (decide (m = i) || decide (q = i)) then _ else _) = _
        by_cases yes : accepted = true
        · have hy : (decide (m ≠ q) && decide (fs.get mt.formulaColumn =
              fs.get nt.formulaColumn >> fs.get c) && carrierAvailableAfterTwo state m q r) = true := yes
          simp only [yes, hy, Bool.true_and, if_true, decide_eq_true_eq, Bool.or_eq_true]
          by_cases atR : i = r
          · subst i; simpa [BranchState.set] using output
          · by_cases atM : i = m
            · subst i; simp [BranchState.set, atR, Ne.symm atR]
            · by_cases atQ : i = q
              · subst i; simp [BranchState.set, atR, Ne.symm atR]
              · simpa [BranchState.set, atR, atM, atQ, Ne.symm atR, Ne.symm atM, Ne.symm atQ,
                  ageState] using rep i
        · have no : accepted = false := Bool.eq_false_iff.mpr yes
          have hn' : (decide (m ≠ q) && decide (fs.get mt.formulaColumn =
              fs.get nt.formulaColumn >> fs.get c) && carrierAvailableAfterTwo state m q r) = false := no
          simp only [no, hn', Bool.false_and, Bool.false_eq_true, if_false]
          exact (rep i).trans (project_age level state i).symm
      · change Bool.not (_ : Bool) = _
        rw [condition]
        dsimp only [accepted]
        split <;> rename_i result
        · simp only [result, Bool.not_true]
        · have zero := Bool.eq_false_iff.mpr result
          simp only [zero, Bool.not_false]

end DLDS.ProofSearch.GridSearch
