import DLDS.Flow.Routes.RouteFlow.EdgeDependencyCharacterization
import DLDS.NaturalDeduction.RoutePremises

 

open DLDS.Flow.Semantic DLDS.Flow.Routes

namespace DLDS.Flow.ValidDLDSDecomposition



private lemma classifyRule_hypothesis_hypothesis
    {d : Graph} {v : Vertex}
    (classified : classifyRule? v d = some .hypothesis) :
    v.HYPOTHESIS = true := by
  unfold classifyRule? at classified
  by_cases hypothesis : v.HYPOTHESIS = true
  · exact hypothesis
  · simp only [hypothesis] at classified
    cases incoming : Graph.neighborhood.incoming v d with
    | nil => simp [incoming] at classified
    | cons edge rest =>
        cases rest with
        | nil => simp [incoming] at classified
        | cons edge' rest' =>
            cases rest' with
            | nil =>
                simp only [incoming] at classified
                split at classified
                · rename_i impossible
                  simp at impossible
                · split at classified <;> simp at classified
            | cons edge'' rest'' => simp [incoming] at classified

private lemma classifyRule_intro_shape
    {d : Graph} {v : Vertex} {premise : Deduction}
    (classified : classifyRule? v d = some (.intro premise)) :
    NodeIntroShape d v := by
  have classifiedOriginal := classified
  unfold classifyRule? at classified
  by_cases hypothesis : v.HYPOTHESIS = true
  · simp [hypothesis] at classified
  · simp only [hypothesis] at classified
    cases incoming : Graph.neighborhood.incoming v d with
    | nil => simp [incoming] at classified
    | cons edge rest =>
        cases rest with
        | nil =>
            simp only [incoming, Bool.false_eq_true, ↓reduceIte] at classified
            split at classified
            next consequent =>
              have edgeEq : edge = premise := by
                simpa using classified
              subst edge
              obtain ⟨alpha, beta, formula⟩ :=
                classifyRule?_intro_formula_implication
                  (d := d) (v := v) (p := premise) classifiedOriginal
              have premiseFormula : premise.START.FORMULA = beta := by
                rw [formula] at consequent
                simpa [consequent?] using consequent.symm
              refine ⟨premise, alpha, beta, ?_, incoming, formula,
                premiseFormula, ?_⟩
              · exact Bool.eq_false_of_not_eq_true hypothesis
              · unfold elimPairsAt
                rw [predsOf_eq, incoming]
                simp [formula_ne_implication_self]
            next notConsequent => simp at classified
        | cons edge' rest' =>
            cases rest' with
            | nil =>
                simp only [incoming] at classified
                split at classified
                · simp at classified
                · split at classified <;> simp at classified
            | cons edge'' rest'' => simp [incoming] at classified

private lemma classifyRule_elim_shape
    {d : Graph} {v : Vertex} {major minor : Deduction}
    (classified : classifyRule? v d = some (.elim major minor)) :
    NodeElimShape d v := by
  have majorMember := (classifyRule?_elim_major_mem_incoming classified).1
  have minorMember : minor ∈ Graph.neighborhood.incoming v d := by
    unfold classifyRule? at classified
    by_cases hypothesis : v.HYPOTHESIS = true
    · simp [hypothesis] at classified
    · simp only [hypothesis] at classified
      cases incoming : Graph.neighborhood.incoming v d with
      | nil => simp [incoming] at classified
      | cons edge rest =>
          cases rest with
          | nil => simp [incoming] at classified
          | cons edge' rest' =>
              cases rest' with
              | nil =>
                  simp only [incoming] at classified
                  split at classified
                  next direct =>
                    simp_all
                  next notDirect =>
                    split at classified
                    next reverse =>
                      simp at classified
                      have minorEq := classified.2
                      subst minor
                      simp
                    next notReverse =>
                      split at classified
                      next reverse' =>
                        simp at classified
                        have minorEq := classified.2
                        subst minor
                        simp
                      next notReverse' => simp at classified
              | cons edge'' rest'' => simp [incoming] at classified
  have majorPred : major.START ∈ predsOf d v := by
    rw [predsOf_eq, List.mem_eraseDups, List.mem_map]
    exact ⟨major, majorMember, rfl⟩
  have minorPred : minor.START ∈ predsOf d v := by
    rw [predsOf_eq, List.mem_eraseDups, List.mem_map]
    exact ⟨minor, minorMember, rfl⟩
  have pairMember : (major.START, minor.START) ∈ elimPairsAt d v := by
    unfold elimPairsAt
    rw [List.mem_flatMap]
    refine ⟨major.START, majorPred, ?_⟩
    rw [List.mem_filterMap]
    refine ⟨minor.START, minorPred, ?_⟩
    simp [classifyRule?_elim_major_formula_eq_minor classified]
  refine ⟨?_, ?_, ?_⟩
  · by_contra hypothesis
    have : v.HYPOTHESIS = true := by simpa using hypothesis
    unfold classifyRule? at classified
    simp [this] at classified
  · cases preds : predsOf d v with
    | nil => simp [preds] at minorPred
    | cons first rest => rfl
  · exact List.ne_nil_of_mem pairMember


theorem validDLDS_structuralValid {d : Graph} (valid : ValidDLDS d) :
    structuralValid d := by
  refine ⟨valid.leveledColored, ?_, ?_⟩
  · intro edge member
    exact valid.hygiene.2.1 member
  intro v member incomingNonempty outgoingNonempty
  have rule := valid.localRuleCorrect v member outgoingNonempty
  unfold RuleShapeOK ruleShapeOKB at rule
  cases classified : classifyRule? v d with
  | none => simp [classified] at rule
  | some kind =>
      cases kind with
      | hypothesis =>
          have hypothesis := classifyRule_hypothesis_hypothesis classified
          have noIncoming := valid.hypNoIncoming v member hypothesis
          exact (incomingNonempty noIncoming).elim
      | intro premise => exact Or.inr (classifyRule_intro_shape classified)
      | elim major minor => exact Or.inl (classifyRule_elim_shape classified)














end DLDS.Flow.ValidDLDSDecomposition
