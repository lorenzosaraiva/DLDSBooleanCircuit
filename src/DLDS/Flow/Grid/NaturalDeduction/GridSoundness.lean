import DLDS.Graph.DLDS

 

 

open DLDS.Flow.Semantic

namespace DLDS.Flow.GridCertificateSoundness


inductive _root_.DLDS.NaturalDeduction.Tree where
  | hyp (formula : Formula)
  | intro (alpha beta : Formula) (premise : DLDS.NaturalDeduction.Tree)
  | elim (alpha beta : Formula) (major minor : DLDS.NaturalDeduction.Tree)
  deriving Repr, BEq

def _root_.DLDS.NaturalDeduction.Tree.conclusion : DLDS.NaturalDeduction.Tree -> Formula
  | .hyp formula => formula
  | .intro alpha beta _ => alpha >> beta
  | .elim _ beta _ _ => beta

def _root_.DLDS.NaturalDeduction.Tree.dependencies : DLDS.NaturalDeduction.Tree -> List Formula
  | .hyp formula => [formula]
  | .intro alpha _ premise =>
      (premise.dependencies.filter fun formula => formula != alpha).eraseDups
  | .elim _ _ major minor => (major.dependencies ++ minor.dependencies).eraseDups

def _root_.DLDS.NaturalDeduction.Tree.height : DLDS.NaturalDeduction.Tree -> Nat
  | .hyp _ => 0
  | .intro _ _ premise => premise.height + 1
  | .elim _ _ major minor => max major.height minor.height + 1

def _root_.DLDS.NaturalDeduction.Tree.wellFormedB : DLDS.NaturalDeduction.Tree -> Bool
  | .hyp _ => true
  | .intro _ beta premise => premise.wellFormedB && premise.conclusion == beta
  | .elim alpha beta major minor =>
      major.wellFormedB && minor.wellFormedB &&
      major.conclusion == (alpha >> beta) && minor.conclusion == alpha

inductive _root_.DLDS.NaturalDeduction.Derives : List Formula -> Formula -> Prop where
  | hyp {context formula} : formula ∈ context -> DLDS.NaturalDeduction.Derives context formula
  | intro {context alpha beta} :
      DLDS.NaturalDeduction.Derives (alpha :: context) beta -> DLDS.NaturalDeduction.Derives context (alpha >> beta)
  | elim {context alpha beta} :
      DLDS.NaturalDeduction.Derives context (alpha >> beta) -> DLDS.NaturalDeduction.Derives context alpha -> DLDS.NaturalDeduction.Derives context beta

theorem _root_.DLDS.NaturalDeduction.Derives.mono {context context' formula}
    (derivation : DLDS.NaturalDeduction.Derives context formula)
    (subset : ∀ phi, phi ∈ context -> phi ∈ context') :
    DLDS.NaturalDeduction.Derives context' formula := by
  induction derivation generalizing context' with
  | hyp member => exact .hyp (subset _ member)
  | @intro context alpha beta premise ih =>
      apply DLDS.NaturalDeduction.Derives.intro
      apply ih (context' := alpha :: context')
      intro phi member
      simp only [List.mem_cons] at member ⊢
      rcases member with equal | member
      · exact Or.inl equal
      · exact Or.inr (subset phi member)
  | elim major minor ihMajor ihMinor =>
      exact .elim (ihMajor subset) (ihMinor subset)

theorem _root_.DLDS.NaturalDeduction.Tree.derives_dependencies (tree : DLDS.NaturalDeduction.Tree)
    (wellFormed : tree.wellFormedB = true) :
    DLDS.NaturalDeduction.Derives tree.dependencies tree.conclusion := by
  induction tree with
  | hyp formula =>
      exact DLDS.NaturalDeduction.Derives.hyp (List.Mem.head [])
  | intro alpha beta premise ih =>
      simp only [DLDS.NaturalDeduction.Tree.wellFormedB, Bool.and_eq_true, beq_iff_eq] at wellFormed
      obtain ⟨premiseWellFormed, premiseConclusion⟩ := wellFormed
      have premiseDerives := ih premiseWellFormed
      rw [premiseConclusion] at premiseDerives
      apply DLDS.NaturalDeduction.Derives.intro
      apply DLDS.NaturalDeduction.Derives.mono premiseDerives
      intro phi member
      by_cases equal : phi = alpha
      · subst phi
        exact List.Mem.head _
      · exact List.mem_cons_of_mem _ (by
          simp only [DLDS.NaturalDeduction.Tree.dependencies, List.mem_eraseDups, List.mem_filter]
          exact ⟨member, by simpa using equal⟩)
  | elim alpha beta major minor ihMajor ihMinor =>
      simp only [DLDS.NaturalDeduction.Tree.wellFormedB, Bool.and_eq_true, beq_iff_eq] at wellFormed
      obtain ⟨⟨⟨majorWellFormed, minorWellFormed⟩, majorConclusion⟩,
        minorConclusion⟩ := wellFormed
      have majorDerives := ihMajor majorWellFormed
      have minorDerives := ihMinor minorWellFormed
      rw [majorConclusion] at majorDerives
      rw [minorConclusion] at minorDerives
      apply DLDS.NaturalDeduction.Derives.elim
      · apply DLDS.NaturalDeduction.Derives.mono majorDerives
        intro phi member
        simp only [DLDS.NaturalDeduction.Tree.dependencies, List.mem_eraseDups, List.mem_append]
        exact Or.inl member
      · apply DLDS.NaturalDeduction.Derives.mono minorDerives
        intro phi member
        simp only [DLDS.NaturalDeduction.Tree.dependencies, List.mem_eraseDups, List.mem_append]
        exact Or.inr member

theorem extracted_certificate_sound {tree : DLDS.NaturalDeduction.Tree} {goal : Formula}
    (wellFormed : tree.wellFormedB = true)
    (conclusion : tree.conclusion = goal)
    (discharged : tree.dependencies = []) :
    DLDS.NaturalDeduction.Derives [] goal := by
  have proof := tree.derives_dependencies wellFormed
  rw [discharged, conclusion] at proof
  exact proof




lemma dependencies_empty_of_depVector_all_false
    (fs dependencies : List Formula)
    (hsupport : ∀ formula ∈ dependencies, formula ∈ fs)
    (hallFalse : (depVector fs dependencies).toList.all (· = false) = true) :
    dependencies = [] := by
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro formula hmember
  have hformula := hsupport formula hmember
  rw [List.mem_iff_getElem] at hformula
  obtain ⟨index, hindex, hget⟩ := hformula
  let position : Fin fs.length := ⟨index, hindex⟩
  have hbitTrue : (depVector fs dependencies).get position = true := by
    rw [depVector_get]
    simp [position, hget, hmember]
  have hbitMem : (depVector fs dependencies).get position ∈
      (depVector fs dependencies).toList := by
    rw [List.mem_iff_getElem]
    exact ⟨index, by simpa [position] using hindex, rfl⟩
  have hbitFalse := List.all_eq_true.mp hallFalse _ hbitMem
  simp [hbitTrue] at hbitFalse


end DLDS.Flow.GridCertificateSoundness
