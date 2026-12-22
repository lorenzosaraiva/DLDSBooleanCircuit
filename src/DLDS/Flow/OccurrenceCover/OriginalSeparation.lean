import DLDS.Compression.Input.TreeEncodingInvariants

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Compression.AuthorizedOriginalSeparation

theorem tree_rule (t : DLDS.NaturalDeduction.Tree) (formed : t.wellFormedB = true) (v : Vertex)
    (member : v ∈ (ndTreeToGraph t).NODES) : RuleShapeOK v (ndTreeToGraph t) := by
  rcases encodeNDTreeAt_node_root_or_starts_edge t 0 1 v member with root | ⟨e,he,source⟩
  · rw [root]
    exact (encodeNDTreeAt_root_rule_correct t 0 1 formed).1
  · rw [← source]
    exact (encodeNDTreeAt_edges_rule_correct t 0 1 formed e he).1

theorem classified_hypothesis (d : Graph) (v : Vertex)
    (classified : classifyRule? v d = some .hypothesis) : v.HYPOTHESIS = true := by
  unfold classifyRule? at classified
  split at classified
  · assumption
  · dsimp only at classified
    split at classified
    · split at classified <;> cases classified
    · split at classified
      · cases classified
      · split at classified <;> cases classified
    · cases classified

theorem equal_formula_incoming (d : Graph) (v : Vertex) (shaped : RuleShapeOK v d)
    (derived : v.HYPOTHESIS = false) (e f : Deduction)
    (he : e ∈ Graph.neighborhood.incoming v d) (hf : f ∈ Graph.neighborhood.incoming v d)
    (formulas : e.START.FORMULA = f.START.FORMULA) : e = f := by
  cases classified : classifyRule? v d with
  | none => simp [RuleShapeOK,ruleShapeOKB,classified] at shaped
  | some rule =>
      cases rule with
      | hypothesis =>
          have hyp := classified_hypothesis d v classified
          simp [derived] at hyp
      | intro premise =>
          exact (classifyRule?_intro_incoming_eq classified he).trans
            (classifyRule?_intro_incoming_eq classified hf).symm
      | elim major minor =>
          have types := classifyRule?_elim_major_formula_eq_minor classified
          have unequal : major.START.FORMULA ≠ minor.START.FORMULA := by
            intro same
            exact formula_ne_implication_self _ _ (same.symm.trans types)
          rcases classifyRule?_elim_incoming_eq_major_or_minor classified he with rfl | rfl <;>
            rcases classifyRule?_elim_incoming_eq_major_or_minor classified hf with rfl | rfl
          · rfl
          · exact False.elim (unequal formulas)
          · exact False.elim (unequal formulas.symm)
          · rfl


end DLDS.Compression.AuthorizedOriginalSeparation

end
section
namespace AuthorizedCompleteRun


end AuthorizedCompleteRun

end
