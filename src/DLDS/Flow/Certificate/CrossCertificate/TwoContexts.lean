import DLDS.Flow.Certificate.CrossCertificate.ContextBound
import DLDS.Flow.Certificate.CrossCertificate.FilterBounds
import DLDS.Flow.QuotientGraphs.NHQuotientContexts

 

set_option linter.unusedSimpArgs false
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput
open DLDS.Flow.ProductionFlow DLDS.Flow.Certificate DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
namespace DLDS.Size.CrossCertificate


theorem conclusion_hyp (a : Formula) : (DLDS.NaturalDeduction.Tree.hyp a).conclusion = a := rfl
theorem conclusion_intro (a b : Formula) (t : DLDS.NaturalDeduction.Tree) : (DLDS.NaturalDeduction.Tree.intro a b t).conclusion = a >> b := rfl
theorem conclusion_elim (a b : Formula) (t u : DLDS.NaturalDeduction.Tree) : (DLDS.NaturalDeduction.Tree.elim a b t u).conclusion = b := rfl

def formulaContexts : DLDS.NaturalDeduction.Tree → Nat → Formula → Finset (Finset Formula)
  | t, 0, f => if t.conclusion = f then {t.dependencies.toFinset} else ∅
  | .hyp _, _+1, _ => ∅
  | .intro _ _ t, n+1, f => formulaContexts t n f
  | .elim _ _ t u, n+1, f => formulaContexts t n f ∪ formulaContexts u n f

theorem root_formula_contexts_bound (t : DLDS.NaturalDeduction.Tree) (f : Formula) :
    (formulaContexts t 0 f).card ≤ 1 := by
  simp only [formulaContexts]
  split_ifs <;> simp


theorem context_in_formula_layer (t : DLDS.NaturalDeduction.Tree) (p : Ports t) :
    (DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.context t p).toFinset ∈
      formulaContexts t (depth t p) ((treeSpec t).formula p) := by
  induction t with
  | hyp a =>
    simp [DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.context,DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.subtree,depth,formulaContexts,treeSpec,
      conclusion_hyp,normalize_set]
  | intro a b t ih =>
    cases p with
    | none =>
      simp [DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.context,DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.subtree,depth,formulaContexts,treeSpec,
        conclusion_intro,normalize_set]
    | some p => exact ih p
  | elim a b t u iht ihu =>
    cases p with
    | none =>
      simp [DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.context,DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.subtree,depth,formulaContexts,treeSpec,
        conclusion_elim,normalize_set]
    | some p =>
      cases p with
      | inl p => exact Finset.mem_union_left _ (iht p)
      | inr p => exact Finset.mem_union_right _ (ihu p)


end DLDS.Size.CrossCertificate
