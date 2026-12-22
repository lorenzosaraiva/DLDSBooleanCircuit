import DLDS.Flow.Routes.RouteFlow.EdgeDependencyCharacterization
import DLDS.Flow.Routes.Route.IndexedMultipleTokenModel
import DLDS.Flow.Grid.BranchingCompleteness

 

open DLDS.Flow.Semantic DLDS.Flow.Routes
open DLDS.Flow.RouteIndexedMultiToken
open DLDS.Flow.Semantic.BranchingGrid DLDS.Flow.GridCertificateSoundness

namespace DLDS.Flow.FlowBranchingGridBridge



lemma normalizeDep_eq_of_membership {left right : Dep}
    (hleft : CanonicalDep left) (hright : CanonicalDep right)
    (hmembership : forall formula, formula ∈ left ↔ formula ∈ right) :
    left = right := by
  apply canonicalDep_eq_of_depSetEq hleft hright
  rw [depSetEq_eq_true_iff]
  exact hmembership


lemma normalize_dependencies_intro (alpha beta : Formula) (tree : DLDS.NaturalDeduction.Tree) :
    _root_.DLDS.Flow.normalizeDep (DLDS.NaturalDeduction.Tree.intro alpha beta tree).dependencies =
      depRemove (_root_.DLDS.Flow.normalizeDep tree.dependencies) alpha := by
  apply normalizeDep_eq_of_membership
  · exact normalizeDep_canonical _
  · exact depRemove_canonical _ _
  · intro formula
    simp [DLDS.NaturalDeduction.Tree.dependencies, _root_.DLDS.Flow.Routes.mem_depRemove]

lemma normalize_dependencies_elim (alpha beta : Formula)
    (major minor : DLDS.NaturalDeduction.Tree) :
    _root_.DLDS.Flow.normalizeDep (DLDS.NaturalDeduction.Tree.elim alpha beta major minor).dependencies =
      mergeDependencies (_root_.DLDS.Flow.normalizeDep minor.dependencies)
        (_root_.DLDS.Flow.normalizeDep major.dependencies) := by
  apply normalizeDep_eq_of_membership
  · exact normalizeDep_canonical _
  · exact mergeDependencies_canonical _ _
  · intro formula
    simp [DLDS.NaturalDeduction.Tree.dependencies, _root_.DLDS.Flow.Routes.mem_mergeDependencies, or_comm]


lemma elimPairsAt_formula (d : Graph) (vertex major minor : Vertex)
    (member : (major, minor) ∈ elimPairsAt d vertex) :
    major.FORMULA = minor.FORMULA >> vertex.FORMULA := by
  simp only [elimPairsAt, List.mem_flatMap] at member
  obtain ⟨major', _majorPred, minorWitness⟩ := member
  rw [List.mem_filterMap] at minorWitness
  obtain ⟨minor', _minorPred, produced⟩ := minorWitness
  split at produced <;> simp_all


lemma normalizeDep_eq_nil_iff (dependency : Dep) :
    _root_.DLDS.Flow.normalizeDep dependency = [] ↔ dependency = [] := by
  constructor
  · intro normalized
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro formula member
    have normalizedMember : formula ∈ _root_.DLDS.Flow.normalizeDep dependency :=
      mem_normalizeDep.mpr member
    simp [normalized] at normalizedMember
  · rintro rfl
    exact normalizeDep_nil


def treeFormulaCoverage (tree : DLDS.NaturalDeduction.Tree) : FormulaCovered tree.formulas tree :=
  fun _ member => member


end DLDS.Flow.FlowBranchingGridBridge
