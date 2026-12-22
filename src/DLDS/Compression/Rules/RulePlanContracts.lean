import DLDS.Compression.Rules.RuleClassAlgebra
import DLDS.Graph.DLDS

 

section
open DLDS.Flow.Semantic

namespace DLDS.Compression.ContractionAlgebra

structure PlanBoundary (graph : Graph) (left right : Vertex) (plan : DLDS.Compression.Contraction.Plan) : Prop where
  sameLevel : left.LEVEL = right.LEVEL
  sameFormula : left.FORMULA = right.FORMULA
  outgoingLeft : plan.leftOutgoing = _root_.DLDS.Compression.MixedEliminationContraction.outgoing graph left
  outgoingRight : _root_.DLDS.Compression.MixedEliminationContraction.outgoing graph right = [plan.rightOutgoing]
  rightKind : DLDS.Compression.Contraction.freshKind graph right = some plan.rightKind
  leftKind : if left.COLLAPSED then plan.leftKind = .extended
    else DLDS.Compression.Contraction.freshKind graph left = some plan.leftKind
  edgeCase : plan.edgeCase = plan.leftOutgoing.all (fun edge => edge.END == plan.rightOutgoing.END)

theorem fresh_kind_incoming_zero (graph : Graph) (vertex : Vertex) (kind : DLDS.Compression.Contraction.Kind)
    (recognized : DLDS.Compression.Contraction.freshKind graph vertex = some kind) :
    ∀ edge ∈ _root_.DLDS.Compression.MixedEliminationContraction.incoming graph vertex, edge.COLOUR = 0 := by
  have all : (_root_.DLDS.Compression.MixedEliminationContraction.incoming graph vertex).all DLDS.Compression.Contraction.ordinary = true := by
    by_contra absent
    have failed : (_root_.DLDS.Compression.MixedEliminationContraction.incoming graph vertex).all DLDS.Compression.Contraction.ordinary = false :=
      Bool.eq_false_iff.mpr absent
    simp [DLDS.Compression.Contraction.freshKind, failed] at recognized
  intro edge member
  have checked := List.all_eq_true.mp all edge member
  have both : edge.COLOUR = 0 ∧ edge.DEPENDENCY.isEmpty = false := by
    simpa [DLDS.Compression.Contraction.ordinary, Bool.and_eq_true] using checked
  exact both.1

theorem mapped_edge_levels (left right : Vertex) (edge : Deduction)
    (same : left.LEVEL = right.LEVEL)
    (unit : edge.START.LEVEL = edge.END.LEVEL+1) :
    (_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction left right (DLDS.Compression.Contraction.replacement left right) edge).START.LEVEL =
      (_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction left right (DLDS.Compression.Contraction.replacement left right) edge).END.LEVEL+1 := by
  simpa only [_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction, endpoint_level left right _ same] using unit


theorem rewrite_levels (graph : Graph) (left right : Vertex) (plan : DLDS.Compression.Contraction.Plan)
    (boundary : PlanBoundary graph left right plan) (levels : _root_.DLDS.Flow.UnitLevels graph) :
    _root_.DLDS.Flow.UnitLevels (DLDS.Compression.Contraction.rewrite graph left right plan) := by
  have leftLevels : ∀ edge ∈ plan.leftOutgoing, left.LEVEL = edge.END.LEVEL+1 := by
    intro edge member
    rw [boundary.outgoingLeft] at member
    obtain ⟨listed, source⟩ := List.mem_filter.mp member
    have equal : edge.START = left := by simpa using source
    simpa only [equal] using levels edge listed
  have rightMember : plan.rightOutgoing ∈ _root_.DLDS.Compression.MixedEliminationContraction.outgoing graph right := by
    rw [boundary.outgoingRight]; simp
  obtain ⟨rightListed, rightSource⟩ := List.mem_filter.mp rightMember
  have rightEqual : plan.rightOutgoing.START = right := by simpa using rightSource
  have rightLevel : left.LEVEL = plan.rightOutgoing.END.LEVEL+1 := by
    rw [boundary.sameLevel]
    simpa only [rightEqual] using levels plan.rightOutgoing rightListed
  have headLevel : left.LEVEL =
      (plan.leftOutgoing.headD plan.rightOutgoing).END.LEVEL+1 := by
    cases shape : plan.leftOutgoing with
    | nil => simpa [shape] using rightLevel
    | cons first rest => simpa [shape] using leftLevels first (by simp [shape])
  intro checkedEdge member
  simp only [DLDS.Compression.Contraction.rewrite,List.mem_eraseDups,List.mem_map,List.mem_append] at member
  obtain ⟨prior, included, rfl⟩ := member
  rcases included with retained | uses
  · exact mapped_edge_levels left right prior boundary.sameLevel
      (levels prior (List.mem_filter.mp retained).1)
  · have priorLevel : prior.START.LEVEL = prior.END.LEVEL+1 := by
      split at uses
      · have equal : prior = edge (DLDS.Compression.Contraction.replacement left right)
          (plan.leftOutgoing.headD plan.rightOutgoing).END 0 [] := by simpa using uses
        subst prior
        exact headLevel
      · rcases List.mem_append.mp uses with fromLeft | fromRight
        · obtain ⟨preceding, listed, rfl⟩ := List.mem_map.mp fromLeft
          exact leftLevels preceding listed
        · have equal : prior = edge (DLDS.Compression.Contraction.replacement left right) plan.rightOutgoing.END
            plan.rightColour plan.rightOutgoing.DEPENDENCY := by simpa using fromRight
          subst prior
          exact rightLevel
    exact mapped_edge_levels left right prior boundary.sameLevel priorLevel


end DLDS.Compression.ContractionAlgebra

end
section
namespace DLDS.Compression.ContractionAlgebra


theorem endpoint_self (left right fresh : Vertex) :
    _root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint left right fresh fresh = fresh := by
  unfold _root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint
  split <;> rfl


end DLDS.Compression.ContractionAlgebra

end
