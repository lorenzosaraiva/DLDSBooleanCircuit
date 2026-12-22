import DLDS.Compression.Rules.RulePlanContracts

 

open DLDS.Flow.Semantic

namespace DLDS.Compression.ContractionAlgebra

theorem replacement_ne_left (left right : Vertex) : DLDS.Compression.Contraction.replacement left right ≠ left := by
  intro equal
  have past := congrArg (fun vertex : Vertex => vertex.PAST.length) equal
  simp only [DLDS.Compression.Contraction.replacement,node,List.length_append,List.length_cons] at past
  omega

theorem replacement_not_prior (graph : Graph) (left right : Vertex)
    (numbers : (graph.NODES.map Vertex.NUMBER).Nodup) (present : left ∈ graph.NODES) :
    DLDS.Compression.Contraction.replacement left right ∉ graph.NODES := by
  intro member
  have equal := List.inj_on_of_nodup_map numbers member present
    (replacement_number left right)
  exact replacement_ne_left left right equal

theorem replacement_member (graph : Graph) (left right : Vertex) (plan : DLDS.Compression.Contraction.Plan)
    (present : left ∈ graph.NODES) (different : left ≠ right) :
    DLDS.Compression.Contraction.replacement left right ∈ (DLDS.Compression.Contraction.rewrite graph left right plan).NODES := by
  rw [rewrite_nodes]
  exact List.mem_map.mpr ⟨left,List.mem_filter.mpr ⟨present,by simp [different]⟩,by simp⟩

theorem endpoint_member (graph : Graph) (left right vertex : Vertex) (plan : DLDS.Compression.Contraction.Plan)
    (leftMember : left ∈ graph.NODES) (different : left ≠ right) (present : vertex ∈ graph.NODES) :
    _root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint left right (DLDS.Compression.Contraction.replacement left right) vertex ∈
      (DLDS.Compression.Contraction.rewrite graph left right plan).NODES := by
  by_cases first : vertex = left
  · subst vertex
    simpa [_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint] using replacement_member graph left right plan leftMember different
  · by_cases second : vertex = right
    · subst vertex
      simpa [_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint] using replacement_member graph left right plan leftMember different
    · simpa [_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,first,second] using
        rewrite_pending_survives graph left right vertex plan present first second

theorem rewrite_attached (graph : Graph) (left right : Vertex) (plan : DLDS.Compression.Contraction.Plan)
    (boundary : PlanBoundary graph left right plan)
    (attached : ∀ edge ∈ graph.EDGES, edge.START ∈ graph.NODES ∧ edge.END ∈ graph.NODES)
    (leftMember : left ∈ graph.NODES) (different : left ≠ right) :
    ∀ edge ∈ (DLDS.Compression.Contraction.rewrite graph left right plan).EDGES,
      edge.START ∈ (DLDS.Compression.Contraction.rewrite graph left right plan).NODES ∧
      edge.END ∈ (DLDS.Compression.Contraction.rewrite graph left right plan).NODES := by
  have leftTargets : ∀ edge ∈ plan.leftOutgoing, edge.END ∈ graph.NODES := by
    intro edge member
    rw [boundary.outgoingLeft] at member
    exact (attached edge (List.mem_filter.mp member).1).2
  have rightMember : plan.rightOutgoing ∈ _root_.DLDS.Compression.MixedEliminationContraction.outgoing graph right := by
    rw [boundary.outgoingRight]; simp
  have rightTarget := (attached plan.rightOutgoing (List.mem_filter.mp rightMember).1).2
  have headTarget : (plan.leftOutgoing.headD plan.rightOutgoing).END ∈ graph.NODES := by
    cases shape : plan.leftOutgoing with
    | nil => simpa [shape] using rightTarget
    | cons first rest => simpa [shape] using leftTargets first (by simp [shape])
  intro checkedEdge member
  simp only [DLDS.Compression.Contraction.rewrite,List.mem_eraseDups,List.mem_map,List.mem_append] at member
  obtain ⟨prior,included,rfl⟩ := member
  rcases included with retained | uses
  · obtain ⟨source,target⟩ := attached prior (List.mem_filter.mp retained).1
    exact ⟨endpoint_member graph left right prior.START plan leftMember different source,
      endpoint_member graph left right prior.END plan leftMember different target⟩
  · have priorSource : prior.START = DLDS.Compression.Contraction.replacement left right := by
      split at uses
      · have equal : prior = edge (DLDS.Compression.Contraction.replacement left right)
          (plan.leftOutgoing.headD plan.rightOutgoing).END 0 [] := by simpa using uses
        subst prior; rfl
      · rcases List.mem_append.mp uses with fromLeft | fromRight
        · obtain ⟨preceding,listed,rfl⟩ := List.mem_map.mp fromLeft
          rfl
        · have equal : prior = edge (DLDS.Compression.Contraction.replacement left right) plan.rightOutgoing.END
            plan.rightColour plan.rightOutgoing.DEPENDENCY := by simpa using fromRight
          subst prior; rfl
    have priorTarget : prior.END ∈ graph.NODES := by
      split at uses
      · have equal : prior = edge (DLDS.Compression.Contraction.replacement left right)
          (plan.leftOutgoing.headD plan.rightOutgoing).END 0 [] := by simpa using uses
        subst prior; exact headTarget
      · rcases List.mem_append.mp uses with fromLeft | fromRight
        · obtain ⟨preceding,listed,rfl⟩ := List.mem_map.mp fromLeft
          exact leftTargets preceding listed
        · have equal : prior = edge (DLDS.Compression.Contraction.replacement left right) plan.rightOutgoing.END
            plan.rightColour plan.rightOutgoing.DEPENDENCY := by simpa using fromRight
          subst prior; exact rightTarget
    constructor
    · change _root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint left right (DLDS.Compression.Contraction.replacement left right) prior.START ∈ _
      rw [priorSource,endpoint_self]
      exact replacement_member graph left right plan leftMember different
    · exact endpoint_member graph left right prior.END plan leftMember different priorTarget

end DLDS.Compression.ContractionAlgebra
