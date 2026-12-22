import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.IntroductionTrace

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow.ProductionRows
namespace DLDS.Compression.GuardedContraction

def action (phase : Phase) (s : State) (u v : Vertex) : Option (DLDS.Compression.Adaptive.Action s) :=
  match phase with
  | .mde => DLDS.Compression.Ancestry.AncestrySchedule.action .mde s u v
  | .mue =>
    match DLDS.Compression.Contraction.plan s.graph u v with
    | .error _ => DLDS.Compression.Ancestry.AncestrySchedule.action .mue s u v
    | .ok p =>
      if DLDS.Compression.SharingActions.supported p then DLDS.Compression.Ancestry.AncestrySchedule.action .mue s u v
      else
        let d := DLDS.Compression.Ancestry.deduction s u v p
        if smaller : d.graph.NODES.length < s.graph.NODES.length then
          some ⟨u,v,p.ruleName++"+ancestry-paths",d,smaller⟩
        else none


theorem action_supported (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v = .ok p)
    (supported : DLDS.Compression.SharingActions.supported p = true) :
    action .mue s u v = DLDS.Compression.Ancestry.AncestrySchedule.action .mue s u v := by
  simp only [action,matched,supported,ite_true]

theorem action_unmatched (s : State) (u v : Vertex) (message : String)
    (matched : DLDS.Compression.Contraction.plan s.graph u v = .error message) :
    action .mue s u v = DLDS.Compression.Ancestry.AncestrySchedule.action .mue s u v := by
  simp only [action,matched]


theorem family_action {k s} (past : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue (DLDS.Compression.SharingFamily.initial k) s)
    (u v : Vertex) (member : (u,v) ∈ pending .mue s.graph) :
    action .mue s u v = DLDS.Compression.Ancestry.AncestrySchedule.action .mue s u v := by
  cases matched : DLDS.Compression.Contraction.plan s.graph u v with
  | error message => exact action_unmatched s u v message matched
  | ok p =>
    exact action_supported s u v p matched
      (DLDS.Compression.Ancestry.AncestrySchedule.mue_matched_supported past u v member p matched)


end DLDS.Compression.GuardedContraction
