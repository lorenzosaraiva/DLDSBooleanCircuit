import DLDS.Compression.SharingFamily.Uniform.Gate

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.AncestrySchedule

theorem joint_decreases (s : State) (u v : Vertex) (z : State)
    (listed : v∈s.graph.NODES) (chosen : joint s u v=some z) : z.graph.NODES.length<s.graph.NODES.length := by
  unfold joint at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error msg => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption,Bind.bind,Option.bind] at chosen
    repeat' first | contradiction | split at chosen | dsimp at chosen
    all_goals
      cases chosen
      simpa [DLDS.Compression.JointRecolour.apply,DLDS.Compression.JointRecolour.graph,DLDS.Compression.Fan.applyPlan,DLDS.Compression.Fan.graph] using
        DLDS.Compression.Adaptive.removed_lt s.graph.NODES v listed

theorem extended_decreases (s : State) (u v : Vertex) (z : State)
    (listed : v∈s.graph.NODES) (chosen : mdeExtended s u v=some z) : z.graph.NODES.length<s.graph.NODES.length := by
  unfold mdeExtended at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals
    cases chosen
    simpa [mdeState,DLDS.Compression.MixedEliminationContraction.rewrite] using DLDS.Compression.Adaptive.removed_lt s.graph.NODES v listed

theorem next_decreases (phase : Phase) (s : State) (u v : Vertex) (name : String) (z : State)
    (listed : v∈s.graph.NODES) (chosen : next phase s u v=some (name,z)) :
    z.graph.NODES.length<s.graph.NODES.length := by
  cases phase with
  | mue =>
    simp only [next] at chosen
    split at chosen
    · split at chosen
      · cases chosen
        rw [deduction_nodes]
        exact DLDS.Compression.Adaptive.deduction_decreases _ _ _ _ listed
      · contradiction
    · cases hj : joint s u v with
      | none => simp [hj] at chosen
      | some out =>
        simp only [hj,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact joint_decreases _ _ _ _ listed hj
  | mde =>
    simp only [next,DLDS.Compression.SharingFamily.next] at chosen
    split at chosen
    · rename_i tag d hd
      cases chosen
      exact DLDS.Compression.Adaptive.mde_match_decreases s u v tag d listed hd
    · cases he : mdeExtended s u v with
      | none => simp [he] at chosen
      | some out =>
        simp only [he,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact extended_decreases _ _ _ _ listed he


theorem action_exists_of_next (phase : Phase) (s : State) (u v : Vertex) (listed : v∈s.graph.NODES)
    (name : String) (z : State) (chosen : next phase s u v=some (name,z)) :
    ∃ a, action phase s u v=some a ∧ a.next=z := by
  have small := next_decreases phase s u v name z listed chosen
  exact ⟨⟨u,v,name,z,small⟩,by simp [action,chosen,small],rfl⟩

theorem fan_action {k : Nat} (s : State) (u v : Vertex) (rest : List (Vertex×Vertex))
    (frame : Frame k s) (head : pending .mue s.graph=(u,v)::rest)
    (message : String) (paperFailed : DLDS.Compression.Contraction.plan s.graph u v=.error message)
    (p : DLDS.Compression.Fan.Plan) (fan : DLDS.Compression.Fan.plan s u v=.ok p)
    (common : Deduction) (others : List Deduction) (commonHead : p.common=common::others)
    (admissible : (p.common.length≥p.priorUses.length && !(common.COLOUR==0 && common.DEPENDENCY.isEmpty))=false) :
    ∃ a, action .mue s u v=some a ∧
      a.next=DLDS.Compression.JointRecolour.apply (DLDS.Compression.Fan.applyPlan s u v p)
        (_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common) := by
  have pair := pending_pair .mue s.graph u v (by rw [head]; simp)
  have supported := DLDS.Compression.Ancestry.fan_supported s u v p frame.realized frame.levels fan
    (_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common)
  apply action_exists_of_next .mue s u v pair.2.1 "joint-common-lambda"
  simp only [next,paperFailed,joint,fan,Except.toOption,Bind.bind,Option.bind,commonHead]
  simpa only [commonHead] using (show
    (if (p.common.length≥p.priorUses.length && !(common.COLOUR==0 && common.DEPENDENCY.isEmpty)) then none
     else if DLDS.Compression.JointRecolour.supportedB (DLDS.Compression.Fan.applyPlan s u v p).graph
       (_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common) then
       some (DLDS.Compression.JointRecolour.apply (DLDS.Compression.Fan.applyPlan s u v p)
         (_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common)) else none).map
        (fun d => ("joint-common-lambda",d))=some ("joint-common-lambda",
          DLDS.Compression.JointRecolour.apply (DLDS.Compression.Fan.applyPlan s u v p)
            (_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common)) from
      (by simp_all))

theorem phase_status_gate (phase : Phase) (s : State) :
    sharedGate (runPhase phase s).state=true ↔ (runPhase phase s).status≠.semanticFailure := by
  have aux : ∀ n s, s.graph.NODES.length=n →
      (sharedGate (runPhase phase s).state=true ↔ (runPhase phase s).status≠.semanticFailure) := by
    intro n
    induction n using Nat.strong_induction_on with
    | h n ih =>
      intro s hn
      rw [runPhase]
      split
      · rename_i fail
        simp_all
      · rename_i pass
        split
        · simp_all
        · split
          · simp_all
          · rename_i a chosen
            exact ih a.next.graph.NODES.length (hn ▸ a.decreases) a.next rfl
  exact aux _ s rfl


theorem initial_ready (k : Nat) : sharedGate (initial k)=true :=
  (initial_frame k).gate_iff_live.mpr (DLDS.Compression.SharingFamily.Preservation.initial_live k)

end DLDS.Compression.Ancestry.AncestrySchedule
