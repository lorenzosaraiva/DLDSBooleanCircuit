import DLDS.Compression.SharingFamily.MUEPhase.MUE
import DLDS.Compression.SharingPaths.JointIncoming

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.Ancestry DLDS.Compression.Ancestry.Uniform
namespace DLDS.Size.SharingPaths

theorem mue_next_peers {k s u v rest name z}
    (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (before : IncomingPeers s.graph)
    (chosen : DLDS.Compression.Ancestry.AncestrySchedule.next .mue s u v=some (name,z)) : IncomingPeers z.graph := by
  simp only [DLDS.Compression.Ancestry.AncestrySchedule.next] at chosen
  split at chosen
  · rename_i p hp
    split at chosen
    · cases chosen; exact deduction_incoming_peers trace head p hp before
    · contradiction
  · cases h : joint s u v with
    | none => simp [h] at chosen
    | some out =>
      simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
      rcases chosen with ⟨rfl,rfl⟩
      exact joint_incoming_peers trace head h before

theorem mue_action_peers {k s u v rest}
    (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (before : IncomingPeers s.graph)
    (a : DLDS.Compression.Adaptive.Action s) (chosen : DLDS.Compression.Ancestry.AncestrySchedule.action .mue s u v=some a) :
    IncomingPeers a.next.graph := by
  unfold DLDS.Compression.Ancestry.AncestrySchedule.action at chosen
  cases h : DLDS.Compression.Ancestry.AncestrySchedule.next .mue s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact mue_next_peers trace head before h
    · contradiction

theorem mue_trace_peers {k s z} (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue s z)
    (past : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue (initial k) s) (before : IncomingPeers s.graph) :
    IncomingPeers z.graph := by
  induction trace with
  | refl => exact before
  | @step s z u v rest a head chosen tail ih =>
    exact ih (past.transitive (.step head chosen (.refl _))) (mue_action_peers past head before a chosen)

theorem initial_peers (k : Nat) : IncomingPeers (initial k).graph := by
  intro e he flag bad
  have fresh : e.END.COLLAPSED=false :=
    DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph_nodes_uncollapsed (DLDS.Size.SharingFamily.tree k) e.END
      ((DLDS.Compression.Ancestry.AncestrySchedule.initial_frame k).incidence.attached e he).2
  simp_all

theorem mue_completed_peers (k : Nat) :
    IncomingPeers (DLDS.Compression.Ancestry.AncestrySchedule.runPhase .mue (initial k)).state.graph :=
  mue_trace_peers (DLDS.Compression.Ancestry.AncestrySchedule.mue_output k).1 (.refl _) (initial_peers k)

end DLDS.Size.SharingPaths
