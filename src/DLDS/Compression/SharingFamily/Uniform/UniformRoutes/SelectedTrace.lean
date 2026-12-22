import DLDS.Compression.SharingFamily.Uniform.Coverage.SourceMaps
import DLDS.Compression.SharingFamily.Uniform.Frame
import DLDS.Compression.SharingFamily.Uniform.Order
import DLDS.Compression.SharingFamily.Uniform.Selection

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

theorem joint_lists (s : State) (u v : Vertex) (z : State) (chosen : joint s u v=some z) :
    z.graph.NODES=(s.graph.NODES.filter fun x=>x != v).map (fun x=>if x==u then DLDS.Compression.Contraction.replacement u v else x) ∧
    z.graph.EDGES.Nodup := by
  simp only [joint,Bind.bind,Option.bind] at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error message => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption] at chosen
    repeat' first | contradiction | split at chosen | dsimp at chosen
    all_goals cases chosen; exact ⟨rfl,DLDS.Flow.Semantic.List.eraseDups_nodup' _⟩

set_option maxHeartbeats 800000 in
theorem prior_mde_lists (s : State) (u v : Vertex) (tag : DLDS.Compression.MdeTranscription.Rule) (d : Graph)
    (chosen : DLDS.Compression.MixedEliminationContraction.applyPair s.graph u v=some (tag,d)) :
    (mdeState s u v d).graph.NODES=(s.graph.NODES.filter fun x=>x != v).map (fun x=>if x==u then DLDS.Compression.MixedEliminationContraction.replacement u v else x) ∧
    (mdeState s u v d).graph.EDGES.Nodup := by
  unfold DLDS.Compression.MixedEliminationContraction.applyPair at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals cases chosen; exact ⟨rfl,DLDS.Flow.Semantic.List.eraseDups_nodup' _⟩

set_option maxHeartbeats 800000 in
theorem extended_lists (s : State) (u v : Vertex) (z : State) (chosen : mdeExtended s u v=some z) :
    z.graph.NODES=(s.graph.NODES.filter fun x=>x != v).map (fun x=>if x==u then DLDS.Compression.MixedEliminationContraction.replacement u v else x) ∧
    z.graph.EDGES.Nodup := by
  unfold mdeExtended at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals cases chosen; exact ⟨rfl,DLDS.Flow.Semantic.List.eraseDups_nodup' _⟩

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem next_lists (phase : Phase) (s : State) (u v : Vertex) (name : String) (z : State)
    (chosen : next phase s u v=some (name,z)) :
    (match phase with
     | .mue => z.graph.NODES=(s.graph.NODES.filter fun x=>x != v).map (fun x=>if x==u then DLDS.Compression.Contraction.replacement u v else x)
     | .mde => z.graph.NODES=(s.graph.NODES.filter fun x=>x != v).map (fun x=>if x==u then DLDS.Compression.MixedEliminationContraction.replacement u v else x)) ∧
    z.graph.EDGES.Nodup := by
  cases phase with
  | mue =>
    simp only [next] at chosen
    split at chosen
    · rename_i p hp
      split at chosen
      · cases chosen; exact ⟨rfl,DLDS.Flow.Semantic.List.eraseDups_nodup' _⟩
      · contradiction
    · cases h : joint s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact joint_lists s u v out h
  | mde =>
    simp only [next,DLDS.Compression.SharingFamily.next] at chosen
    split at chosen
    · rename_i tag d hp
      cases chosen; exact prior_mde_lists s u v tag d hp
    · cases h : mdeExtended s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact extended_lists s u v out h

theorem next_right_fresh {k phase s u v rest name z} (frame : Frame k s)
    (before : RightFresh s.graph.NODES) (head : pending phase s.graph=(u,v)::rest)
    (chosen : next phase s u v=some (name,z)) : RightFresh z.graph.NODES := by
  have nodup := List.Nodup.of_map Vertex.NUMBER frame.numbers
  have first := pending_left_first s.graph phase nodup u v rest head
  have pair := pending_pair phase s.graph u v (by rw [head]; simp)
  have nodes := (next_lists phase s u v name z chosen).1
  cases phase with
  | mue =>
    rw [nodes]
    exact collapse_right_fresh s.graph.NODES u v _ (location u v) (location_point u v)
      (DLDS.Compression.Fan.location_level u v pair.2.2.2.1) (location_formula u v pair.2.2.2.2) before first
  | mde =>
    rw [nodes]
    apply collapse_right_fresh s.graph.NODES u v _ (mdeLoc u v) _
      (mde_level u v pair.2.2.2.1) (mde_formula u v pair.2.2.2.2) before first
    intro x; simp [mdeLoc,DLDS.Compression.MixedEliminationContraction.replaceEndpoint]

theorem action_selection {k phase s u v rest} (frame : Frame k s)
    (before : RightFresh s.graph.NODES) (head : pending phase s.graph=(u,v)::rest)
    (a : DLDS.Compression.Adaptive.Action s) (chosen : action phase s u v=some a) :
    RightFresh a.next.graph.NODES ∧ a.next.graph.EDGES.Nodup := by
  unfold action at chosen
  cases h : next phase s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen
      exact ⟨next_right_fresh frame before head h,(next_lists phase s u v name z h).2⟩
    · contradiction

theorem trace_selection {k phase s z} (trace : Trace phase s z) (frame : Frame k s)
    (before : RightFresh s.graph.NODES) (edges : s.graph.EDGES.Nodup) :
    RightFresh z.graph.NODES ∧ z.graph.EDGES.Nodup := by
  induction trace with
  | refl => exact ⟨before,edges⟩
  | @step s z u v rest a head chosen tail ih =>
    have child := action_selection frame before head a chosen
    exact ih (action_frame frame head a chosen) child.1 child.2

theorem initial_selection (k : Nat) : RightFresh (initial k).graph.NODES ∧ (initial k).graph.EDGES.Nodup := by
  constructor
  · intro u v member
    exact DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph_nodes_uncollapsed (DLDS.Size.SharingFamily.tree k) v
      (DLDS.Compression.Adaptive.pair_sound _ u v member).2.1
  · exact List.Nodup.of_map Deduction.START (DLDS.Compression.HorizontalCompressionInput.encodeNDTreeAt_edge_starts_nodup _ _ _)


end DLDS.Compression.Ancestry.AncestrySchedule
