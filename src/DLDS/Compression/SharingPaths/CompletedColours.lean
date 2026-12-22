import DLDS.Compression.SharingPaths.ChannelBounds
import DLDS.Compression.SharingPaths.SourceCompletion

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.Ancestry DLDS.Compression.Ancestry.Uniform
namespace DLDS.Size.SharingPaths

def TwoColours (d : Graph) : Prop := ∀ e∈d.EDGES, e.COLOUR≤2

theorem deduction_two_colours {k s u v rest}
    (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (before : TwoColours s.graph) :
    TwoColours (DLDS.Compression.Ancestry.deduction s u v p).graph := by
  intro out hout
  obtain ⟨e,he,rfl⟩ := (deduction_collapse s u v p matched).edges out hout
  have prior := before e he
  by_cases common : p.edgeCase=true
  · simp only [transportDeduction,transportUse,common,↓reduceIte]
    split
    · omega
    · split <;> first | omega | exact prior
  · have sep : p.edgeCase=false := Bool.eq_false_iff.mpr common
    have channels := deduction_channels_le_two trace head p matched sep
    simp only [transportDeduction,transportUse,sep,Bool.false_eq_true,↓reduceIte]
    split
    · split <;> first | exact prior | exact channels.1
    · split <;> first | exact prior | exact channels.2

theorem recolour_edge_le (selected e : Deduction) :
    (DLDS.Compression.JointRecolour.edgeMap selected e).COLOUR≤e.COLOUR := by
  unfold DLDS.Compression.JointRecolour.edgeMap
  split <;> simp

theorem joint_two_colours {s u v z} (chosen : joint s u v=some z)
    (before : TwoColours s.graph) : TwoColours z.graph := by
  unfold joint at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error msg => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption,Bind.bind,Option.bind] at chosen
    cases hc : p.common with
    | nil => simp [hc] at chosen
    | cons common tail =>
      have geo := fan_common_geometry s u v p hp common tail hc
      have pair := DLDS.Compression.Fan.plan_pair s u v p hp
      have mapping := fan_collapse s u v p (DLDS.Compression.Fan.plan_checks s u v p hp).1 pair.2 hp
      have channel : p.channel≤2 := by rw [geo.2.2.2.1]; exact before common geo.1
      have fan : TwoColours (DLDS.Compression.Fan.applyPlan s u v p).graph := by
        intro e he
        obtain ⟨prior,ho,rfl⟩ := mapping.edges e he
        have bound := before prior ho
        simp only [DLDS.Compression.SharingFamily.Preservation.fanEdge]
        split
        · exact channel
        · exact bound
      have result (selected : Deduction) : TwoColours (DLDS.Compression.JointRecolour.apply (DLDS.Compression.Fan.applyPlan s u v p) selected).graph := by
        intro e he
        obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp he)
        exact (recolour_edge_le selected prior).trans (fan prior ho)
      simp only [hc] at chosen
      repeat' first | contradiction | split at chosen | dsimp at chosen
      all_goals cases chosen; exact result _

theorem mue_next_colours {k s u v rest name z}
    (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (before : TwoColours s.graph)
    (chosen : DLDS.Compression.Ancestry.AncestrySchedule.next .mue s u v=some (name,z)) : TwoColours z.graph := by
  simp only [DLDS.Compression.Ancestry.AncestrySchedule.next] at chosen
  split at chosen
  · rename_i p hp
    split at chosen
    · cases chosen; exact deduction_two_colours trace head p hp before
    · contradiction
  · cases h : joint s u v with
    | none => simp [h] at chosen
    | some out =>
      simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
      rcases chosen with ⟨rfl,rfl⟩
      exact joint_two_colours h before

theorem mue_action_colours {k s u v rest}
    (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (before : TwoColours s.graph)
    (a : DLDS.Compression.Adaptive.Action s) (chosen : DLDS.Compression.Ancestry.AncestrySchedule.action .mue s u v=some a) :
    TwoColours a.next.graph := by
  unfold DLDS.Compression.Ancestry.AncestrySchedule.action at chosen
  cases h : DLDS.Compression.Ancestry.AncestrySchedule.next .mue s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact mue_next_colours trace head before h
    · contradiction

theorem mue_trace_colours {k s z} (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue s z)
    (past : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue (initial k) s) (before : TwoColours s.graph) :
    TwoColours z.graph := by
  induction trace with
  | refl => exact before
  | @step s z u v rest a head chosen tail ih =>
    exact ih (past.transitive (.step head chosen (.refl _))) (mue_action_colours past head before a chosen)

theorem mde_two_colours (s : State) (u v : Vertex) (l r : Deduction)
    (before : TwoColours s.graph) :
    TwoColours (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)).graph := by
  intro e he
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp he)
  exact before prior ho

theorem mde_next_colours {s u v name z} (before : TwoColours s.graph)
    (chosen : DLDS.Compression.Ancestry.AncestrySchedule.next .mde s u v=some (name,z)) : TwoColours z.graph := by
  simp only [DLDS.Compression.Ancestry.AncestrySchedule.next,DLDS.Compression.SharingFamily.next] at chosen
  split at chosen
  · rename_i tag d hp
    cases chosen
    unfold DLDS.Compression.MixedEliminationContraction.applyPair at hp
    repeat' first | contradiction | split at hp | dsimp at hp
    all_goals cases hp; exact mde_two_colours s u v _ _ before
  · cases h : mdeExtended s u v with
    | none => simp [h] at chosen
    | some out =>
      simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
      rcases chosen with ⟨rfl,rfl⟩
      unfold mdeExtended at h
      repeat' first | contradiction | split at h | dsimp at h
      all_goals cases h; exact mde_two_colours s u v _ _ before

theorem mde_action_colours {s u v} (before : TwoColours s.graph)
    (a : DLDS.Compression.Adaptive.Action s) (chosen : DLDS.Compression.Ancestry.AncestrySchedule.action .mde s u v=some a) :
    TwoColours a.next.graph := by
  unfold DLDS.Compression.Ancestry.AncestrySchedule.action at chosen
  cases h : DLDS.Compression.Ancestry.AncestrySchedule.next .mde s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact mde_next_colours before h
    · contradiction

theorem mde_trace_colours {s z} (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mde s z) (before : TwoColours s.graph) :
    TwoColours z.graph := by
  induction trace with
  | refl => exact before
  | @step s z u v rest a head chosen tail ih =>
    exact ih (mde_action_colours before a chosen)

theorem completed_edge_colours (k : Nat) : TwoColours (DLDS.Compression.Output.execute k).state.graph := by
  have initialBound : TwoColours (initial k).graph := by
    intro e he
    have zero := DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph_edges_colour_zero (DLDS.Size.SharingFamily.tree k) e he
    omega
  have first := mue_trace_colours (DLDS.Compression.Ancestry.AncestrySchedule.mue_output k).1 (.refl _) initialBound
  exact mde_trace_colours (DLDS.Compression.Output.execute_phases k).1 first

/-- The ancestral words of the completed sharing-family run satisfy the sparse-word condition. -/
theorem _root_.DLDS.Size.SharingFamily.completed_sparse_words (k : Nat) :
    DLDS.Size.GraphSymbolSize.SparseWords (DLDS.Compression.Output.execute k).state.graph := by
  intro a ha
  exact ⟨completed_path_nonzero_count k a ha,
    walk_colours (completed_edge_colours k) ((DLDS.Compression.Output.execute_frame k).realized a ha)⟩

end DLDS.Size.SharingPaths
