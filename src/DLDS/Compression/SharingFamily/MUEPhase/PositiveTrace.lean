import DLDS.Compression.SharingFamily.MUEPhase.PositiveColours

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

theorem joint_positive_unique {k} (s : State) (u v : Vertex) (z : State)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (hu : u∈s.graph.NODES) (before : PositiveUnique s.graph)
    (chosen : DLDS.Compression.SharingFamily.joint s u v=some z) : PositiveUnique z.graph := by
  unfold DLDS.Compression.SharingFamily.joint at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error msg => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption,Bind.bind,Option.bind] at chosen
    cases hc : p.common with
    | nil => simp [hc] at chosen
    | cons common rest =>
      simp only [hc] at chosen
      split at chosen
      · contradiction
      · split at chosen
        · cases chosen; exact recolour_positive_unique _ _ (fan_positive_unique s u v p frame hu before hp)
        · contradiction

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_next_positive_unique {k s u v name z} (frame : Frame k s) (ports : FreshPorts s.graph)
    (selection : RightFresh s.graph.NODES) (before : PositiveUnique s.graph)
    (member : (u,v)∈pending .mue s.graph) (chosen : next .mue s u v=some (name,z)) : PositiveUnique z.graph := by
  have pair := pending_pair .mue s.graph u v member
  have raw : (u,v)∈DLDS.Compression.Adaptive.pairs s.graph.NODES := (List.mem_filter.mp (List.mem_mergeSort.mp member)).1
  simp only [next] at chosen
  split at chosen
  · rename_i p hp
    split at chosen
    · cases chosen; exact deduction_positive_unique s u v p frame pair.1 pair.2.1 ports (selection u v raw) before hp
    · contradiction
  · cases h : joint s u v with
    | none => simp [h] at chosen
    | some out =>
      simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
      rcases chosen with ⟨rfl,rfl⟩
      exact joint_positive_unique s u v out frame pair.1 before h

theorem mue_action_positive_unique {k s u v rest} (frame : Frame k s) (ports : FreshPorts s.graph)
    (selection : RightFresh s.graph.NODES) (before : PositiveUnique s.graph)
    (head : pending .mue s.graph=(u,v)::rest) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : action .mue s u v=some a) : PositiveUnique a.next.graph := by
  unfold action at chosen
  cases h : next .mue s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact mue_next_positive_unique frame ports selection before (by rw [head]; simp) h
    · contradiction

theorem mue_trace_positive_unique {k s z} (trace : Trace .mue s z) (frame : Frame k s)
    (ports : FreshPorts s.graph) (selection : RightFresh s.graph.NODES) (before : PositiveUnique s.graph) :
    PositiveUnique z.graph := by
  induction trace with
  | refl => exact before
  | @step s z u v rest a head chosen tail ih =>
    exact ih (action_frame frame head a chosen) (mue_action_ports ports head a chosen)
      (action_selection frame selection head a chosen).1
      (mue_action_positive_unique frame ports selection before head a chosen)

theorem mue_positive_unique {k s} (trace : Trace .mue (initial k) s) : PositiveUnique s.graph := by
  apply mue_trace_positive_unique trace (initial_frame k) (initial_ports k) (initial_selection k).1
  intro e he f hf starts colours positive
  have zero := DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph_edges_colour_zero (DLDS.Size.SharingFamily.tree k) e he
  omega

theorem mue_fan_positive_unique {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Fan.Plan)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) : PositiveUnique (DLDS.Compression.Fan.applyPlan s u v p).graph :=
  fan_positive_unique s u v p (trace_frame trace (initial_frame k))
    (pending_pair .mue s.graph u v (by rw [head]; simp)).1 (mue_positive_unique trace) matched

end DLDS.Compression.Ancestry.AncestrySchedule
