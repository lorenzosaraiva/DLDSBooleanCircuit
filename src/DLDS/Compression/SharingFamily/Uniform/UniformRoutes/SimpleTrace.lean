import DLDS.Compression.SharingFamily.Uniform.Frontier
import DLDS.Compression.SharingFamily.Uniform.Simple

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open DLDS.Compression.SimpleFusion (Simple)
namespace DLDS.Compression.Ancestry.Uniform

theorem mue_no_fork {k s u v} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (ports : FreshPorts s.graph)
    (frontier : OrderedFrontier s.graph) (member : (u,v)∈pending .mue s.graph) :
    ∀e∈s.graph.EDGES,∀f∈s.graph.EDGES,e.START=f.START → e.END=u → f.END=v → False := by
  have pair := pending_pair .mue s.graph u v member
  intro e he f hf source finish target
  have listed := (frame.incidence.attached e he).1
  have level := frame.levels e he
  rw [finish] at level
  have fresh : e.START.COLLAPSED=false := by
    cases flag : e.START.COLLAPSED with
    | false => rfl
    | true =>
      have bound := frontier e.START listed flag (u,v) member
      change e.START.LEVEL≤u.LEVEL at bound
      omega
  have same := (ports e.START listed fresh).2 e he f hf rfl source.symm
  exact pair.2.2.1 (finish.symm.trans ((congrArg Deduction.END same).trans target))

theorem outgoing_targets_nodup (d : Graph) (simple : Simple d) (nodup : d.EDGES.Nodup) (u : Vertex) :
    ((DLDS.Compression.MixedEliminationContraction.outgoing d u).map Deduction.END).Nodup := by
  apply List.Nodup.map_on _ (nodup.filter _)
  intro e he f hf same
  have left := (DLDS.Compression.Fan.outgoing_member _ _ _).mp he
  have right := (DLDS.Compression.Fan.outgoing_member _ _ _).mp hf
  exact simple e left.1 f right.1 (left.2.trans right.2.symm) same

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_next_simple {k s u v name z} (frame : Frame k s) (ports : FreshPorts s.graph)
    (frontier : OrderedFrontier s.graph) (before : Simple s.graph)
    (member : (u,v)∈pending .mue s.graph) (chosen : next .mue s u v=some (name,z)) : Simple z.graph := by
  have pair := pending_pair .mue s.graph u v member
  have nofork := mue_no_fork frame ports frontier member
  simp only [next] at chosen
  split at chosen
  · rename_i p hp
    split at chosen
    · cases chosen; exact deduction_simple s u v p frame pair.1 before nofork hp
    · contradiction
  · cases h : joint s u v with
    | none => simp [h] at chosen
    | some out =>
      simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
      rcases chosen with ⟨rfl,rfl⟩
      exact joint_simple s u v out frame pair.1 before nofork h

theorem mue_action_simple {k s u v rest} (frame : Frame k s) (ports : FreshPorts s.graph)
    (frontier : OrderedFrontier s.graph) (before : Simple s.graph)
    (head : pending .mue s.graph=(u,v)::rest) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : action .mue s u v=some a) : Simple a.next.graph := by
  unfold action at chosen
  cases h : next .mue s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact mue_next_simple frame ports frontier before (by rw [head]; simp) h
    · contradiction

theorem mue_trace_simple {k s z} (trace : Trace .mue s z) (frame : Frame k s)
    (ports : FreshPorts s.graph) (frontier : OrderedFrontier s.graph) (before : Simple s.graph) : Simple z.graph := by
  induction trace with
  | refl => exact before
  | @step s z u v rest a head chosen tail ih =>
    exact ih (action_frame frame head a chosen) (mue_action_ports ports head a chosen)
      (mue_action_frontier frontier head a chosen) (mue_action_simple frame ports frontier before head a chosen)

theorem mue_simple {k s} (trace : Trace .mue (initial k) s) : Simple s.graph :=
  mue_trace_simple trace (initial_frame k) (initial_ports k) (initial_frontier k)
    (DLDS.Compression.SimpleFusion.tree_simple (DLDS.Size.SharingFamily.tree k))

/-- The fan matcher's prohibition on multiple full uses at one consumer
is discharged on every structural MUE prefix, for every listed source. -/
theorem mue_consumer_unique {k s} (trace : Trace .mue (initial k) s) (u : Vertex) :
    ((DLDS.Compression.MixedEliminationContraction.outgoing s.graph u).map Deduction.END).Nodup := by
  have lists := trace_selection trace (initial_frame k) (initial_selection k).1 (initial_selection k).2
  exact outgoing_targets_nodup s.graph (mue_simple trace) lists.2 u

end DLDS.Compression.Ancestry.AncestrySchedule
