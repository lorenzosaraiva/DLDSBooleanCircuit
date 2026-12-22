import DLDS.Compression.SharingFamily.MUEPhase.Context
import DLDS.Compression.SharingFamily.MUEPhase.FanContext
import DLDS.Compression.SharingFamily.MUEPhase.InitialOrder
import DLDS.Compression.SharingFamily.Uniform.MUEBoundary

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_next_context {k s u v rest name z} (frame : Frame k s)
    (ordered : OrderedInputs s.graph) (before : FreshContext s.graph)
    (head : pending .mue s.graph=(u,v)::rest) (chosen : next .mue s u v=some (name,z)) :
    FreshContext z.graph := by
  have executed := chosen
  have pair := pending_pair .mue s.graph u v (by rw [head]; simp)
  have raw : (u,v)∈DLDS.Compression.Adaptive.pairs s.graph.NODES :=
    (List.mem_filter.mp (List.mem_mergeSort.mp (show (u,v)∈pending .mue s.graph by rw [head]; simp))).1
  simp only [next] at chosen
  split at chosen
  · rename_i p matched
    split at chosen
    · cases chosen
      apply mue_context_transfer frame before head executed
      · exact deduction_retained_endpoint s u v p
      · intro e he target fresh
        exact Or.inl (deduction_fresh_input_record s u v p matched
          (outgoing_exists frame u pair.1 (DLDS.Flow.Fusion.matched_pair _ _ _ _ matched).2.2.1)
          e he target fresh)
    · contradiction
  · cases h : joint s u v with
    | none => simp [h] at chosen
    | some out =>
      simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
      rcases chosen with ⟨rfl,rfl⟩
      have data := joint_context_data s u v out frame ordered raw h
      exact mue_context_transfer frame before head executed data.1 data.2

theorem mue_action_context {k s u v rest} (frame : Frame k s)
    (ordered : OrderedInputs s.graph) (before : FreshContext s.graph)
    (head : pending .mue s.graph=(u,v)::rest) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : action .mue s u v=some a) : FreshContext a.next.graph := by
  unfold action at chosen
  cases h : next .mue s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact mue_next_context frame ordered before head h
    · contradiction

theorem mue_trace_context {k s z} (trace : Trace .mue s z) (frame : Frame k s)
    (rightFresh : RightFresh s.graph.NODES) (ordered : OrderedInputs s.graph)
    (before : FreshContext s.graph) : FreshContext z.graph := by
  induction trace with
  | refl => exact before
  | @step s z u v rest a head chosen tail ih =>
    exact ih (action_frame frame head a chosen) (action_selection frame rightFresh head a chosen).1
      (mue_action_ordered_inputs frame rightFresh ordered head a chosen)
      (mue_action_context frame ordered before head a chosen)

theorem mue_fresh_context {k s} (trace : Trace .mue (initial k) s) : FreshContext s.graph :=
  mue_trace_context trace (initial_frame k) (initial_selection k).1
    (initial_ordered_inputs k) (initial_fresh_context k)

theorem mue_common_consumer_collapsed {k s} (trace : Trace .mue (initial k) s)
    (e f : Deduction) (he : e∈s.graph.EDGES) (hf : f∈s.graph.EDGES)
    (same : e.END=f.END) (formula : e.START.FORMULA=f.START.FORMULA)
    (different : e.START≠f.START) : e.END.COLLAPSED=true := by
  cases flag : e.END.COLLAPSED with
  | true => rfl
  | false =>
    have frame := trace_frame trace (initial_frame k)
    have template := mue_trace_templates trace (initial_templates k) (initial_selection k).2
      e.END (frame.incidence.attached e he).2 flag
    have incomingE := mem_incoming_of_mem_edges_end_eq _ _ he rfl
    have incomingF := mem_incoming_of_mem_edges_end_eq _ _ hf same.symm
    have derived : e.END.HYPOTHESIS=false := by
      cases hyp : e.END.HYPOTHESIS with
      | false => rfl
      | true =>
        have empty := template.2 hyp
        simpa [empty] using incomingE
    have eq := DLDS.Compression.AuthorizedOriginalSeparation.equal_formula_incoming s.graph e.END template.1 derived
      e f incomingE incomingF formula
    exact False.elim (different (congrArg Deduction.START eq))

theorem mue_no_fresh_obstruction {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) : ¬ FreshObstruction s u v := by
  rintro ⟨fresh,lo,ro,left,right,same,leftArrivals,_⟩
  have pair := pending_pair .mue s.graph u v (by rw [head]; simp)
  have le : lo∈s.graph.EDGES ∧ lo.START=u :=
    (DLDS.Compression.Fan.outgoing_member _ _ _).mp (by rw [left]; simp)
  have re : ro∈s.graph.EDGES ∧ ro.START=v :=
    (DLDS.Compression.Fan.outgoing_member _ _ _).mp (by rw [right]; simp)
  have collapsed := mue_common_consumer_collapsed trace lo ro le.1 re.1 same
    (by simpa only [le.2,re.2] using pair.2.2.2.2)
    (by simpa only [le.2,re.2] using pair.2.2.1)
  rcases mue_fresh_context trace u pair.1 fresh lo le.1 le.2 collapsed with record|earlier
  · obtain ⟨a,ha,ending⟩ := record
    have member : a∈_root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph u := by
      simp [_root_.DLDS.Compression.MixedEliminationContraction.arriving,ha,ending]
    simpa [leftArrivals] using member
  · obtain ⟨w,_,hw,_,_,_⟩ := earlier
    exact pending_left_first s.graph .mue
      (List.Nodup.of_map Vertex.NUMBER (trace_frame trace (initial_frame k)).numbers) u v rest head w hw


theorem mue_phase_ne_blocked (k : Nat) : (runPhase .mue (initial k)).status≠.blocked := by
  intro blocked
  obtain ⟨_,u,v,rest,head,bad⟩ := (mue_blocked_iff_fresh k).mp blocked
  exact mue_no_fresh_obstruction (phase_facts .mue (initial k)).1 head bad


end DLDS.Compression.Ancestry.AncestrySchedule
