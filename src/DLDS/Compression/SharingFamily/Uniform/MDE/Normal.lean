import DLDS.Compression.SharingFamily.Uniform.Coverage.SourceInvariant
import DLDS.Compression.SharingFamily.Uniform.MDE.Coverage
import DLDS.Compression.SharingFamily.Uniform.Selection

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open scoped List
namespace DLDS.Compression.Ancestry.Uniform

theorem pure_no_incoming {d x} (pure : pureHyp d x=true) (e : Deduction)
    (he : e∈d.EDGES) (endEq : e.END=x) : False := by
  have member : e∈DLDS.Compression.MixedEliminationContraction.incoming d x := by simp [DLDS.Compression.MixedEliminationContraction.incoming,he,endEq]
  simpa [(pure_empty pure).2] using member

theorem mde_pure_forward {k s u v} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (ul : u∈s.graph.NODES)
    (pu : pureHyp s.graph u=true) (pv : pureHyp s.graph v=true) (l r : Deduction)
    (x : Vertex) (pure : pureHyp s.graph x=true) :
    pureHyp (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)).graph (mdeLoc u v x)=true := by
  apply pure_of_empty (mde_hypothesis u v x (pure_empty pure).1)
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro e he
  have full := (List.mem_filter.mp he).1
  have ending : e.END=mdeLoc u v x := by simpa using (List.mem_filter.mp he).2
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp full)
  change mdeLoc u v prior.END=mdeLoc u v x at ending
  by_cases left : prior.END=u
  · exact pure_no_incoming pu prior ho left
  by_cases right : prior.END=v
  · exact pure_no_incoming pv prior ho right
  have fixed : mdeLoc u v prior.END=prior.END := by simp [mdeLoc,DLDS.Compression.MixedEliminationContraction.replaceEndpoint,left,right]
  rw [fixed] at ending
  have notFresh : prior.END≠DLDS.Compression.MixedEliminationContraction.replacement u v := by
    intro eq
    have number : prior.END.NUMBER=u.NUMBER := by simpa [DLDS.Compression.MixedEliminationContraction.replacement] using congrArg Vertex.NUMBER eq
    exact left (List.inj_on_of_nodup_map frame.numbers (frame.incidence.attached prior ho).2 ul number)
  unfold mdeLoc DLDS.Compression.MixedEliminationContraction.replaceEndpoint at ending
  split at ending
  · exact notFresh ending
  · exact pure_no_incoming pure prior ho ending

/-- The MDE rewrite cannot recreate a pending MUE pair. Every resulting pair
lifts in stored order to an original pair, whose two sources remain pure. -/
theorem mde_normal {k s u v} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (ul : u∈s.graph.NODES)
    (pu : pureHyp s.graph u=true) (pv : pureHyp s.graph v=true)
    (sameLevel : u.LEVEL=v.LEVEL) (sameFormula : u.FORMULA=v.FORMULA)
    (l r : Deduction) (finished : pending .mue s.graph=[]) :
    pending .mue (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)).graph=[] := by
  let target := (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)).graph
  have nodes : target.NODES=(s.graph.NODES.filter fun a=>a != v).map (mdeLoc u v) := by
    apply List.map_congr_left
    intro x hx
    have ne : x≠v := by simpa using (List.mem_filter.mp hx).2
    simp [mdeLoc,DLDS.Compression.MixedEliminationContraction.replaceEndpoint,ne]
  apply List.eq_nil_iff_forall_not_mem.mpr
  rintro ⟨a,b⟩ member
  have raw : (a,b)∈DLDS.Compression.Adaptive.pairs target.NODES := by
    exact ((List.mem_filter.mp (List.mem_mergeSort.mp member))).1
  rw [nodes] at raw
  obtain ⟨x,y,priorPair,hx,hy⟩ := pairs_map_preimage _ (mdeLoc u v) (mde_level u v sameLevel)
    (mde_formula u v sameFormula) a b raw
  have sub : (s.graph.NODES.filter fun a=>a != v) <+ s.graph.NODES := List.filter_sublist
  have pair := (pairs_sublist sub).subset priorPair
  have pendingPair : (x,y)∈pending .mde s.graph := by simpa [pending] using pair
  have priorPure := mde_pair_pure s.graph x y finished pendingPair
  have leftPure := mde_pure_forward frame ul pu pv l r x priorPure.1
  have rightPure := mde_pure_forward frame ul pu pv l r y priorPure.2
  exact mue_pair_eligible target a b member ⟨by simpa [hx] using leftPure,by simpa [hy] using rightPure⟩

set_option maxHeartbeats 800000 in
theorem prior_mde_normal {k s u v} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s)
    (member : (u,v)∈pending .mde s.graph) (finished : pending .mue s.graph=[])
    (tag : DLDS.Compression.MdeTranscription.Rule) (d : Graph) (chosen : DLDS.Compression.MixedEliminationContraction.applyPair s.graph u v=some (tag,d)) :
    pending .mue (mdeState s u v d).graph=[] := by
  have pair := pending_pair .mde s.graph u v member
  have pure := mde_pair_pure s.graph u v finished member
  unfold DLDS.Compression.MixedEliminationContraction.applyPair at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals cases chosen; exact mde_normal frame pair.1 pure.1 pure.2 pair.2.2.2.1 pair.2.2.2.2 _ _ finished

set_option maxHeartbeats 800000 in
theorem extended_normal {k s u v} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s)
    (member : (u,v)∈pending .mde s.graph) (finished : pending .mue s.graph=[])
    (z : State) (chosen : mdeExtended s u v=some z) : pending .mue z.graph=[] := by
  have pair := pending_pair .mde s.graph u v member
  have pure := mde_pair_pure s.graph u v finished member
  unfold mdeExtended at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals cases chosen; exact mde_normal frame pair.1 pure.1 pure.2 pair.2.2.2.1 pair.2.2.2.2 _ _ finished

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem next_mde_normal {k s u v name z} (frame : Frame k s)
    (member : (u,v)∈pending .mde s.graph) (finished : pending .mue s.graph=[])
    (chosen : next .mde s u v=some (name,z)) : pending .mue z.graph=[] := by
  simp only [next,DLDS.Compression.SharingFamily.next] at chosen
  split at chosen
  · rename_i tag d hp
    cases chosen; exact prior_mde_normal frame member finished tag d hp
  · cases h : mdeExtended s u v with
    | none => simp [h] at chosen
    | some out =>
      simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
      rcases chosen with ⟨rfl,rfl⟩
      exact extended_normal frame member finished out h

theorem action_mde_normal {k s u v rest} (frame : Frame k s)
    (head : pending .mde s.graph=(u,v)::rest) (finished : pending .mue s.graph=[])
    (a : DLDS.Compression.Adaptive.Action s) (chosen : action .mde s u v=some a) : pending .mue a.next.graph=[] := by
  unfold action at chosen
  cases h : next .mde s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact next_mde_normal frame (by rw [head]; simp) finished h
    · contradiction

theorem trace_mde_normal {k s z} (trace : Trace .mde s z) (frame : Frame k s)
    (finished : pending .mue s.graph=[]) : pending .mue z.graph=[] := by
  induction trace with
  | refl => exact finished
  | @step s z u v rest a head chosen tail ih =>
    exact ih (action_frame frame head a chosen) (action_mde_normal frame head finished a chosen)

end DLDS.Compression.Ancestry.AncestrySchedule
