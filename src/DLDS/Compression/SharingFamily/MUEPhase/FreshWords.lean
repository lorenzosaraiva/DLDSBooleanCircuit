import DLDS.Compression.SharingFamily.MUEPhase.AncestralTrace

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

def FreshLongPaths (d : Graph) : Prop := ∀a∈d.PATHS,a.END.COLLAPSED=false → 2≤a.COLOURS.length

theorem location_fresh_prior (u v x : Vertex) (fresh : (location u v x).COLLAPSED=false) : x.COLLAPSED=false := by
  by_cases chosen : x=u ∨ x=v
  · simp [location_point,chosen,DLDS.Compression.Contraction.replacement] at fresh
  · simpa only [location_point,chosen,ite_false] using fresh

theorem side_derived_long (d : Graph) (f : Vertex→Vertex) (change : Deduction→Deduction)
    (nonempty : NonemptyPaths d) (x : Vertex) (kind : DLDS.Compression.Contraction.Kind)
    (derived : kind≠.extended ∧ kind≠.hypothesis) (a : Ancestral) (member : a∈side d f change x kind) :
    2≤a.COLOURS.length := by
  simp only [side,show (kind==.extended)=false by simpa using derived.1,
    show (kind==.hypothesis)=false by simpa using derived.2,Bool.false_eq_true,ite_false] at member
  split at member
  · simp only [List.mem_flatMap,List.mem_map] at member
    obtain ⟨e,_,out,_,rfl⟩ := member
    simp
  · simp only [List.mem_flatMap,List.mem_map] at member
    obtain ⟨prior,ho,e,_,w,hw,rfl⟩ := member
    have length := transport_word_length d change prior w hw
    have priorNonempty := nonempty prior (List.mem_filter.mp ho).1
    have positive : 0<prior.COLOURS.length := by
      cases h : prior.COLOURS with
      | nil => exact False.elim (priorNonempty h)
      | cons c rest => simp
    change 2≤(w.length+1)
    omega

theorem recolour_fresh_long (s : State) (selected : Deduction) (before : FreshLongPaths s.graph) :
    FreshLongPaths (DLDS.Compression.JointRecolour.apply s selected).graph := by
  intro a ha fresh
  obtain ⟨prior,ho,ha⟩ := List.mem_flatMap.mp (List.mem_eraseDups.mp ha)
  obtain ⟨word,hw,rfl⟩ := List.mem_map.mp ha
  have length := DLDS.Compression.JointRecolour.image_length s.graph selected prior.END prior.COLOURS prior.START word hw
  change 2≤word.length
  rw [length]
  exact before prior ho fresh

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_deduction_fresh_long {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (before : FreshLongPaths s.graph)
    (p : DLDS.Compression.Contraction.Plan) (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) :
    FreshLongPaths (deduction s u v p).graph := by
  have kinds := mue_deduction_kinds trace head p matched
  have nonempty := mue_trace_nonempty_paths trace (initial_nonempty_paths k)
  intro a member fresh
  simp only [deduction,deductionGraph,List.mem_eraseDups,records,List.mem_append] at member
  rcases member with (kept|left)|right
  · obtain ⟨prior,ho,ha⟩ := List.mem_flatMap.mp kept
    obtain ⟨w,hw,rfl⟩ := List.mem_map.mp ha
    have length := transport_word_length s.graph (transportDeduction u v p) prior w hw
    change 2≤w.length
    rw [length]
    exact before prior (List.mem_filter.mp ho).1 (location_fresh_prior u v prior.END fresh)
  · cases flag : u.COLLAPSED with
    | true =>
      have kind : p.leftKind=.extended := by simpa only [flag,ite_true] using kinds.2.2
      simp [side,kind] at left
    | false =>
      have kind : p.leftKind=.elimination := by simpa only [flag,ite_false] using kinds.2.2
      exact side_derived_long _ _ _ nonempty u p.leftKind (by simp [kind]) a left
  · exact side_derived_long _ _ _ nonempty v p.rightKind (by simp [kinds.2.1]) a right

theorem fan_fresh_long (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan) (before : FreshLongPaths s.graph) :
    FreshLongPaths (DLDS.Compression.Fan.applyPlan s u v p).graph := by
  intro a member fresh
  simp only [DLDS.Compression.Fan.applyPlan,DLDS.Compression.Fan.graph,List.mem_eraseDups,List.mem_map,DLDS.Compression.Fan.records,List.mem_append] at member
  obtain ⟨prior,(kept|moved)|updated,rfl⟩ := member
  · exact before prior (List.mem_filter.mp kept).1 (location_fresh_prior u v prior.END fresh)
  · obtain ⟨record,_,rfl⟩ := moved
    simp [DLDS.Compression.Contraction.mapAncestor,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,DLDS.Compression.Contraction.replacement] at fresh
  · cases List.mem_singleton.mp updated
    simp [DLDS.Compression.Contraction.mapAncestor,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,DLDS.Compression.Contraction.replacement] at fresh

theorem joint_fresh_long (s : State) (u v : Vertex) (z : State) (before : FreshLongPaths s.graph)
    (chosen : joint s u v=some z) : FreshLongPaths z.graph := by
  simp only [joint,Bind.bind,Option.bind] at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error message => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption] at chosen
    repeat' first | contradiction | split at chosen | dsimp at chosen
    all_goals cases chosen; exact recolour_fresh_long _ _ (fan_fresh_long s u v p before)

theorem mue_next_fresh_long {k s u v rest name z} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (before : FreshLongPaths s.graph)
    (chosen : next .mue s u v=some (name,z)) : FreshLongPaths z.graph := by
  simp only [next] at chosen
  split at chosen
  · rename_i p hp
    split at chosen
    · cases chosen; exact mue_deduction_fresh_long trace head before p hp
    · contradiction
  · cases h : joint s u v with
    | none => simp [h] at chosen
    | some out =>
      simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
      rcases chosen with ⟨rfl,rfl⟩
      exact joint_fresh_long s u v out before h

theorem mue_action_fresh_long {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (before : FreshLongPaths s.graph)
    (a : DLDS.Compression.Adaptive.Action s) (chosen : action .mue s u v=some a) : FreshLongPaths a.next.graph := by
  unfold action at chosen
  cases h : next .mue s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact mue_next_fresh_long trace head before h
    · contradiction

theorem mue_trace_fresh_long {k s z} (trace : Trace .mue s z)
    (past : Trace .mue (initial k) s) (before : FreshLongPaths s.graph) : FreshLongPaths z.graph := by
  induction trace with
  | refl => exact before
  | @step s z u v rest a head chosen tail ih =>
    exact ih (past.transitive (.step head chosen (.refl _))) (mue_action_fresh_long past head before a chosen)

theorem mue_fresh_long {k s} (trace : Trace .mue (initial k) s) : FreshLongPaths s.graph :=
  mue_trace_fresh_long trace (.refl _) (by intro a ha; contradiction)

end DLDS.Compression.Ancestry.AncestrySchedule
