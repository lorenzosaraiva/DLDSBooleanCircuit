import DLDS.Compression.Export.CompactProducer

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Flow.Compact
open DLDS.Compression.Ancestry.Uniform

def LabelOrigin (before after : Graph) : Prop :=
  ∀ e ∈ after.EDGES, e.DEPENDENCY = [] ∨ ∃ f ∈ before.EDGES, f.DEPENDENCY = e.DEPENDENCY

theorem LabelOrigin.refl (d : Graph) : LabelOrigin d d := fun e he => Or.inr ⟨e,he,rfl⟩
theorem LabelOrigin.trans {d e f} (a : LabelOrigin d e) (b : LabelOrigin e f) : LabelOrigin d f := by
  intro edge he
  rcases b edge he with empty | ⟨prior,ho,same⟩
  · exact Or.inl empty
  · rcases a prior ho with empty | ⟨first,hf,eq⟩
    · exact Or.inl (same.symm.trans empty)
    · exact Or.inr ⟨first,hf,eq.trans same⟩

theorem deduction_label_origin (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v = .ok p) :
    LabelOrigin s.graph (DLDS.Compression.Ancestry.deduction s u v p).graph := by
  intro e he
  obtain ⟨prior,ho,rfl⟩ := (deduction_collapse s u v p matched).edges e he
  change (if p.edgeCase && (prior.START==u || prior.START==v) then [] else prior.DEPENDENCY) = [] ∨
    ∃ f ∈ s.graph.EDGES, f.DEPENDENCY =
      (if p.edgeCase && (prior.START==u || prior.START==v) then [] else prior.DEPENDENCY)
  split
  · exact Or.inl rfl
  · exact Or.inr ⟨prior,ho,rfl⟩

theorem fan_label_origin (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (different : u ≠ v) (same : u.FORMULA = v.FORMULA) (matched : DLDS.Compression.Fan.plan s u v = .ok p) :
    LabelOrigin s.graph (DLDS.Compression.Fan.applyPlan s u v p).graph := by
  have frame := DLDS.Compression.Fan.plan_presentation s u v p matched
  have label : ∃ f ∈ s.graph.EDGES, f.DEPENDENCY = p.label := by
    rw [frame.label]
    cases h : p.common with
    | nil =>
      refine ⟨p.freshUse,?_,rfl⟩
      have found : p.freshUse ∈ DLDS.Compression.MixedEliminationContraction.outgoing s.graph v := by rw [frame.fresh]; simp
      exact ((DLDS.Compression.Fan.outgoing_member _ _ _).mp found).1
    | cons e rest =>
      have found : e ∈ p.priorUses := (List.mem_filter.mp (frame.groups ▸ (show e ∈ p.common by rw [h]; simp))).1
      rw [frame.prior] at found
      exact ⟨e,((DLDS.Compression.Fan.outgoing_member _ _ _).mp found).1,rfl⟩
  intro e he
  obtain ⟨prior,ho,rfl⟩ := (fan_collapse s u v p different same matched).edges e he
  by_cases eq : prior = p.freshUse
  · simpa [DLDS.Compression.SharingFamily.Preservation.fanEdge,eq] using Or.inr label
  · exact Or.inr ⟨prior,ho,by simp [DLDS.Compression.SharingFamily.Preservation.fanEdge,eq,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction]⟩

theorem recolour_label_origin (s : State) (selected : Deduction) :
    LabelOrigin s.graph (DLDS.Compression.JointRecolour.apply s selected).graph := by
  intro e he
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp he)
  by_cases eq : prior=selected
  · simp [DLDS.Compression.JointRecolour.edgeMap,eq]
  · exact Or.inr ⟨prior,ho,by simp [DLDS.Compression.JointRecolour.edgeMap,eq]⟩

theorem joint_label_origin (s : State) (u v : Vertex) (z : State)
    (different : u ≠ v) (same : u.FORMULA = v.FORMULA) (chosen : joint s u v = some z) :
    LabelOrigin s.graph z.graph := by
  simp only [joint,Bind.bind,Option.bind] at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error msg => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption] at chosen
    repeat' first | contradiction | split at chosen | dsimp at chosen
    all_goals cases chosen; exact (fan_label_origin s u v p different same hp).trans (recolour_label_origin _ _)

theorem next_label_origin (phase : Phase) (s : State) (u v : Vertex) (name : String) (z : State)
    (different : u ≠ v) (same : u.FORMULA = v.FORMULA)
    (chosen : DLDS.Compression.Ancestry.AncestrySchedule.next phase s u v = some (name,z)) : LabelOrigin s.graph z.graph := by
  cases phase with
  | mue =>
    simp only [DLDS.Compression.Ancestry.AncestrySchedule.next] at chosen
    split at chosen
    · rename_i p hp
      split at chosen
      · cases chosen; exact deduction_label_origin s u v p hp
      · contradiction
    · cases h : joint s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact joint_label_origin s u v out different same h
  | mde =>
    obtain ⟨l,r,model⟩ := DLDS.Compression.Ancestry.Existence.next_model s u v name z chosen
    rw [model.1]
    intro e he
    obtain ⟨prior,ho,rfl⟩ := (mde_collapse s u v l r same).edges e he
    exact Or.inr ⟨prior,ho,rfl⟩

theorem action_label_origin (phase : Phase) (s : State) (u v : Vertex) (a : DLDS.Compression.Adaptive.Action s)
    (different : u ≠ v) (same : u.FORMULA = v.FORMULA)
    (chosen : DLDS.Compression.Ancestry.AncestrySchedule.action phase s u v = some a) : LabelOrigin s.graph a.next.graph := by
  unfold DLDS.Compression.Ancestry.AncestrySchedule.action at chosen
  cases h : DLDS.Compression.Ancestry.AncestrySchedule.next phase s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact next_label_origin phase s u v name z different same h
    · contradiction

theorem trace_label_origin {phase s z} (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace phase s z) : LabelOrigin s.graph z.graph := by
  induction trace with
  | refl => exact .refl _
  | @step s z u v rest a head chosen tail ih =>
    have pair := pending_pair phase s.graph u v (by rw [head]; simp)
    exact (action_label_origin phase s u v a pair.2.2.1 pair.2.2.2.2 chosen).trans ih

theorem label_support (k : Nat) (e : Deduction) (he : e ∈ (package k).graph.EDGES) :
    e.DEPENDENCY.Nodup ∧ ∀ f ∈ e.DEPENDENCY, f ∈ DLDS.Compression.CoherentQuotient.vocabulary (DLDS.Size.SharingFamily.tree k) := by
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp he
  have origin := (trace_label_origin (DLDS.Compression.Ancestry.AncestrySchedule.mue_output k).1).trans
    (trace_label_origin (DLDS.Compression.Output.execute_phases k).1)
  rcases origin prior ho with empty | ⟨first,hf,same⟩
  · simp [DLDS.Flow.PastErasure.deduction,empty]
  · have supported := DLDS.Compression.CoherentQuotient.original_label_support (DLDS.Size.SharingFamily.tree k) 0 1 first hf
    change prior.DEPENDENCY.Nodup ∧ ∀ f ∈ prior.DEPENDENCY,
      f ∈ DLDS.Compression.CoherentQuotient.vocabulary (DLDS.Size.SharingFamily.tree k)
    rw [← same]
    refine ⟨supported.1,?_⟩
    intro f h
    obtain ⟨v,hv,eq⟩ := supported.2 f h
    exact List.mem_toFinset.mpr (List.mem_map.mpr ⟨v,hv,eq⟩)

end DLDS.Flow.Compact
