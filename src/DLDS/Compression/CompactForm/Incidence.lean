import DLDS.Compression.ContractionScan.Certificate

namespace DLDS.Compression.ContractionScan
open DLDS.Flow.Semantic Fusion SharingFamily HorizontalCompressionInput DLDS.Size
open ContractionAlgebra

def UseOrigin (d : Graph) (x : Vertex) (e : Deduction) : Prop :=
  ∃ prior ∈ d.EDGES, prior.START = x ∧ prior.END = e.END

def ListedUses (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) : Prop :=
  (∀ e ∈ p.leftOutgoing, UseOrigin d u e) ∧ UseOrigin d v p.rightOutgoing

theorem deduction_listed {d u v p} (h : DLDS.Compression.Contraction.plan d u v = .ok p) :
    ListedUses d u v p := by
  have b := DLDS.Flow.Fusion.matched_boundary d u v p h
  have source {x e} (he : e ∈ _root_.DLDS.Compression.MixedEliminationContraction.outgoing d x) : UseOrigin d x e := by
    have m := List.mem_filter.mp he
    exact ⟨e,m.1,by simpa using m.2,rfl⟩
  exact ⟨fun e he => source (b.outgoingLeft ▸ he),source (by rw [b.outgoingRight]; simp)⟩

theorem empty_listed {d u v p} (h : DLDS.Compression.EmptyRoute.plan d u v = .ok p) : ListedUses d u v p := by
  cases hp : DLDS.Compression.Contraction.plan (DLDS.Compression.EmptyRoute.mark d) u v with
  | error msg => simp [DLDS.Compression.EmptyRoute.plan,hp,Except.map] at h
  | ok q =>
    simp only [DLDS.Compression.EmptyRoute.plan,hp,Except.map,Except.ok.injEq] at h
    subst p
    have b := DLDS.Flow.Fusion.matched_boundary _ _ _ _ hp
    have pull {x e} (he : e ∈ _root_.DLDS.Compression.MixedEliminationContraction.outgoing (DLDS.Compression.EmptyRoute.mark d) x) :
        UseOrigin d x (DLDS.Compression.EmptyRoute.unmark d e) := by
      obtain ⟨mem,src⟩ := List.mem_filter.mp he
      obtain ⟨f,hf,rfl⟩ := List.mem_map.mp mem
      have eqs : (DLDS.Compression.EmptyRoute.markEdge d f).START = f.START := by
        unfold DLDS.Compression.EmptyRoute.markEdge; split <;> rfl
      rw [DLDS.Compression.EmptyRoute.unmark_mark d f hf]
      exact ⟨f,hf,by simpa only [eqs,beq_iff_eq] using src,rfl⟩
    refine ⟨?_,pull (by rw [b.outgoingRight]; simp)⟩
    intro e he
    obtain ⟨f,hf,rfl⟩ := List.mem_map.mp he
    exact pull (b.outgoingLeft ▸ hf)

theorem distinct_listed_using (matcher : Graph → Vertex → Vertex → Except String DLDS.Compression.Contraction.Plan)
    (ok : ∀ {d u v p}, matcher d u v = .ok p → ListedUses d u v p)
    {d u v p} (ne : u ≠ v) (h : DLDS.Compression.DistinctUses.distinctPlanUsing matcher d u v = .ok p) : ListedUses d u v p := by
  unfold DLDS.Compression.DistinctUses.distinctPlanUsing at h
  split at h <;> try contradiction
  rename_i ro hout
  simp only [Bind.bind,Except.bind] at h
  split at h <;> try contradiction
  rename_i q hq
  split at h <;> try contradiction
  cases h
  obtain ⟨left,_⟩ := ok hq
  refine ⟨?_,?_⟩
  · intro e he
    obtain ⟨g,hg,gs,gl⟩ := left e he
    obtain ⟨f,hf,rfl⟩ := List.mem_map.mp hg
    by_cases eq : f == ro
    · have same : f = ro := by simpa using eq
      have atLeft : f.START = u := by simpa only [eq,ite_true] using gs
      have hm : ro ∈ MixedEliminationContraction.outgoing d v := by rw [hout]; simp
      exact (ne (atLeft.symm.trans (same ▸ (by simpa using (List.mem_filter.mp hm).2 : ro.START = v)))).elim
    · exact ⟨f,hf,by simpa only [eq,ite_false] using gs,by simpa only [eq,ite_false] using gl⟩
  · have member : ro ∈ _root_.DLDS.Compression.MixedEliminationContraction.outgoing d v := by rw [hout]; simp
    obtain ⟨hm,hs⟩ := List.mem_filter.mp member
    exact ⟨ro,hm,by simpa using hs,rfl⟩

theorem distinct_listed {d u v p} (ne : u ≠ v) (h : DLDS.Compression.DistinctUses.distinctPlan d u v = .ok p) :
    ListedUses d u v p := by
  unfold DLDS.Compression.DistinctUses.distinctPlan at h
  split at h
  · cases h; exact distinct_listed_using _ (fun h => deduction_listed h) ne (by assumption)
  · exact distinct_listed_using _ (fun h => empty_listed h) ne h

private theorem deduction_attached (graph : Graph) (left right : Vertex) (plan : DLDS.Compression.Contraction.Plan)
    (boundary : ListedUses graph left right plan)
    (attached : ∀ edge ∈ graph.EDGES, edge.START ∈ graph.NODES ∧ edge.END ∈ graph.NODES)
    (leftMember : left ∈ graph.NODES) (different : left ≠ right) :
    ∀ edge ∈ (DLDS.Compression.Contraction.rewrite graph left right plan).EDGES,
      edge.START ∈ (DLDS.Compression.Contraction.rewrite graph left right plan).NODES ∧
      edge.END ∈ (DLDS.Compression.Contraction.rewrite graph left right plan).NODES := by
  have leftTargets : ∀ edge ∈ plan.leftOutgoing, edge.END ∈ graph.NODES := by
    intro edge member
    obtain ⟨old,listed,_,eq⟩ := boundary.1 edge member
    exact eq ▸ (attached old listed).2
  have rightTarget : plan.rightOutgoing.END ∈ graph.NODES := by
    obtain ⟨old,listed,_,eq⟩ := boundary.2
    exact eq ▸ (attached old listed).2
  have headTarget : (plan.leftOutgoing.headD plan.rightOutgoing).END ∈ graph.NODES := by
    cases shape : plan.leftOutgoing with
    | nil => simpa [shape] using rightTarget
    | cons first rest => simpa [shape] using leftTargets first (by simp [shape])
  intro checkedEdge member
  simp only [DLDS.Compression.Contraction.rewrite,List.mem_eraseDups,List.mem_map,List.mem_append] at member
  obtain ⟨prior,included,rfl⟩ := member
  rcases included with retained | uses
  · obtain ⟨source,target⟩ := attached prior (List.mem_filter.mp retained).1
    exact ⟨endpoint_member graph left right prior.START plan leftMember different source,
      endpoint_member graph left right prior.END plan leftMember different target⟩
  · have priorSource : prior.START = DLDS.Compression.Contraction.replacement left right := by
      split at uses
      · have equal : prior = edge (DLDS.Compression.Contraction.replacement left right)
          (plan.leftOutgoing.headD plan.rightOutgoing).END 0 [] := by simpa using uses
        subst prior; rfl
      · rcases List.mem_append.mp uses with fromLeft | fromRight
        · obtain ⟨preceding,listed,rfl⟩ := List.mem_map.mp fromLeft
          rfl
        · have equal : prior = edge (DLDS.Compression.Contraction.replacement left right) plan.rightOutgoing.END
            plan.rightColour plan.rightOutgoing.DEPENDENCY := by simpa using fromRight
          subst prior; rfl
    have priorTarget : prior.END ∈ graph.NODES := by
      split at uses
      · have equal : prior = edge (DLDS.Compression.Contraction.replacement left right)
          (plan.leftOutgoing.headD plan.rightOutgoing).END 0 [] := by simpa using uses
        subst prior; exact headTarget
      · rcases List.mem_append.mp uses with fromLeft | fromRight
        · obtain ⟨preceding,listed,rfl⟩ := List.mem_map.mp fromLeft
          exact leftTargets preceding listed
        · have equal : prior = edge (DLDS.Compression.Contraction.replacement left right) plan.rightOutgoing.END
            plan.rightColour plan.rightOutgoing.DEPENDENCY := by simpa using fromRight
          subst prior; exact rightTarget
    constructor
    · change _root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint left right (DLDS.Compression.Contraction.replacement left right) prior.START ∈ _
      rw [priorSource,endpoint_self]
      exact replacement_member graph left right plan leftMember different
    · exact endpoint_member graph left right prior.END plan leftMember different priorTarget

theorem joint_attached {s u v z} (src : SimpleFusion.Attached s.graph)
    (hu : u ∈ s.graph.NODES) (different : u ≠ v) (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA)
    (chosen : joint s u v = some z) : SimpleFusion.Attached z.graph := by
  simp only [joint,Bind.bind,Option.bind] at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error msg => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption] at chosen
    repeat' first | contradiction | split at chosen | dsimp at chosen
    all_goals cases chosen; exact Preservation.recolour_attached _ _ (Preservation.fan_attached _ _ _ _ hu different (Fan.plan_presentation _ _ _ _ hp) src)

theorem next_attached {phase s u v name z} (src : SimpleFusion.Attached s.graph)
    (hu : u ∈ s.graph.NODES) (different : u ≠ v) (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA)
    (chosen : DLDS.Compression.Ancestry.AncestrySchedule.next phase s u v = some (name,z)) : SimpleFusion.Attached z.graph := by
  cases phase with
  | mue =>
    simp only [DLDS.Compression.Ancestry.AncestrySchedule.next] at chosen
    split at chosen
    · rename_i p hp
      split at chosen
      · cases chosen; exact deduction_attached _ _ _ _ (deduction_listed hp) src hu different
      · contradiction
    · cases h : joint s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact joint_attached src hu different lev form h
  | mde =>
    obtain ⟨l,r,model⟩ := DLDS.Compression.Ancestry.Existence.next_model s u v name z chosen
    rw [model.1]
    exact Preservation.mde_attached s u v l r hu different src

theorem action_attached {phase s u v} {a : DLDS.Compression.Adaptive.Action s} (src : SimpleFusion.Attached s.graph)
    (hu : u ∈ s.graph.NODES) (different : u ≠ v) (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA)
    (chosen : DLDS.Compression.Ancestry.AncestrySchedule.action phase s u v = some a) : SimpleFusion.Attached a.next.graph := by
  unfold DLDS.Compression.Ancestry.AncestrySchedule.action at chosen
  cases h : DLDS.Compression.Ancestry.AncestrySchedule.next phase s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact next_attached src hu different lev form h
    · contradiction

theorem contraction_attached {phase s u v} {a : DLDS.Compression.Adaptive.Action s} (src : SimpleFusion.Attached s.graph)
    (hu : u ∈ s.graph.NODES) (diff : u ≠ v) (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA)
    (chosen : DLDS.Compression.GuardedContraction.action phase s u v = some a) : SimpleFusion.Attached a.next.graph := by
  cases phase with
  | mde => exact action_attached src hu diff lev form chosen
  | mue =>
    cases matched : DLDS.Compression.Contraction.plan s.graph u v with
    | error msg =>
      simp only [DLDS.Compression.GuardedContraction.action,matched] at chosen
      exact action_attached src hu diff lev form chosen
    | ok p =>
      simp only [DLDS.Compression.GuardedContraction.action,matched] at chosen
      split at chosen
      · exact action_attached src hu diff lev form chosen
      · split at chosen
        · cases chosen; exact deduction_attached _ _ _ _ (deduction_listed matched) src hu diff
        · contradiction

theorem empty_action_attached {phase s u v} {a : DLDS.Compression.Adaptive.Action s} (src : SimpleFusion.Attached s.graph)
    (hu : u ∈ s.graph.NODES) (diff : u ≠ v) (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA)
    (chosen : DLDS.Compression.EmptyRoute.action phase s u v = some a) : SimpleFusion.Attached a.next.graph := by
  cases h : DLDS.Compression.GuardedContraction.action phase s u v with
  | some b =>
    simp only [DLDS.Compression.EmptyRoute.action,h] at chosen
    cases chosen; exact contraction_attached src hu diff lev form h
  | none => cases phase with
    | mde => simp [DLDS.Compression.EmptyRoute.action,h] at chosen
    | mue =>
      cases hp : DLDS.Compression.EmptyRoute.plan s.graph u v with
      | error msg => simp [DLDS.Compression.EmptyRoute.action,h,hp] at chosen
      | ok p =>
        simp only [DLDS.Compression.EmptyRoute.action,h,hp] at chosen
        split at chosen
        · cases chosen; exact deduction_attached _ _ _ _ (empty_listed hp) src hu diff
        · contradiction



theorem selected_attached {t phase s u v} {a : Adaptive.Action s}
    (prior : SimpleFusion.Attached s.graph) (hu : u ∈ s.graph.NODES) (ne : u ≠ v)
    (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA)
    (step : selectedStep t phase s u v = .ok a) : SimpleFusion.Attached a.next.graph := by
  obtain ordinary | separate := selected_origin step
  · exact empty_action_attached prior hu ne lev form ordinary
  · obtain ⟨p,m,eq⟩ := separate_writer separate
    rw [eq]
    exact deduction_attached _ _ _ _ (distinct_listed ne m) prior hu ne

end DLDS.Compression.ContractionScan
