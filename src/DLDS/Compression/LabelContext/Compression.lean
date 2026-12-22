import DLDS.Compression.LabelContext.Origin

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow.GridCertificateSoundness DLDS.Flow.ProductionFlow DLDS.Compression.HorizontalCompressionInput
open DLDS.Compression.Ancestry.Uniform
namespace DLDS.Size.LabelContext

theorem fan_supported {t s u v p} (src : Supported t s.graph)
    (different : u ≠ v) (lev : u.LEVEL = v.LEVEL) (form : u.FORMULA = v.FORMULA)
    (matched : DLDS.Compression.Fan.plan s u v = .ok p) : Supported t (DLDS.Compression.Fan.applyPlan s u v p).graph := by
  have frame := DLDS.Compression.Fan.plan_presentation s u v p matched
  have fresh : p.freshUse ∈ DLDS.Compression.MixedEliminationContraction.outgoing s.graph v := by rw [frame.fresh]; simp
  obtain ⟨inGraph,atV⟩ := (DLDS.Compression.Fan.outgoing_member _ _ _).mp fresh
  have lab : Origin t v.LEVEL v.FORMULA p.label := by
    rw [frame.label]
    cases h : p.common with
    | nil => simpa only [← atV] using src p.freshUse inGraph
    | cons e rest =>
      have hm : e ∈ p.priorUses := (List.mem_filter.mp (frame.groups ▸ (show e ∈ p.common by rw [h]; simp))).1
      rw [frame.prior] at hm
      obtain ⟨mem,atU⟩ := (DLDS.Compression.Fan.outgoing_member _ _ _).mp hm
      simpa only [atU,lev,form] using src e mem
  intro e he
  have collapse := fan_collapse s u v p different form matched
  obtain ⟨f,hf,rfl⟩ := collapse.edges e he
  rw [collapse.start,DLDS.Compression.Fan.location_level _ _ lev,DLDS.Compression.Fusion.location_formula _ _ form]
  by_cases eq : f = p.freshUse
  · subst f; simpa [DLDS.Compression.SharingFamily.Preservation.fanEdge,atV] using lab
  · simpa [DLDS.Compression.SharingFamily.Preservation.fanEdge,eq,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction] using src f hf

theorem recolour_supported {t s} (src : Supported t s.graph) (selected : Deduction) :
    Supported t (DLDS.Compression.JointRecolour.apply s selected).graph := by
  intro e he
  obtain ⟨prior,m,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp he)
  by_cases eq : prior = selected
  · subst prior; exact Or.inl (by simp [DLDS.Compression.JointRecolour.edgeMap])
  · simpa [DLDS.Compression.JointRecolour.edgeMap,eq] using src prior m

theorem joint_supported {t s u v z} (src : Supported t s.graph)
    (different : u ≠ v) (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA)
    (chosen : joint s u v = some z) : Supported t z.graph := by
  simp only [joint,Bind.bind,Option.bind] at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error msg => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption] at chosen
    repeat' first | contradiction | split at chosen | dsimp at chosen
    all_goals cases chosen; exact recolour_supported (fan_supported src different lev form hp) _

theorem next_supported {t phase s u v name z} (src : Supported t s.graph)
    (different : u ≠ v) (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA)
    (chosen : DLDS.Compression.Ancestry.AncestrySchedule.next phase s u v = some (name,z)) : Supported t z.graph := by
  cases phase with
  | mue =>
    simp only [DLDS.Compression.Ancestry.AncestrySchedule.next] at chosen
    split at chosen
    · rename_i p hp
      split at chosen
      · cases chosen; exact deduction_supported src lev form (deduction_prepared hp)
      · contradiction
    · cases h : joint s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact joint_supported src different lev form h
  | mde =>
    obtain ⟨l,r,model⟩ := DLDS.Compression.Ancestry.Existence.next_model s u v name z chosen
    rw [model.1]
    intro e he
    have col := mde_collapse s u v l r form
    obtain ⟨prior,ho,rfl⟩ := col.edges e he
    rw [col.start,col.formula,col.point]
    change Origin t (if prior.START = u ∨ prior.START = v then DLDS.Compression.MixedEliminationContraction.replacement u v else prior.START).LEVEL prior.START.FORMULA prior.DEPENDENCY
    split
    · rename_i eq; rcases eq with eq | eq <;> simpa [eq,← lev,DLDS.Compression.MixedEliminationContraction.replacement] using src prior ho
    · exact src prior ho

theorem action_supported {t phase s u v} {a : DLDS.Compression.Adaptive.Action s} (src : Supported t s.graph)
    (different : u ≠ v) (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA)
    (chosen : DLDS.Compression.Ancestry.AncestrySchedule.action phase s u v = some a) : Supported t a.next.graph := by
  unfold DLDS.Compression.Ancestry.AncestrySchedule.action at chosen
  cases h : DLDS.Compression.Ancestry.AncestrySchedule.next phase s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact next_supported src different lev form h
    · contradiction

theorem contraction_supported {t phase s u v} {a : DLDS.Compression.Adaptive.Action s} (src : Supported t s.graph)
    (diff : u ≠ v) (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA)
    (chosen : DLDS.Compression.GuardedContraction.action phase s u v = some a) : Supported t a.next.graph := by
  cases phase with
  | mde => exact action_supported src diff lev form chosen
  | mue =>
    cases matched : DLDS.Compression.Contraction.plan s.graph u v with
    | error msg =>
      simp only [DLDS.Compression.GuardedContraction.action,matched] at chosen
      exact action_supported src diff lev form chosen
    | ok p =>
      simp only [DLDS.Compression.GuardedContraction.action,matched] at chosen
      split at chosen
      · exact action_supported src diff lev form chosen
      · split at chosen
        · cases chosen; exact deduction_supported src lev form (deduction_prepared matched)
        · contradiction

theorem empty_action_supported {t phase s u v} {a : DLDS.Compression.Adaptive.Action s} (src : Supported t s.graph)
    (diff : u ≠ v) (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA)
    (chosen : DLDS.Compression.EmptyRoute.action phase s u v = some a) : Supported t a.next.graph := by
  cases h : DLDS.Compression.GuardedContraction.action phase s u v with
  | some b =>
    simp only [DLDS.Compression.EmptyRoute.action,h] at chosen
    cases chosen; exact contraction_supported src diff lev form h
  | none => cases phase with
    | mde => simp [DLDS.Compression.EmptyRoute.action,h] at chosen
    | mue =>
      cases hp : DLDS.Compression.EmptyRoute.plan s.graph u v with
      | error msg => simp [DLDS.Compression.EmptyRoute.action,h,hp] at chosen
      | ok p =>
        simp only [DLDS.Compression.EmptyRoute.action,h,hp] at chosen
        split at chosen
        · cases chosen; exact deduction_supported src lev form (empty_prepared hp)
        · contradiction


end DLDS.Size.LabelContext
