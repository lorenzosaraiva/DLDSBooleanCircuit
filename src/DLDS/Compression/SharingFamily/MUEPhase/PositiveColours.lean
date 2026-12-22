import DLDS.Compression.SharingFamily.Uniform.Fresh
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.IntroductionTrace

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

/-- Positive channels identify complete outgoing deductions. Zero remains
allowed to serve several consumers. -/
def PositiveUnique (d : Graph) : Prop := ∀e∈d.EDGES,∀f∈d.EDGES,
  e.START=f.START → e.COLOUR=f.COLOUR → 0<e.COLOUR → e=f

theorem fold_colour_ge (xs : List Deduction) (n : Nat) :
    n≤xs.foldl (fun n e=>max n e.COLOUR) n := by
  induction xs generalizing n with
  | nil => exact Nat.le_refl _
  | cons e xs ih => exact (Nat.le_max_left _ _).trans (ih _)

theorem next_colour_gt (xs : List Deduction) (e : Deduction) (member : e∈xs) :
    e.COLOUR<DLDS.Compression.Contraction.nextColour xs := by
  have bound : ∀n,e.COLOUR≤xs.foldl (fun n e=>max n e.COLOUR) n := by
    induction xs with
    | nil => contradiction
    | cons a xs ih =>
      intro n
      rcases List.mem_cons.mp member with rfl|tail
      · exact (Nat.le_max_right _ _).trans (fold_colour_ge xs _)
      · exact ih tail _
  unfold DLDS.Compression.Contraction.nextColour
  exact Nat.lt_succ_of_le (bound 0)

theorem collapse_positive_unique {d target u v change}
    (mapping : CollapseMap d target u v (DLDS.Compression.Contraction.replacement u v) (location u v) change)
    (before : PositiveUnique d) (attached : DLDS.Compression.SimpleFusion.Attached d)
    (numbers : (d.NODES.map Vertex.NUMBER).Nodup) (hu : u∈d.NODES)
    (selected : ∀e∈d.EDGES,∀f∈d.EDGES,(e.START=u ∨ e.START=v) → (f.START=u ∨ f.START=v) →
      (change e).COLOUR=(change f).COLOUR → 0<(change e).COLOUR → change e=change f) :
    PositiveUnique target := by
  have fresh := DLDS.Compression.ContractionAlgebra.replacement_not_prior d u v numbers hu
  intro e he f hf starts colours positive
  obtain ⟨a,ha,rfl⟩ := mapping.edges e he
  obtain ⟨b,hb,rfl⟩ := mapping.edges f hf
  rw [mapping.start,mapping.start] at starts
  by_cases chosen : location u v a.START=DLDS.Compression.Contraction.replacement u v
  · have left : a.START=u ∨ a.START=v := by
      by_contra away
      rw [DLDS.Compression.SimpleFusion.endpoint_other u v a.START (fun h=>away (Or.inl h)) (fun h=>away (Or.inr h))] at chosen
      exact fresh (chosen ▸ (attached a ha).1)
    have right : b.START=u ∨ b.START=v := by
      by_contra away
      rw [DLDS.Compression.SimpleFusion.endpoint_other u v b.START (fun h=>away (Or.inl h)) (fun h=>away (Or.inr h))] at starts
      exact fresh ((starts.symm.trans chosen) ▸ (attached b hb).1)
    exact selected a ha b hb left right colours positive
  · have other : location u v b.START≠DLDS.Compression.Contraction.replacement u v := by simpa only [←starts] using chosen
    have source : a.START=b.START := by simpa only [mapping.fixed chosen,mapping.fixed other] using starts
    have ca := (mapping.ordinary a chosen).1
    have cb := (mapping.ordinary b other).1
    exact congrArg change (before a ha b hb source (by simpa only [ca,cb] using colours)
      (by simpa only [ca] using positive))

theorem deduction_channels_distinct (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan d u v=.ok p) (e : Deduction) (member : e∈p.leftOutgoing)
    (positive : 0<p.rightColour) :
    (if p.leftKind==.extended then e.COLOUR else p.leftColour)≠p.rightColour := by
  have boundary := DLDS.Flow.Fusion.matched_boundary d u v p matched
  have channels := DLDS.Flow.First.matched_channels d u v p matched
  by_cases extended : p.leftKind=.extended
  · have flag : u.COLLAPSED=true := by
      cases h : u.COLLAPSED with
      | true => rfl
      | false =>
        have recognized : DLDS.Compression.Contraction.freshKind d u=some .extended := by simpa only [h,↓reduceIte,extended] using boundary.leftKind
        exact False.elim (fresh_not_extended d u recognized)
    have right : p.rightColour=DLDS.Compression.Contraction.nextColour p.leftOutgoing := by
      have eq := channels.2
      simp only [flag,↓reduceIte] at eq
      split at eq
      · omega
      · exact eq
    have bound := next_colour_gt p.leftOutgoing e member
    simp only [extended,beq_self_eq_true,↓reduceIte,right]
    omega
  · have flag : u.COLLAPSED=false := by
      cases h : u.COLLAPSED with
      | false => rfl
      | true => exact False.elim (extended (by simpa only [h,↓reduceIte] using boundary.leftKind))
    simp only [flag,Bool.false_eq_true,ite_false] at channels
    have right : p.leftColour<p.rightColour := by
      have eq := channels.2
      split at eq
      · omega
      · split at eq
        · have zero : p.leftColour=0 := eq_of_beq (by assumption)
          omega
        · omega
    simp only [beq_eq_false_iff_ne.mpr extended,Bool.false_eq_true,ite_false]
    omega

theorem deduction_positive_unique {k} (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (hu : u∈s.graph.NODES) (hv : v∈s.graph.NODES)
    (ports : FreshPorts s.graph) (rightFresh : v.COLLAPSED=false) (before : PositiveUnique s.graph)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) : PositiveUnique (deduction s u v p).graph := by
  have boundary := DLDS.Flow.Fusion.matched_boundary _ _ _ _ matched
  have different := (DLDS.Flow.Fusion.matched_pair _ _ _ _ matched).1
  apply collapse_positive_unique (deduction_collapse s u v p matched) before frame.incidence.attached frame.numbers hu
  intro e he f hf es fs colours positive
  by_cases common : p.edgeCase=true
  · rcases es with h|h <;> simp [transportDeduction,transportUse,common,h] at positive
  have separate : p.edgeCase=false := Bool.eq_false_iff.mpr common
  have sameLeft (a : Deduction) (ha : a∈s.graph.EDGES) (b : Deduction) (hb : b∈s.graph.EDGES)
      (aa : a.START=u) (bb : b.START=u)
      (eq : (transportDeduction u v p a).COLOUR=(transportDeduction u v p b).COLOUR)
      (pos : 0<(transportDeduction u v p a).COLOUR) : transportDeduction u v p a=transportDeduction u v p b := by
    cases flag : u.COLLAPSED with
    | false => exact congrArg _ ((ports u hu flag).2 a ha b hb aa bb)
    | true =>
      have kind : p.leftKind=.extended := by simpa only [flag,↓reduceIte] using boundary.leftKind
      have ca : (transportDeduction u v p a).COLOUR=a.COLOUR := by simp [transportDeduction,transportUse,aa,separate,kind]
      have cb : (transportDeduction u v p b).COLOUR=b.COLOUR := by simp [transportDeduction,transportUse,bb,separate,kind]
      exact congrArg _ (before a ha b hb (aa.trans bb.symm) (by simpa only [ca,cb] using eq) (by simpa only [ca] using pos))
  have crossDifferent (a : Deduction) (ha : a∈s.graph.EDGES) (b : Deduction) (hb : b∈s.graph.EDGES)
      (aa : a.START=u) (bb : b.START=v)
      (eq : (transportDeduction u v p a).COLOUR=(transportDeduction u v p b).COLOUR)
      (pos : 0<(transportDeduction u v p b).COLOUR) : False := by
    have left : a∈p.leftOutgoing := by rw [boundary.outgoingLeft]; exact List.mem_filter.mpr ⟨ha,by simp [aa]⟩
    have right : (transportDeduction u v p b).COLOUR=p.rightColour := by simp [transportDeduction,transportUse,bb,different.symm,separate]
    have colour : (transportDeduction u v p a).COLOUR=(if p.leftKind==.extended then a.COLOUR else p.leftColour) := by
      simp [transportDeduction,transportUse,aa,separate]
    exact deduction_channels_distinct s.graph u v p matched a left (right ▸ pos) (colour.symm.trans (eq.trans right))
  rcases es with eu|ev <;> rcases fs with fu|fv
  · exact sameLeft e he f hf eu fu colours positive
  · exact False.elim (crossDifferent e he f hf eu fv colours (colours ▸ positive))
  · exact False.elim (crossDifferent f hf e he fu ev colours.symm positive)
  · exact congrArg _ ((ports v hv rightFresh).2 e he f hf ev fv)

theorem fan_positive_unique {k} (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (hu : u∈s.graph.NODES) (before : PositiveUnique s.graph)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) : PositiveUnique (DLDS.Compression.Fan.applyPlan s u v p).graph := by
  have pair := DLDS.Compression.Fan.plan_pair s u v p matched
  have different := (DLDS.Compression.Fan.plan_checks s u v p matched).1
  have presentation := DLDS.Compression.Fan.plan_presentation s u v p matched
  have rightEdge : p.freshUse∈s.graph.EDGES ∧ p.freshUse.START=v := by
    apply (DLDS.Compression.Fan.outgoing_member _ _ _).mp
    rw [presentation.fresh]; simp
  have right (e : Deduction) (he : e∈s.graph.EDGES) (source : e.START=v) : e=p.freshUse := by
    have member := (DLDS.Compression.Fan.outgoing_member _ _ _).mpr ⟨he,source⟩
    simpa only [presentation.fresh,List.mem_singleton] using member
  have left (e : Deduction) (source : e.START=u) : e≠p.freshUse := by
    intro eq; exact different (source.symm.trans ((congrArg Deduction.START eq).trans rightEdge.2))
  apply collapse_positive_unique (fan_collapse s u v p different pair.2 matched) before frame.incidence.attached frame.numbers hu
  intro e he f hf es fs colours positive
  have sameLeft (a : Deduction) (ha : a∈s.graph.EDGES) (b : Deduction) (hb : b∈s.graph.EDGES)
      (aa : a.START=u) (bb : b.START=u)
      (eq : (DLDS.Compression.SharingFamily.Preservation.fanEdge u v p a).COLOUR=(DLDS.Compression.SharingFamily.Preservation.fanEdge u v p b).COLOUR)
      (pos : 0<(DLDS.Compression.SharingFamily.Preservation.fanEdge u v p a).COLOUR) : DLDS.Compression.SharingFamily.Preservation.fanEdge u v p a=DLDS.Compression.SharingFamily.Preservation.fanEdge u v p b := by
    have ca : (DLDS.Compression.SharingFamily.Preservation.fanEdge u v p a).COLOUR=a.COLOUR := by simp [DLDS.Compression.SharingFamily.Preservation.fanEdge,left a aa,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction]
    have cb : (DLDS.Compression.SharingFamily.Preservation.fanEdge u v p b).COLOUR=b.COLOUR := by simp [DLDS.Compression.SharingFamily.Preservation.fanEdge,left b bb,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction]
    exact congrArg _ (before a ha b hb (aa.trans bb.symm) (by simpa only [ca,cb] using eq) (by simpa only [ca] using pos))
  have crossSame (a : Deduction) (ha : a∈s.graph.EDGES) (aa : a.START=u)
      (eq : (DLDS.Compression.SharingFamily.Preservation.fanEdge u v p a).COLOUR=(DLDS.Compression.SharingFamily.Preservation.fanEdge u v p p.freshUse).COLOUR)
      (pos : 0<(DLDS.Compression.SharingFamily.Preservation.fanEdge u v p a).COLOUR) :
      DLDS.Compression.SharingFamily.Preservation.fanEdge u v p a=DLDS.Compression.SharingFamily.Preservation.fanEdge u v p p.freshUse := by
    have ca : (DLDS.Compression.SharingFamily.Preservation.fanEdge u v p a).COLOUR=a.COLOUR := by simp [DLDS.Compression.SharingFamily.Preservation.fanEdge,left a aa,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction]
    have cb : (DLDS.Compression.SharingFamily.Preservation.fanEdge u v p p.freshUse).COLOUR=p.channel := by simp [DLDS.Compression.SharingFamily.Preservation.fanEdge]
    have prior : a∈p.priorUses := by rw [presentation.prior]; exact (DLDS.Compression.Fan.outgoing_member _ _ _).mpr ⟨ha,aa⟩
    cases common : p.common with
    | nil =>
      have channel : p.channel=DLDS.Compression.Contraction.nextColour p.priorUses := by simpa [common] using presentation.channel
      have bound := next_colour_gt p.priorUses a prior
      rw [ca,cb,channel] at eq
      omega
    | cons first rest =>
      have member : first∈p.priorUses.filter (fun e=>e.END==p.freshUse.END) := by
        rw [←presentation.groups,common]; simp
      have edge := (DLDS.Compression.Fan.outgoing_member _ _ _).mp (presentation.prior ▸ (List.mem_filter.mp member).1)
      have finish : first.END=p.freshUse.END := eq_of_beq (List.mem_filter.mp member).2
      have channel : p.channel=first.COLOUR := by simpa [common] using presentation.channel
      have label : p.label=first.DEPENDENCY := by simpa [common] using presentation.label
      have equal : a=first := before a ha first edge.1 (aa.trans edge.2.symm)
        (by simpa only [ca,cb,channel] using eq) (by simpa only [ca] using pos)
      subst a
      simp [DLDS.Compression.SharingFamily.Preservation.fanEdge,left first aa,channel,label,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,
        aa,rightEdge.2,finish,location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint]
  rcases es with eu|ev <;> rcases fs with fu|fv
  · exact sameLeft e he f hf eu fu colours positive
  · have eq := right f hf fv
    subst f
    exact crossSame e he eu colours positive
  · have eq := right e he ev
    subst e
    exact (crossSame f hf fu colours.symm (colours ▸ positive)).symm
  · exact congrArg _ ((right e he ev).trans (right f hf fv).symm)

theorem recolour_positive_unique (s : State) (selected : Deduction) (before : PositiveUnique s.graph) :
    PositiveUnique (DLDS.Compression.JointRecolour.apply s selected).graph := by
  intro e he f hf starts colours positive
  obtain ⟨a,ha,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp he)
  obtain ⟨b,hb,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp hf)
  have na : a≠selected := by intro eq; simp [DLDS.Compression.JointRecolour.edgeMap,eq] at positive
  have nb : b≠selected := by
    intro eq
    have zero : (DLDS.Compression.JointRecolour.edgeMap selected b).COLOUR=0 := by simp [DLDS.Compression.JointRecolour.edgeMap,eq]
    rw [zero] at colours
    omega
  simpa only [DLDS.Compression.JointRecolour.edgeMap,beq_eq_false_iff_ne.mpr na,beq_eq_false_iff_ne.mpr nb,
    Bool.false_eq_true,ite_false] using before a ha b hb (by simpa [DLDS.Compression.JointRecolour.edgeMap,na,nb] using starts)
      (by simpa [DLDS.Compression.JointRecolour.edgeMap,na,nb] using colours) (by simpa [DLDS.Compression.JointRecolour.edgeMap,na] using positive)

end DLDS.Compression.Ancestry.Uniform
