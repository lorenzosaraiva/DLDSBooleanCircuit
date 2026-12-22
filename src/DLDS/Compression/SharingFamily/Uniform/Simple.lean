import DLDS.Compression.SharingFamily.Uniform.Coverage.SourceMaps
import DLDS.Compression.SharingFamily.Uniform.Frame

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open DLDS.Compression.SimpleFusion (Simple Attached)
namespace DLDS.Compression.Ancestry.Uniform

theorem collapse_simple {d target u v change}
    (mapping : CollapseMap d target u v (DLDS.Compression.Contraction.replacement u v) (location u v) change)
    (simple : Simple d) (attached : Attached d) (levels : _root_.DLDS.Flow.UnitLevels d)
    (numbers : (d.NODES.map Vertex.NUMBER).Nodup) (hu : u∈d.NODES) (sameLevel : u.LEVEL=v.LEVEL)
    (nofork : ∀e∈d.EDGES,∀f∈d.EDGES,e.START=f.START → e.END=u → f.END=v → False)
    (outputs : ∀e∈d.EDGES,∀f∈d.EDGES,e.START=u → f.START=v → e.END=f.END → change e=change f) :
    Simple target := by
  have fresh := DLDS.Compression.ContractionAlgebra.replacement_not_prior d u v numbers hu
  have endpoint (e : Deduction) (he : e∈d.EDGES) (selected : e.START=u ∨ e.START=v) : location u v e.END=e.END := by
    have lev := levels e he
    have source : e.START.LEVEL=u.LEVEL := by rcases selected with left|right <;> simp_all
    apply DLDS.Compression.SimpleFusion.endpoint_other
    · intro eq; rw [eq] at lev; omega
    · intro eq; rw [eq] at lev; omega
  intro e he f hf starts ends
  obtain ⟨a,ha,rfl⟩ := mapping.edges e he
  obtain ⟨b,hb,rfl⟩ := mapping.edges f hf
  rw [mapping.start,mapping.start] at starts
  rw [mapping.finish,mapping.finish] at ends
  by_cases sa : a.START=u ∨ a.START=v
  · have first : location u v a.START=DLDS.Compression.Contraction.replacement u v := by rcases sa with h|h <;> simp [h,location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint]
    have sb : b.START=u ∨ b.START=v := by
      by_contra no
      have fixed := DLDS.Compression.SimpleFusion.endpoint_other u v b.START (fun h=>no (Or.inl h)) (fun h=>no (Or.inr h))
      rw [first,fixed] at starts
      exact fresh (starts.symm ▸ (attached b hb).1)
    rw [endpoint a ha sa,endpoint b hb sb] at ends
    rcases sa with au|av <;> rcases sb with bu|bv
    · exact congrArg change (simple a ha b hb (au.trans bu.symm) ends)
    · exact outputs a ha b hb au bv ends
    · exact (outputs b hb a ha bu av ends.symm).symm
    · exact congrArg change (simple a ha b hb (av.trans bv.symm) ends)
  · have sb : ¬(b.START=u ∨ b.START=v) := by
      intro selected
      have second : location u v b.START=DLDS.Compression.Contraction.replacement u v := by rcases selected with h|h <;> simp [h,location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint]
      have fixed := DLDS.Compression.SimpleFusion.endpoint_other u v a.START (fun h=>sa (Or.inl h)) (fun h=>sa (Or.inr h))
      rw [fixed,second] at starts
      exact fresh (starts ▸ (attached a ha).1)
    exact congrArg change (DLDS.Compression.SimpleFusion.retained_injective d u v fresh attached simple nofork a b ha hb
      (fun h=>sa (Or.inl h)) (fun h=>sa (Or.inr h)) (fun h=>sb (Or.inl h)) (fun h=>sb (Or.inr h)) starts ends)

set_option maxHeartbeats 500000 in
theorem deduction_separation (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan d u v=.ok p) :
    p.edgeCase=true ∨ p.leftOutgoing.all (fun e=>e.END !=p.rightOutgoing.END)=true := by
  by_contra missing
  have common : p.edgeCase=false := Bool.eq_false_iff.mpr (fun h=>missing (Or.inl h))
  have separate : p.leftOutgoing.all (fun e=>e.END !=p.rightOutgoing.END)=false := Bool.eq_false_iff.mpr (fun h=>missing (Or.inr h))
  have boundary := DLDS.Flow.Fusion.matched_boundary d u v p matched
  have rawCommon : (_root_.DLDS.Compression.MixedEliminationContraction.outgoing d u).all (fun e=>e.END==p.rightOutgoing.END)=false := by
    rw [←boundary.outgoingLeft,←boundary.edgeCase]; exact common
  have rawSeparate : (_root_.DLDS.Compression.MixedEliminationContraction.outgoing d u).all (fun e=>e.END !=p.rightOutgoing.END)=false := by
    rw [←boundary.outgoingLeft]; exact separate
  have pair := DLDS.Flow.Fusion.matched_pair d u v p matched
  have guard : (u !=v && u.LEVEL==v.LEVEL && 0<u.LEVEL && u.FORMULA==v.FORMULA)=true := by
    simpa only [Bool.and_eq_true,bne_iff_ne,beq_iff_eq,decide_eq_true_eq,and_assoc] using pair
  cases collapsed : u.COLLAPSED <;>
    simp only [DLDS.Compression.Contraction.plan,guard,Bool.not_true,Bool.false_eq_true,
      if_false,if_true,Bool.not_false,collapsed,boundary.rightKind,boundary.outgoingRight,
      rawCommon,rawSeparate,Bool.true_and,Bind.bind,Except.bind,Pure.pure,Except.pure] at matched
  all_goals repeat' first | contradiction | split at matched | dsimp at matched

theorem deduction_simple {k} (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (hu : u∈s.graph.NODES) (simple : Simple s.graph)
    (nofork : ∀e∈s.graph.EDGES,∀f∈s.graph.EDGES,e.START=f.START → e.END=u → f.END=v → False)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) : Simple (deduction s u v p).graph := by
  have boundary := DLDS.Flow.Fusion.matched_boundary _ _ _ _ matched
  apply collapse_simple (deduction_collapse s u v p matched) simple frame.incidence.attached frame.levels frame.numbers hu boundary.sameLevel nofork
  intro e he f hf source target ends
  rcases deduction_separation s.graph u v p matched with common|separate
  · exact DLDS.Compression.Fusion.common_deductions_identified u v p common e f source target ends
  · have left : e∈p.leftOutgoing := by rw [boundary.outgoingLeft]; exact List.mem_filter.mpr ⟨he,by simp [source]⟩
    have right : f=p.rightOutgoing := by
      have member : f∈_root_.DLDS.Compression.MixedEliminationContraction.outgoing s.graph v := List.mem_filter.mpr ⟨hf,by simp [target]⟩
      simpa only [boundary.outgoingRight,List.mem_singleton] using member
    have distinct := List.all_eq_true.mp separate e left
    simp [ends,right] at distinct

theorem fan_simple {k} (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (hu : u∈s.graph.NODES) (simple : Simple s.graph)
    (nofork : ∀e∈s.graph.EDGES,∀f∈s.graph.EDGES,e.START=f.START → e.END=u → f.END=v → False)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) : Simple (DLDS.Compression.Fan.applyPlan s u v p).graph := by
  have pair := DLDS.Compression.Fan.plan_pair s u v p matched
  have different := (DLDS.Compression.Fan.plan_checks s u v p matched).1
  have boundary := DLDS.Compression.Fan.plan_presentation s u v p matched
  apply collapse_simple (fan_collapse s u v p different pair.2 matched) simple frame.incidence.attached frame.levels frame.numbers hu pair.1 nofork
  intro e he f hf source target ends
  have prior : e∈p.priorUses := by rw [boundary.prior]; exact (DLDS.Compression.Fan.outgoing_member _ _ _).mpr ⟨he,source⟩
  have right : f=p.freshUse := by
    have member := (DLDS.Compression.Fan.outgoing_member _ _ _).mpr ⟨hf,target⟩
    simpa only [boundary.fresh,List.mem_singleton] using member
  subst f
  have ne : e≠p.freshUse := by intro eq; rw [eq,target] at source; exact different source.symm
  have member : e∈p.common := by rw [boundary.groups]; exact List.mem_filter.mpr ⟨prior,by simp [ends]⟩
  cases hc : p.common with
  | nil => simp [hc] at member
  | cons common rest =>
    have group : common∈p.common := by rw [hc]; simp
    have commonPrior : common∈p.priorUses := (List.mem_filter.mp (boundary.groups ▸ group)).1
    have commonEdge := (DLDS.Compression.Fan.outgoing_member _ _ _).mp (boundary.prior ▸ commonPrior)
    have group' : common∈p.priorUses.filter (fun e=>e.END==p.freshUse.END) := boundary.groups ▸ group
    have checked := List.mem_filter.mp group'
    have commonEnd : common.END=p.freshUse.END := eq_of_beq checked.2
    have eq : common=e := simple common commonEdge.1 e he (commonEdge.2.trans source.symm) (commonEnd.trans ends.symm)
    have channel : p.channel=e.COLOUR := by simpa [hc,eq] using boundary.channel
    have label : p.label=e.DEPENDENCY := by simpa [hc,eq] using boundary.label
    simp [DLDS.Compression.SharingFamily.Preservation.fanEdge,ne,source,target,ends,channel,label,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint]

theorem recolour_simple (s : State) (selected : Deduction) (simple : Simple s.graph) :
    Simple (DLDS.Compression.JointRecolour.apply s selected).graph := by
  intro e he f hf starts ends
  obtain ⟨a,ha,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp he)
  obtain ⟨b,hb,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp hf)
  have start (e : Deduction) : (DLDS.Compression.JointRecolour.edgeMap selected e).START=e.START := by unfold DLDS.Compression.JointRecolour.edgeMap; split <;> rfl
  have finish (e : Deduction) : (DLDS.Compression.JointRecolour.edgeMap selected e).END=e.END := by unfold DLDS.Compression.JointRecolour.edgeMap; split <;> rfl
  exact congrArg (DLDS.Compression.JointRecolour.edgeMap selected) (simple a ha b hb (by simpa only [start] using starts) (by simpa only [finish] using ends))

theorem joint_simple {k} (s : State) (u v : Vertex) (z : State)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (hu : u∈s.graph.NODES) (simple : Simple s.graph)
    (nofork : ∀e∈s.graph.EDGES,∀f∈s.graph.EDGES,e.START=f.START → e.END=u → f.END=v → False)
    (chosen : DLDS.Compression.SharingFamily.joint s u v=some z) : Simple z.graph := by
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
        · cases chosen; exact recolour_simple _ _ (fan_simple s u v p frame hu simple nofork hp)
        · contradiction

end DLDS.Compression.Ancestry.Uniform
