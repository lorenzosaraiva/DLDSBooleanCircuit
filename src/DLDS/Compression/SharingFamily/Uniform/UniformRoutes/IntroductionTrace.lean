import DLDS.Compression.SharingFamily.Uniform.Coverage.Covered
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.IntroductionTree

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
namespace DLDS.Compression.Ancestry.Uniform

theorem deduction_intro_levels (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (before : IntroLevels s) (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) : IntroLevels (deduction s u v p) := by
  have mapping := deduction_collapse s u v p matched
  apply intro_levels_transport s _ (location u v) (transportProduction (deductionGraph s.graph u v p) u v p) before mapping.nodes
    (DLDS.Compression.Fan.location_level u v (DLDS.Flow.Fusion.matched_pair _ _ _ _ matched).2.1) rfl
  rintro ⟨x,q⟩; cases q <;> rfl

theorem fan_intro_levels (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (before : IntroLevels s) (matched : DLDS.Compression.Fan.plan s u v=.ok p) : IntroLevels (DLDS.Compression.Fan.applyPlan s u v p) := by
  have pair := DLDS.Compression.Fan.plan_pair s u v p matched
  have mapping := fan_collapse s u v p (DLDS.Compression.Fan.plan_checks s u v p matched).1 pair.2 matched
  apply intro_levels_transport s _ (location u v) (DLDS.Compression.Fan.production (DLDS.Compression.Fan.graph s.graph u v p) u v p) before mapping.nodes
    (DLDS.Compression.Fan.location_level u v pair.1) rfl
  rintro ⟨x,q⟩; cases q <;> rfl

theorem recolour_intro_levels (s : State) (selected : Deduction) (before : IntroLevels s) : IntroLevels (DLDS.Compression.JointRecolour.apply s selected) := by
  apply intro_levels_transport s (DLDS.Compression.JointRecolour.apply s selected) id (DLDS.Compression.JointRecolour.production (DLDS.Compression.JointRecolour.graph s.graph selected) selected) before
    (fun x hx=>⟨x,hx,rfl⟩) (fun _=>rfl) rfl
  rintro ⟨x,q⟩; cases q <;> rfl

theorem joint_intro_levels (s : State) (u v : Vertex) (z : State)
    (before : IntroLevels s) (chosen : joint s u v=some z) : IntroLevels z := by
  unfold joint at chosen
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
        · cases chosen; exact recolour_intro_levels _ _ (fan_intro_levels s u v p before hp)
        · contradiction

theorem pending_not_intro {s u v} (before : IntroLevels s) (member : (u,v)∈pending .mue s.graph)
    (x : Vertex) (selected : x=u ∨ x=v) (q : Production) (entry : (x,q)∈s.productionList) : introRule q=false := by
  apply Bool.eq_false_iff.mpr
  intro isIntro
  have pair := pending_pair .mue s.graph u v member
  rcases selected with rfl|rfl
  · exact pair.2.2.1 (before (x,q) entry isIntro v pair.2.1 pair.2.2.2.1.symm).symm
  · exact pair.2.2.1 (before (x,q) entry isIntro u pair.1 pair.2.2.2.1)

theorem fresh_intro_shape (d : Graph) (x : Vertex) (recognized : DLDS.Compression.Contraction.freshKind d x=some .introduction) :
    x.HYPOTHESIS=false ∧ ∃e,_root_.DLDS.Compression.MixedEliminationContraction.incoming d x=[e] := by
  have flag := DLDS.Flow.First.fresh_derived_flag d x .introduction (Or.inl rfl) recognized
  refine ⟨flag,?_⟩
  unfold DLDS.Compression.Contraction.freshKind at recognized
  repeat' first | contradiction | split at recognized | dsimp at recognized
  all_goals simp_all

theorem fresh_intro_rule (d : Graph) (x : Vertex) (q : Production)
    (recognized : DLDS.Compression.Contraction.freshKind d x=some .introduction) (authorized : authorizedB d x q=true) : introRule q=true := by
  obtain ⟨flag,e,incoming⟩ := fresh_intro_shape d x recognized
  have shape : Graph.neighborhood.incoming x d=[e] := by simpa only [incoming_eq_filter,_root_.DLDS.Compression.MixedEliminationContraction.incoming] using incoming
  have auth := authorized
  simp only [authorizedB,Bool.and_eq_true] at auth
  cases q with
  | hyp ss => simpa [typedB,flag] using auth.1.1
  | intro a input ss => rfl
  | elim m n ss =>
    have typed : m.port.FORMULA=n.port.FORMULA >> x.FORMULA := by simpa [typedB] using auth.1.1
    have edges (input : Use Vertex) (member : input∈(Rule.elim m n ss).inputs) : input.edge id x=e := by
      have prior := of_decide_eq_true (List.all_eq_true.mp auth.1.2 input member)
      simpa only [shape,List.mem_singleton] using prior
    have ports : m.port=n.port := congrArg Deduction.START ((edges m (by simp [Rule.inputs])).trans (edges n (by simp [Rule.inputs])).symm)
    exact False.elim (formula_ne_implication_self _ _ ((congrArg Vertex.FORMULA ports).symm.trans typed))

theorem fresh_not_extended (d : Graph) (x : Vertex) : DLDS.Compression.Contraction.freshKind d x≠some .extended := by
  intro recognized
  unfold DLDS.Compression.Contraction.freshKind at recognized
  repeat' first | contradiction | split at recognized | dsimp at recognized

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_next_intro_levels {s u v name z} (before : IntroLevels s) (chosen : next .mue s u v=some (name,z)) : IntroLevels z := by
  simp only [next] at chosen
  split at chosen
  · rename_i p hp
    split at chosen
    · cases chosen; exact deduction_intro_levels s u v p before hp
    · contradiction
  · cases h : joint s u v with
    | none => simp [h] at chosen
    | some out =>
      simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
      rcases chosen with ⟨rfl,rfl⟩
      exact joint_intro_levels s u v out before h

theorem mue_action_intro_levels {s u v} (before : IntroLevels s) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : action .mue s u v=some a) : IntroLevels a.next := by
  unfold action at chosen
  cases h : next .mue s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact mue_next_intro_levels before h
    · contradiction

theorem mue_trace_intro_levels {s z} (trace : Trace .mue s z) (before : IntroLevels s) : IntroLevels z := by
  induction trace with
  | refl => exact before
  | @step s z u v rest a head chosen tail ih => exact ih (mue_action_intro_levels before a chosen)

theorem initial_intro_levels (k : Nat) : IntroLevels (initial k) :=
  tree_intro_levels _ (closure_intro_isolated _ _ (body_intro_isolated k))

theorem mue_matched_supported {k s} (trace : Trace .mue (initial k) s)
    (u v : Vertex) (member : (u,v)∈pending .mue s.graph) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) : DLDS.Compression.SharingActions.supported p=true := by
  have pair := pending_pair .mue s.graph u v member
  have frame := trace_frame trace (initial_frame k)
  have covered := (mue_trace_covered trace (initial_covered k).1 (initial_covered k).2).1
  have isolated := mue_trace_intro_levels trace (initial_intro_levels k)
  have boundary := DLDS.Flow.Fusion.matched_boundary _ _ _ _ matched
  have notIntro (x : Vertex) (listed : x∈s.graph.NODES) (selected : x=u ∨ x=v) :
      DLDS.Compression.Contraction.freshKind s.graph x≠some .introduction := by
    intro recognized
    obtain ⟨q,hq⟩ := covered_selected frame covered x listed
    have rule := fresh_intro_rule s.graph x q recognized hq.2
    have no := pending_not_intro isolated member x selected q hq.1
    rw [no] at rule; contradiction
  have rightIntro : p.rightKind≠.introduction := by intro eq; exact notIntro v pair.2.1 (Or.inr rfl) (eq ▸ boundary.rightKind)
  have rightExtended : p.rightKind≠.extended := by intro eq; exact fresh_not_extended _ _ (eq ▸ boundary.rightKind)
  have leftIntro : p.leftKind≠.introduction := by
    intro eq
    have before := boundary.leftKind
    cases flag : u.COLLAPSED with
    | true => simp [flag,eq] at before
    | false => exact notIntro u pair.1 (Or.inl rfl) (by simpa [flag,eq] using before)
  cases left : p.leftKind <;> cases right : p.rightKind <;> simp_all [DLDS.Compression.SharingActions.supported]

end DLDS.Compression.Ancestry.AncestrySchedule
