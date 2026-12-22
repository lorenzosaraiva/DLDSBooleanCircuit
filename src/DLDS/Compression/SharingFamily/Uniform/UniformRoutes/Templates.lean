import DLDS.Compression.SharingFamily.Uniform.Frontier

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Compression.Ancestry.Uniform

def FreshTemplates (d : Graph) : Prop := ∀x∈d.NODES,x.COLLAPSED=false →
  RuleShapeOK x d ∧ (x.HYPOTHESIS=true → Graph.neighborhood.incoming x d=[])

theorem perm_two {α : Type} {xs : List α} {a b : α} (p : xs.Perm [a,b]) : xs=[a,b] ∨ xs=[b,a] := by
  cases xs with
  | nil => have h:=p.length_eq; simp at h
  | cons x rest =>
    have member : x=a ∨ x=b := by simpa using p.subset (show x∈x::rest from by simp)
    rcases member with left|right
    · subst x; exact Or.inl (by rw [List.perm_singleton.mp (List.Perm.cons_inv p)])
    · subst x
      have swap := p.trans (List.Perm.swap a b []).symm
      exact Or.inr (by rw [List.perm_singleton.mp (List.Perm.cons_inv swap)])

theorem CollapseMap.incoming_perm {d target u v fresh f change}
    (m : CollapseMap d target u v fresh f change) {x} (different : f x≠fresh)
    (shape : RuleShapeOK x d) (derived : x.HYPOTHESIS=false)
    (priorNodup : d.EDGES.Nodup) (updatedNodup : target.EDGES.Nodup) :
    (Graph.neighborhood.incoming (f x) target).Perm ((Graph.neighborhood.incoming x d).map change) := by
  have priorUnique : (Graph.neighborhood.incoming x d).Nodup := by rw [incoming_eq_filter]; exact priorNodup.filter _
  have mappedUnique : ((Graph.neighborhood.incoming x d).map change).Nodup := priorUnique.map_on (by
    intro e he g hg eq
    apply DLDS.Compression.AuthorizedOriginalSeparation.equal_formula_incoming d x shape derived e g he hg
    have form := congrArg (fun a : Deduction=>a.START.FORMULA) eq
    simpa only [m.start,m.formula] using form)
  have targetUnique : (Graph.neighborhood.incoming (f x) target).Nodup := by rw [incoming_eq_filter]; exact updatedNodup.filter _
  apply (List.perm_ext_iff_of_nodup targetUnique mappedUnique).mpr
  intro e
  constructor
  · intro he
    obtain ⟨prior,ho,rfl⟩ := m.edges e (mem_incoming_mem_edges _ _ he)
    have ending : f prior.END=f x := by simpa only [m.finish] using mem_incoming_end_eq _ _ he
    have endEq := (m.fixed (by simpa [ending] using different)).symm.trans (ending.trans (m.fixed different))
    exact List.mem_map.mpr ⟨prior,mem_incoming_of_mem_edges_end_eq _ _ ho endEq,rfl⟩
  · intro he
    obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp he
    exact mem_incoming_of_mem_edges_end_eq _ _ (m.member prior (mem_incoming_mem_edges _ _ ho))
      (by rw [m.finish,mem_incoming_end_eq _ _ ho])

theorem CollapseMap.fresh_templates {d target u v fresh f change}
    (m : CollapseMap d target u v fresh f change) (before : FreshTemplates d)
    (priorNodup : d.EDGES.Nodup) (updatedNodup : target.EDGES.Nodup) : FreshTemplates target := by
  intro x hx flag
  have ne : x≠fresh := by intro eq; rw [eq,m.collapsed] at flag; contradiction
  obtain ⟨prior,ho,eq⟩ := m.nodes x hx
  have fixed : prior=x := (m.fixed (by simpa [eq] using ne)).symm.trans eq
  subst prior
  have original := before x ho flag
  by_cases hyp : x.HYPOTHESIS=true
  · have priorPure : pureHyp d x=true := pure_of_empty hyp (by simpa only [incoming_eq_filter,DLDS.Compression.MixedEliminationContraction.incoming] using original.2 hyp)
    have updatedPure := m.pure_forward priorPure (by simpa [eq] using ne)
    have empty : Graph.neighborhood.incoming x target=[] := by simpa only [eq,incoming_eq_filter,DLDS.Compression.MixedEliminationContraction.incoming] using (pure_empty updatedPure).2
    exact ⟨by simp [RuleShapeOK,ruleShapeOKB,classifyRule?,hyp],fun _=>empty⟩
  · have derived : x.HYPOTHESIS=false := by cases h:x.HYPOTHESIS <;> simp_all
    have perm := m.incoming_perm (x:=x) (by simpa [eq] using ne) original.1 derived priorNodup updatedNodup
    rw [eq] at perm
    refine ⟨?_,fun h=>False.elim (hyp h)⟩
    cases classified : classifyRule? x d with
    | none => simp [RuleShapeOK,ruleShapeOKB,classified] at original
    | some q => cases q with
      | hypothesis => exact False.elim (hyp (DLDS.Compression.AuthorizedOriginalSeparation.classified_hypothesis d x classified))
      | intro input =>
        have inv := classifyRule?_intro_inversion classified
        rw [inv.2.1,List.map_cons,List.map_nil] at perm
        have incoming := List.perm_singleton.mp perm
        have formula : consequent? x.FORMULA=some (change input).START.FORMULA := by simpa only [m.start,m.formula] using inv.2.2
        simp [RuleShapeOK,ruleShapeOKB,classifyRule?,derived,incoming,formula]
      | elim major minor =>
        have inv := classifyRule?_elim_inversion classified
        have formula : (change major).START.FORMULA=Formula.implication (change minor).START.FORMULA x.FORMULA := by
          simpa only [m.start,m.formula] using classifyRule?_elim_major_formula_eq_minor classified
        have pair : (Graph.neighborhood.incoming x target).Perm [change major,change minor] := by
          rcases inv.2 with first|second
          · simpa only [first,List.map_cons,List.map_nil] using perm
          · exact (show (Graph.neighborhood.incoming x target).Perm [change minor,change major] from by simpa only [second,List.map_cons,List.map_nil] using perm).trans (List.Perm.swap _ _ [])
        rcases perm_two pair with incoming|incoming <;>
          simp [RuleShapeOK,ruleShapeOKB,classifyRule?,derived,incoming,formula]
        split <;> rfl

theorem fresh_kind_of_template (d : Graph) (x : Vertex) (fresh : x.COLLAPSED=false)
    (shape : RuleShapeOK x d) (hypEmpty : x.HYPOTHESIS=true → Graph.neighborhood.incoming x d=[])
    (ordinary : (_root_.DLDS.Compression.MixedEliminationContraction.incoming d x).all DLDS.Compression.Contraction.ordinary=true) :
    ∃ kind,DLDS.Compression.Contraction.freshKind d x=some kind := by
  by_cases hyp : x.HYPOTHESIS=true
  · exact ⟨.hypothesis,by simp [DLDS.Compression.Contraction.freshKind,fresh,ordinary,show _root_.DLDS.Compression.MixedEliminationContraction.incoming d x=[] from by simpa only [incoming_eq_filter,_root_.DLDS.Compression.MixedEliminationContraction.incoming] using hypEmpty hyp,hyp]⟩
  have derived : x.HYPOTHESIS=false := by cases h:x.HYPOTHESIS <;> simp_all
  cases classified : classifyRule? x d with
  | none => simp [RuleShapeOK,ruleShapeOKB,classified] at shape
  | some q => cases q with
    | hypothesis => exact False.elim (hyp (DLDS.Compression.AuthorizedOriginalSeparation.classified_hypothesis d x classified))
    | intro input =>
      have inv := classifyRule?_intro_inversion classified
      have incoming : _root_.DLDS.Compression.MixedEliminationContraction.incoming d x=[input] := by simpa only [incoming_eq_filter,_root_.DLDS.Compression.MixedEliminationContraction.incoming] using inv.2.1
      obtain ⟨a,b,formula⟩ := classifyRule?_intro_formula_implication classified
      have equal : b=input.START.FORMULA := by simpa [formula,consequent?] using inv.2.2
      have inputOrdinary := List.all_eq_true.mp ordinary input (by rw [incoming]; simp)
      exact ⟨.introduction,by simp [DLDS.Compression.Contraction.freshKind,fresh,ordinary,incoming,derived,formula,equal,inputOrdinary]⟩
    | elim major minor =>
      have inv := classifyRule?_elim_inversion classified
      have formula := classifyRule?_elim_major_formula_eq_minor classified
      rcases inv.2 with incoming|incoming
      · have inc : _root_.DLDS.Compression.MixedEliminationContraction.incoming d x=[major,minor] := by simpa only [incoming_eq_filter,_root_.DLDS.Compression.MixedEliminationContraction.incoming] using incoming
        exact ⟨.elimination,by simpa [DLDS.Compression.Contraction.freshKind,fresh,inc,derived,formula] using ordinary⟩
      · have inc : _root_.DLDS.Compression.MixedEliminationContraction.incoming d x=[minor,major] := by simpa only [incoming_eq_filter,_root_.DLDS.Compression.MixedEliminationContraction.incoming] using incoming
        exact ⟨.elimination,by simpa [DLDS.Compression.Contraction.freshKind,fresh,inc,derived,formula] using ordinary⟩

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_next_templates {s u v rest name z} (before : FreshTemplates s.graph) (nodup : s.graph.EDGES.Nodup)
    (head : pending .mue s.graph=(u,v)::rest) (chosen : next .mue s u v=some (name,z)) : FreshTemplates z.graph := by
  have pair := pending_pair .mue s.graph u v (by rw [head]; simp)
  obtain ⟨change,mapping⟩ := mue_next_map pair.2.2.1 pair.2.2.2.2 chosen
  exact mapping.fresh_templates before nodup (next_lists .mue s u v name z chosen).2

theorem mue_action_templates {s u v rest} (before : FreshTemplates s.graph) (nodup : s.graph.EDGES.Nodup)
    (head : pending .mue s.graph=(u,v)::rest) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : action .mue s u v=some a) : FreshTemplates a.next.graph ∧ a.next.graph.EDGES.Nodup := by
  unfold action at chosen
  cases h : next .mue s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact ⟨mue_next_templates before nodup head h,(next_lists .mue s u v name z h).2⟩
    · contradiction

theorem mue_trace_templates {s z} (trace : Trace .mue s z) (before : FreshTemplates s.graph) (nodup : s.graph.EDGES.Nodup) : FreshTemplates z.graph := by
  induction trace with
  | refl => exact before
  | @step s z u v rest a head chosen tail ih =>
    have child := mue_action_templates before nodup head a chosen
    exact ih child.1 child.2

theorem initial_templates (k : Nat) : FreshTemplates (initial k).graph := by
  intro x hx fresh
  exact ⟨DLDS.Compression.AuthorizedOriginalSeparation.tree_rule _ (DLDS.Size.SharingFamily.closed_formed k) x hx,
    ndTreeToGraph_hypothesesHaveNoIncoming (DLDS.Size.SharingFamily.tree k) x hx⟩

theorem mue_fresh_kind {k s} (trace : Trace .mue (initial k) s)
    (u v : Vertex) (member : (u,v)∈pending .mue s.graph) (x : Vertex)
    (listed : x∈s.graph.NODES) (level : u.LEVEL≤x.LEVEL) (fresh : x.COLLAPSED=false) :
    ∃ kind,DLDS.Compression.Contraction.freshKind s.graph x=some kind := by
  have frame := trace_frame trace (initial_frame k)
  have shape := mue_trace_templates trace (initial_templates k) (initial_selection k).2 x listed fresh
  apply fresh_kind_of_template s.graph x fresh shape.1 shape.2
  apply List.all_eq_true.mpr
  intro e he
  have edge := (List.mem_filter.mp he).1
  have endEq : e.END=x := by simpa using (List.mem_filter.mp he).2
  have edgeLevel := frame.levels e edge
  have startFresh := mue_above_fresh trace u v member e.START (frame.incidence.attached e edge).1 (by rw [endEq] at edgeLevel; omega)
  have ordinary := (mue_trace_ports trace (initial_ports k) e.START (frame.incidence.attached e edge).1 startFresh).1 e edge rfl
  simp [DLDS.Compression.Contraction.ordinary,ordinary.1,List.isEmpty_iff,ordinary.2]

theorem mue_fresh_attached {k s} (trace : Trace .mue (initial k) s)
    (x : Vertex) (listed : x∈s.graph.NODES) (fresh : x.COLLAPSED=false)
    (out : Deduction) (outgoing : out∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph x) :
    DLDS.Compression.Contraction.attachedFresh s.graph x out=true := by
  have frame := trace_frame trace (initial_frame k)
  have nodup := (trace_selection trace (initial_frame k) (initial_selection k).1 (initial_selection k).2).2
  have shape := mue_trace_templates trace (initial_templates k) (initial_selection k).2 x listed fresh
  have edge := (DLDS.Compression.Fan.outgoing_member _ _ _).mp outgoing
  have ordinary := (mue_trace_ports trace (initial_ports k) x listed fresh).1 out edge.1 edge.2
  have outLevel := frame.levels out edge.1
  have inputs : (_root_.DLDS.Compression.MixedEliminationContraction.incoming s.graph x).all (fun e=>s.graph.NODES.contains e.START &&
      e.START.LEVEL==x.LEVEL+1 && e.START != x)=true := by
    apply List.all_eq_true.mpr
    intro e he
    have incoming : e∈Graph.neighborhood.incoming x s.graph := by simpa only [incoming_eq_filter,_root_.DLDS.Compression.MixedEliminationContraction.incoming] using he
    have member := mem_incoming_mem_edges _ _ incoming
    have ending := mem_incoming_end_eq _ _ incoming
    have level := frame.levels e member
    have distinct : e.START≠x := by intro eq; rw [ending,eq] at level; omega
    simp [List.contains_iff_mem,(frame.incidence.attached e member).1,ending,distinct] at level ⊢
    exact level
  have inputNodup : ((_root_.DLDS.Compression.MixedEliminationContraction.incoming s.graph x).map Deduction.START).Nodup := by
    by_cases hyp : x.HYPOTHESIS=true
    · have empty : _root_.DLDS.Compression.MixedEliminationContraction.incoming s.graph x=[] := by simpa only [incoming_eq_filter,_root_.DLDS.Compression.MixedEliminationContraction.incoming] using shape.2 hyp
      simp [empty]
    · have derived : x.HYPOTHESIS=false := by cases h:x.HYPOTHESIS <;> simp_all
      apply (show (_root_.DLDS.Compression.MixedEliminationContraction.incoming s.graph x).Nodup from nodup.filter _).map_on
      intro e he g hg eq
      apply DLDS.Compression.AuthorizedOriginalSeparation.equal_formula_incoming s.graph x shape.1 derived e g
      · simpa only [incoming_eq_filter,_root_.DLDS.Compression.MixedEliminationContraction.incoming] using he
      · simpa only [incoming_eq_filter,_root_.DLDS.Compression.MixedEliminationContraction.incoming] using hg
      · exact congrArg Vertex.FORMULA eq
  have lengthEq := ((List.perm_ext_iff_of_nodup (DLDS.Flow.Semantic.List.eraseDups_nodup' _) inputNodup).mpr
    (fun _=>List.mem_eraseDups)).length_eq
  simp only [List.length_map] at lengthEq
  have outNext : out.END.LEVEL+1=x.LEVEL := by rw [←edge.2]; exact outLevel.symm
  simp [DLDS.Compression.Contraction.attachedFresh,DLDS.Compression.Contraction.ordinary,ordinary.1,ordinary.2,
    List.contains_iff_mem,(frame.incidence.attached out edge.1).2,inputs,lengthEq,outNext]
  simpa only [List.all_eq_true,Bool.and_eq_true,List.contains_iff_mem,beq_iff_eq,bne_iff_ne] using inputs

end DLDS.Compression.Ancestry.AncestrySchedule
