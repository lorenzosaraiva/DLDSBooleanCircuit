import DLDS.Compression.Rules.FanChannels
import DLDS.Compression.Rules.FanCoherence

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion
namespace DLDS.Compression.Fan

structure Presentation (d : Graph) (u v : Vertex) (p : Plan) : Prop where
  prior : p.priorUses=DLDS.Compression.MixedEliminationContraction.outgoing d u
  fresh : DLDS.Compression.MixedEliminationContraction.outgoing d v=[p.freshUse]
  groups : p.common=p.priorUses.filter (fun e => e.END==p.freshUse.END)
  channel : p.channel=match p.common with | [] => DLDS.Compression.Contraction.nextColour p.priorUses | e::_ => e.COLOUR
  label : p.label=match p.common with | [] => p.freshUse.DEPENDENCY | e::_ => e.DEPENDENCY

theorem plan_presentation (s : State) (u v : Vertex) (p : Plan)
    (success : plan s u v=.ok p) : Presentation s.graph u v p := by
  unfold plan at success
  repeat' first | contradiction | split at success | dsimp at success
  all_goals
    cases success
    exact ⟨rfl,by assumption,rfl,by simp_all only [],by simp_all only []⟩

set_option maxHeartbeats 1000000 in
theorem plan_checks (s : State) (u v : Vertex) (p : Plan) (success : plan s u v=.ok p) :
    u≠v ∧ v∈s.graph.NODES ∧ (p.priorUses.map Deduction.END).Nodup ∧
    pureConeB s v=true ∧ (∀ a∈_root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph v, a.COLOURS≠[]) ∧
    (p.label.isEmpty || depSetEq p.freshUse.DEPENDENCY p.label)=true := by
  unfold plan at success
  repeat' first | contradiction | split at success | dsimp at success
  all_goals
    cases success
    simp_all
    constructor
    · intro a ha empty
      have heads : ∀ a∈_root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph v, a.COLOURS.head?=some 0 := by assumption
      have h := heads a ha
      simp [empty] at h
    · tauto

theorem outgoing_member (d : Graph) (x : Vertex) (e : Deduction) :
    e∈DLDS.Compression.MixedEliminationContraction.outgoing d x ↔ e∈d.EDGES ∧ e.START=x := by simp [DLDS.Compression.MixedEliminationContraction.outgoing]

theorem location_same (u v : Vertex) : location u v u=location u v v := by
  simp [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint]

theorem representative (d : Graph) (u v : Vertex) (p : Plan) (frame : Presentation d u v p) :
    ∃ e∈outgoing u v p, location u v e.START=location u v v ∧
      e.END=p.freshUse.END ∧ e.COLOUR=p.channel ∧ e.DEPENDENCY=p.label := by
  cases hc : p.common with
  | nil =>
    exact ⟨edge v p.freshUse.END p.channel p.label,by simp [outgoing,hc],rfl,rfl,rfl,rfl⟩
  | cons e es =>
    have ingroup : e∈p.common := by simp [hc]
    rw [frame.groups] at ingroup
    obtain ⟨member,consumer⟩ := List.mem_filter.mp ingroup
    have source := (outgoing_member d u e).mp (frame.prior ▸ member)
    refine ⟨e,by simp [outgoing,hc,member],?_,by simpa using consumer,?_,?_⟩
    · rw [source.2]; exact location_same u v
    · simpa [hc] using frame.channel.symm
    · simpa [hc] using frame.label.symm

theorem mapped_use_member (d : Graph) (u v : Vertex) (p : Plan)
    (frame : Presentation d u v p) (consumer : Vertex) (use : Use Vertex)
    (prior : use.edge id consumer∈Graph.neighborhood.incoming consumer d) :
    (useMap u v p consumer use).edge id (location u v consumer)∈
      Graph.neighborhood.incoming (location u v consumer) (graph d u v p) := by
  rw [incoming_eq_filter] at prior ⊢
  refine List.mem_filter.mpr ⟨?_,by simp [Use.edge]⟩
  simp only [graph,List.mem_eraseDups,List.mem_map]
  by_cases changed : use.edge id consumer=p.freshUse
  · obtain ⟨e,he,source,target,colour,label⟩ := representative d u v p frame
    have freshMember : p.freshUse∈DLDS.Compression.MixedEliminationContraction.outgoing d v := by rw [frame.fresh]; simp
    have freshSource := ((outgoing_member d v p.freshUse).mp freshMember).2
    have port : use.port=v := by simpa [Use.edge] using (congrArg Deduction.START changed).trans freshSource
    have endpoint : consumer=p.freshUse.END := by simpa [Use.edge] using congrArg Deduction.END changed
    refine ⟨e,List.mem_append.mpr (Or.inr he),?_⟩
    simp only [useMap,changed,beq_self_eq_true,if_true]
    change edge (location u v e.START) (location u v e.END) e.COLOUR e.DEPENDENCY=
      edge (location u v use.port) (location u v consumer) p.channel p.label
    rw [source,target,port,endpoint,colour,label]
  · have noRight : use.port≠v := by
      intro eq
      have member : use.edge id consumer∈DLDS.Compression.MixedEliminationContraction.outgoing d v :=
        (outgoing_member _ _ _).mpr ⟨(List.mem_filter.mp prior).1,eq⟩
      rw [frame.fresh] at member
      exact changed (List.mem_singleton.mp member)
    refine ⟨use.edge id consumer,?_,?_⟩
    · by_cases left : use.port=u
      · apply List.mem_append.mpr; right
        apply List.mem_append.mpr; left
        rw [frame.prior]
        exact (outgoing_member _ _ _).mpr ⟨(List.mem_filter.mp prior).1,left⟩
      · apply List.mem_append.mpr; left
        exact List.mem_filter.mpr ⟨(List.mem_filter.mp prior).1,by simp [Use.edge,left,noRight]⟩
    · rw [untouched_use u v p consumer use changed]
      rfl

theorem mapped_guard (s : State) (u v x : Vertex) (p : Plan)
    (frame : Presentation s.graph u v p) (same : u.FORMULA=v.FORMULA)
    (q : Production) (prior : authorizedB s.graph x q=true) :
    authorizedB (graph s.graph u v p) (location u v x)
      (production (graph s.graph u v p) u v p (x,q))=true := by
  have hyp : x.HYPOTHESIS=true → (location u v x).HYPOTHESIS=true := by
    intro h
    by_cases a : x=u <;> by_cases b : x=v <;>
      simp_all [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,DLDS.Compression.Contraction.replacement]
  have inputs : ∀ input∈q.inputs, (useMap u v p x input).edge id (location u v x)∈
      Graph.neighborhood.incoming (location u v x) (graph s.graph u v p) := by
    intro input member
    have checks := prior
    simp only [authorizedB,Bool.and_eq_true] at checks
    exact mapped_use_member s.graph u v p frame x input
      (of_decide_eq_true (List.all_eq_true.mp checks.1.2 input member))
  have seeds : (addresses (graph s.graph u v p) (location u v x)).all
      (seedBoundB (graph s.graph u v p) (location u v x))=true := by
    exact List.all_eq_true.mpr (fun a ha => addresses_bound _ _ a ha)
  simp only [authorizedB,Bool.and_eq_true] at prior ⊢
  cases q with
  | hyp ss => simpa [production,typedB,Rule.inputs,Rule.seeds,seedBoundB,seeds] using hyp prior.1.1
  | intro a input ss =>
    have input := inputs input (by simp [Rule.inputs])
    simpa [production,typedB,Rule.inputs,Rule.seeds,useMap_port,location_formula u v same,seeds,
      input,prior.1.1] using prior.1.1
  | elim major minor ss =>
    have major := inputs major (by simp [Rule.inputs])
    have minor := inputs minor (by simp [Rule.inputs])
    simpa [production,typedB,Rule.inputs,Rule.seeds,useMap_port,location_formula u v same,seeds,
      major,minor,prior.1.1] using prior.1.1

theorem mapped_selected (s : State) (u v x : Vertex) (p : Plan)
    (frame : Presentation s.graph u v p) (same : u.FORMULA=v.FORMULA)
    (q : Production) (prior : Selected s.productionList s.graph x q) :
    Selected (applyPlan s u v p).productionList (graph s.graph u v p) (location u v x)
      (production (graph s.graph u v p) u v p (x,q)) :=
  ⟨List.mem_map.mpr ⟨(x,q),prior.1,rfl⟩,mapped_guard s u v x p frame same q prior.2⟩

end DLDS.Compression.Fan
