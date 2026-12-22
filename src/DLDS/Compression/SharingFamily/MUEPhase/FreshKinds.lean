import DLDS.Compression.SharingFamily.MUEPhase.BodyTypes
import DLDS.Compression.SharingFamily.MUEPhase.Context
import DLDS.Compression.SharingFamily.Uniform.ConeLive
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.Templates

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

theorem body_types_empty_inputs {s : State} (types : BodyTypes s)
    (x y : Vertex) (p q : Production) (hp : (x,p)∈s.productionList) (hq : (y,q)∈s.productionList)
    (np : introRule p=false) (nq : introRule q=false) (formula : x.FORMULA=y.FORMULA)
    (empty : q.inputs=[]) : p.inputs=[] := by
  obtain ⟨a,ha,pa⟩ := types x p hp np
  obtain ⟨b,hb,qb⟩ := types y q hq nq
  have same : a=b := body_schema_injective (ha.symm.trans (formula.trans hb))
  have projected : p.inputs.map (fun i=>i.port.FORMULA)=[] := by rw [pa,same,← qb,empty]; rfl
  exact List.map_eq_nil_iff.mp projected

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_selected_fresh_not_hyp {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (x : Vertex) (which : x=u ∨ x=v)
    (fresh : x.COLLAPSED=false) : x.HYPOTHESIS=false := by
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  have pair := pending_pair .mue s.graph u v member
  have frame := trace_frame trace (initial_frame k)
  have covered := (mue_trace_covered trace (initial_covered k).1 (initial_covered k).2).1
  have isolated := mue_trace_intro_levels trace (initial_intro_levels k)
  have types := mue_body_types trace
  have listed : x∈s.graph.NODES := which.elim (fun h=>h ▸ pair.1) (fun h=>h ▸ pair.2.1)
  cases hyp : x.HYPOTHESIS with
  | false => rfl
  | true =>
    have empty := (mue_trace_templates trace (initial_templates k) (initial_selection k).2 x listed fresh).2 hyp
    obtain ⟨q,hq⟩ := covered_selected frame covered x listed
    have inputsEmpty : q.inputs=[] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro input hi
      have incident := mem_incoming_of_mem_edges_end_eq _ _ (selected_edge hq input hi) (show (input.edge id x).END=x from rfl)
      simpa [empty] using incident
    have allEmpty (y : Vertex) (chosen : y=u ∨ y=v) (p : Production) (hp : (y,p)∈s.productionList) : p.inputs=[] := by
      have formula : y.FORMULA=x.FORMULA := by
        rcases chosen with rfl|rfl <;> rcases which with rfl|rfl <;> simp_all
      exact body_types_empty_inputs types y x p q hp hq.1
        (pending_not_intro isolated member y chosen p hp)
        (pending_not_intro isolated member x which q hq.1) formula inputsEmpty
    have pure (y : Vertex) (chosen : y=u ∨ y=v) (hy : y∈s.graph.NODES) : pureHyp s.graph y=true := by
      obtain ⟨p,hp⟩ := covered_selected frame covered y hy
      have noInputs := allEmpty y chosen p hp.1
      have flag : y.HYPOTHESIS=true := by
        cases p with
        | hyp ss => exact (DLDS.Compression.SharingFamily.Preservation.and_true.mp (DLDS.Compression.SharingFamily.Preservation.and_true.mp hp.2).1).1
        | intro a input ss => simp [Rule.inputs] at noInputs
        | elim a b ss => simp [Rule.inputs] at noInputs
      apply pure_of_empty flag
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro e he
      have edge := List.mem_filter.mp he
      have target : e.END=y := by simpa using edge.2
      obtain ⟨z,r,hr,input,hi,eq⟩ := frame.incidence.presented e edge.1
      have zy : z=y := (congrArg Deduction.END eq).trans target
      subst z
      simpa [allEmpty y chosen r hr] using hi
    exact False.elim (mue_pair_eligible s.graph u v member ⟨pure u (Or.inl rfl) pair.1,pure v (Or.inr rfl) pair.2.1⟩)

theorem mue_selected_fresh_elimination {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (x : Vertex) (which : x=u ∨ x=v)
    (fresh : x.COLLAPSED=false) : DLDS.Compression.Contraction.freshKind s.graph x=some .elimination := by
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  have pair := pending_pair .mue s.graph u v member
  have listed : x∈s.graph.NODES := which.elim (fun h=>h ▸ pair.1) (fun h=>h ▸ pair.2.1)
  have level : u.LEVEL≤x.LEVEL := by rcases which with rfl|rfl <;> omega
  obtain ⟨kind,recognized⟩ := mue_fresh_kind trace u v member x listed level fresh
  cases kind with
  | elimination => exact recognized
  | extended => exact False.elim (fresh_not_extended s.graph x recognized)
  | hypothesis =>
    have empty := fresh_kind_hyp_empty s.graph x recognized
    have hyp := mue_selected_fresh_not_hyp trace head x which fresh
    simp [DLDS.Compression.Contraction.freshKind,fresh,empty,hyp] at recognized
  | introduction =>
    have frame := trace_frame trace (initial_frame k)
    have covered := (mue_trace_covered trace (initial_covered k).1 (initial_covered k).2).1
    obtain ⟨q,hq⟩ := covered_selected frame covered x listed
    have rule := fresh_intro_rule s.graph x q recognized hq.2
    have no := pending_not_intro (mue_trace_intro_levels trace (initial_intro_levels k)) member x which q hq.1
    rw [no] at rule; contradiction

end DLDS.Compression.Ancestry.AncestrySchedule
