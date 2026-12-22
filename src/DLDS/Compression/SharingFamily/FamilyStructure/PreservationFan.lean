import DLDS.Compression.Rules.FanGraph
import DLDS.Compression.SharingFamily.FamilyStructure.PreservationMDE

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Flow
open DLDS.Compression.CoherentQuotient (Presented)
namespace DLDS.Compression.SharingFamily.Preservation

def fanEdge (u v : Vertex) (p : DLDS.Compression.Fan.Plan) (e : Deduction) : Deduction :=
  if e==p.freshUse then edge (location u v e.START) (location u v e.END) p.channel p.label
  else _root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) e

theorem fan_use_edge (u v x : Vertex) (p : DLDS.Compression.Fan.Plan) (a : Use Vertex) :
    (DLDS.Compression.Fan.useMap u v p x a).edge id (location u v x)=fanEdge u v p (a.edge id x) := by
  simp only [DLDS.Compression.Fan.useMap,fanEdge]
  split <;> rfl

theorem fan_endpoints (u v : Vertex) (p : DLDS.Compression.Fan.Plan) (e : Deduction) :
    (fanEdge u v p e).START=location u v e.START ∧ (fanEdge u v p e).END=location u v e.END := by
  unfold fanEdge; split <;> exact ⟨rfl,rfl⟩

theorem fan_preimage (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (different : u≠v) (frame : DLDS.Compression.Fan.Presentation s.graph u v p)
    (e : Deduction) (member : e∈(DLDS.Compression.Fan.applyPlan s u v p).graph.EDGES) :
    ∃ prior∈s.graph.EDGES,fanEdge u v p prior=e := by
  have fresh : p.freshUse∈s.graph.EDGES ∧ p.freshUse.START=v := by
    have h : p.freshUse∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph v := by rw [frame.fresh]; simp
    exact (DLDS.Compression.Fan.outgoing_member _ _ _).mp h
  simp only [DLDS.Compression.Fan.applyPlan,DLDS.Compression.Fan.graph,List.mem_eraseDups,List.mem_map,List.mem_append,DLDS.Compression.Fan.outgoing] at member
  obtain ⟨raw,kept|prior|added,rfl⟩ := member
  · have h := List.mem_filter.mp kept
    have other : raw≠p.freshUse := by intro eq; subst raw; simp [fresh.2] at h
    exact ⟨raw,h.1,by simp [fanEdge,other]⟩
  · rw [frame.prior] at prior
    have h := (DLDS.Compression.Fan.outgoing_member _ _ _).mp prior
    have other : raw≠p.freshUse := by intro eq; have t := congrArg Deduction.START eq; rw [h.2,fresh.2] at t; exact different t
    exact ⟨raw,h.1,by simp [fanEdge,other]⟩
  · split at added
    · have eq : raw=edge v p.freshUse.END p.channel p.label := List.mem_singleton.mp added
      subst raw
      exact ⟨p.freshUse,fresh.1,by simp [fanEdge,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,fresh.2,location]⟩
    · contradiction

theorem fan_node (s : State) (u v x : Vertex) (p : DLDS.Compression.Fan.Plan)
    (left : u∈s.graph.NODES) (different : u≠v) (member : x∈s.graph.NODES) :
    location u v x∈(DLDS.Compression.Fan.applyPlan s u v p).graph.NODES :=
  mapped_node _ _ _ _ _ left different member

theorem fan_authorized (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (same : u.FORMULA=v.FORMULA) (left : u∈s.graph.NODES) (different : u≠v)
    (frame : DLDS.Compression.Fan.Presentation s.graph u v p) (before : DLDS.Compression.SharingActions.authorized s=true) :
    DLDS.Compression.SharingActions.authorized (DLDS.Compression.Fan.applyPlan s u v p)=true := by
  apply List.all_eq_true.mpr
  intro e he
  obtain ⟨⟨x,q⟩,hq,rfl⟩ := List.mem_map.mp he
  have prior := and_true.mp (List.all_eq_true.mp before (x,q) hq)
  exact and_true.mpr ⟨List.contains_iff_mem.mpr (fan_node s u v x p left different (List.contains_iff_mem.mp prior.1)),
    DLDS.Compression.Fan.mapped_guard s u v x p frame same q prior.2⟩

theorem fan_presented (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (different : u≠v) (frame : DLDS.Compression.Fan.Presentation s.graph u v p)
    (before : Presented s.graph s.productionList) :
    Presented (DLDS.Compression.Fan.applyPlan s u v p).graph (DLDS.Compression.Fan.applyPlan s u v p).productionList := by
  intro e he
  obtain ⟨prior,ho,rfl⟩ := fan_preimage s u v p different frame e he
  obtain ⟨x,q,hq,input,hi,rfl⟩ := before prior ho
  refine ⟨location u v x,_,List.mem_map.mpr ⟨(x,q),hq,rfl⟩,DLDS.Compression.Fan.useMap u v p x input,?_,fan_use_edge u v x p input⟩
  have eq : (DLDS.Compression.Fan.production (DLDS.Compression.Fan.graph s.graph u v p) u v p (x,q)).inputs=q.inputs.map (DLDS.Compression.Fan.useMap u v p x) := by cases q <;> rfl
  rw [eq]; exact List.mem_map.mpr ⟨input,hi,rfl⟩

theorem fan_attached (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (left : u∈s.graph.NODES) (different : u≠v) (frame : DLDS.Compression.Fan.Presentation s.graph u v p)
    (before : ∀ e∈s.graph.EDGES,e.START∈s.graph.NODES ∧ e.END∈s.graph.NODES) :
    ∀ e∈(DLDS.Compression.Fan.applyPlan s u v p).graph.EDGES,
      e.START∈(DLDS.Compression.Fan.applyPlan s u v p).graph.NODES ∧ e.END∈(DLDS.Compression.Fan.applyPlan s u v p).graph.NODES := by
  intro e he
  obtain ⟨prior,ho,rfl⟩ := fan_preimage s u v p different frame e he
  rw [(fan_endpoints u v p prior).1,(fan_endpoints u v p prior).2]
  exact ⟨fan_node s u v _ p left different (before prior ho).1,fan_node s u v _ p left different (before prior ho).2⟩

theorem recolour_authorized (s : State) (e : Deduction) (before : DLDS.Compression.SharingActions.authorized s=true) :
    DLDS.Compression.SharingActions.authorized (DLDS.Compression.JointRecolour.apply s e)=true := by
  apply List.all_eq_true.mpr
  intro entry he
  obtain ⟨⟨x,q⟩,hq,rfl⟩ := List.mem_map.mp he
  have prior := and_true.mp (List.all_eq_true.mp before (x,q) hq)
  exact and_true.mpr ⟨prior.1,DLDS.Compression.JointRecolour.authorized s.graph e x q prior.2⟩

theorem recolour_presented (s : State) (e : Deduction) (before : Presented s.graph s.productionList) :
    Presented (DLDS.Compression.JointRecolour.apply s e).graph (DLDS.Compression.JointRecolour.apply s e).productionList := by
  intro f hf
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp hf)
  obtain ⟨x,q,hq,input,hi,rfl⟩ := before prior ho
  refine ⟨x,_,List.mem_map.mpr ⟨(x,q),hq,rfl⟩,DLDS.Compression.JointRecolour.useMap e x input,?_,DLDS.Compression.JointRecolour.use_edge e x input⟩
  have eq : (DLDS.Compression.JointRecolour.production (DLDS.Compression.JointRecolour.graph s.graph e) e (x,q)).inputs=q.inputs.map (DLDS.Compression.JointRecolour.useMap e x) := by cases q <;> rfl
  rw [eq]; exact List.mem_map.mpr ⟨input,hi,rfl⟩

theorem recolour_attached (s : State) (e : Deduction)
    (before : ∀ f∈s.graph.EDGES,f.START∈s.graph.NODES ∧ f.END∈s.graph.NODES) :
    ∀ f∈(DLDS.Compression.JointRecolour.apply s e).graph.EDGES,
      f.START∈(DLDS.Compression.JointRecolour.apply s e).graph.NODES ∧ f.END∈(DLDS.Compression.JointRecolour.apply s e).graph.NODES := by
  intro f hf
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp hf)
  simpa using before prior ho

end DLDS.Compression.SharingFamily.Preservation
