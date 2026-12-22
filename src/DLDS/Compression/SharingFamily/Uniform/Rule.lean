import DLDS.Compression.Ancestry.ContractionRule
import DLDS.Compression.Rules.RuleGraphContracts
import DLDS.Compression.SharingFamily.FamilyStructure.Preservation

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Flow
open DLDS.Compression.CoherentQuotient (Presented)
open DLDS.Flow.Fusion (matched_pair matched_boundary)
open DLDS.Flow.AuthorizedDependencyCoherence DLDS.Compression.SharingDependencyCoherence
open DLDS.Compression.Fan (location_assignment)
open DLDS.Compression.SharingFamily.Preservation (and_true)
namespace DLDS.Compression.Ancestry.Uniform

theorem deduction_guard (d : Graph) (u v x : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan d u v=.ok p)
    (q : DLDS.Flow.ProductionRows.Production) (authorized : DLDS.Flow.ProductionRows.authorizedB d x q=true) :
    DLDS.Flow.ProductionRows.authorizedB (deductionGraph d u v p) (location u v x)
      (transportProduction (deductionGraph d u v p) u v p (x,q))=true := by
  have same := (matched_pair d u v p matched).2.2.2
  have guards := authorized
  simp only [DLDS.Flow.ProductionRows.authorizedB,Bool.and_eq_true] at guards
  have seeds : ((addresses (deductionGraph d u v p) (location u v x)).all
      (DLDS.Flow.ProductionRows.seedBoundB (deductionGraph d u v p) (location u v x)))=true :=
    List.all_eq_true.mpr (fun seed hs=>addresses_bound _ _ seed hs)
  have inputs (input : Use Vertex) (hi : input∈q.inputs) :
      (transportUse u v p input).edge id (location u v x)∈
        Graph.neighborhood.incoming (location u v x) (deductionGraph d u v p) :=
    DLDS.Compression.SharingFamily.Preservation.mapped_use_member d u v x p matched input
      (of_decide_eq_true (List.all_eq_true.mp guards.1.2 input hi))
  cases q with
  | hyp ss =>
    have flag : (location u v x).HYPOTHESIS=true := DLDS.Flow.Fusion.mapped_hypothesis u v x guards.1.1
    simp [transportProduction,DLDS.Flow.ProductionRows.authorizedB,DLDS.Flow.ProductionRows.typedB,Rule.inputs,Rule.seeds,
      flag,seeds,DLDS.Flow.ProductionRows.seedBoundB]
  | intro a input ss =>
    have hi := inputs input (by simp [Rule.inputs])
    have typed := guards.1.1
    simp only [DLDS.Flow.ProductionRows.typedB,beq_iff_eq] at typed
    have updatedTyped : (location u v x).FORMULA=a>>(transportUse u v p input).port.FORMULA := by
      simpa only [transportUse,location_formula u v same] using typed
    simp only [transportProduction,DLDS.Flow.ProductionRows.authorizedB,DLDS.Flow.ProductionRows.typedB,Rule.inputs,Rule.seeds,
      updatedTyped,beq_self_eq_true,List.all_cons,List.all_nil,Bool.and_true,Bool.true_and,seeds,
      decide_eq_true hi]
  | elim major minor ss =>
    have hm := inputs major (by simp [Rule.inputs])
    have hn := inputs minor (by simp [Rule.inputs])
    have typed := guards.1.1
    simp only [DLDS.Flow.ProductionRows.typedB,beq_iff_eq] at typed
    have updatedTyped : (transportUse u v p major).port.FORMULA=
        (transportUse u v p minor).port.FORMULA>>(location u v x).FORMULA := by
      simpa only [transportUse,location_formula u v same] using typed
    simp only [transportProduction,DLDS.Flow.ProductionRows.authorizedB,DLDS.Flow.ProductionRows.typedB,Rule.inputs,Rule.seeds,
      updatedTyped,beq_self_eq_true,List.all_cons,List.all_nil,Bool.and_true,Bool.true_and,seeds,
      decide_eq_true hm,decide_eq_true hn]

theorem all_entries_authorized (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p)
    (before : ∀ e∈s.productionList, DLDS.Flow.ProductionRows.authorizedB s.graph e.1 e.2=true) :
    ∀ e∈(deduction s u v p).productionList,
      DLDS.Flow.ProductionRows.authorizedB (deduction s u v p).graph e.1 e.2=true := by
  intro e he
  obtain ⟨⟨x,q⟩,hq,rfl⟩ := List.mem_map.mp he
  exact deduction_guard s.graph u v x p matched q (before _ hq)

theorem mapped_presented (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p)
    (before : DLDS.Compression.CoherentQuotient.Presented s.graph s.productionList) : DLDS.Compression.CoherentQuotient.Presented (deduction s u v p).graph (deduction s u v p).productionList := by
  intro e he
  obtain ⟨prior,ho,rfl⟩ := DLDS.Compression.SharingFamily.Preservation.edge_preimage s.graph u v p matched e he
  obtain ⟨x,q,hq,input,hi,rfl⟩ := before prior ho
  refine ⟨location u v x,transportProduction _ u v p (x,q),
    List.mem_map.mpr ⟨(x,q),hq,rfl⟩,transportUse u v p input,?_,rfl⟩
  rw [DLDS.Flow.Fusion.transport_inputs]
  exact List.mem_map.mpr ⟨input,hi,rfl⟩


theorem deduction_auth (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (left : u∈s.graph.NODES) (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p)
    (before : DLDS.Compression.SharingActions.authorized s=true) : DLDS.Compression.SharingActions.authorized (deduction s u v p)=true := by
  have auth : ∀ e∈s.productionList,authorizedB s.graph e.1 e.2=true := by
    intro e he; exact (and_true.mp (List.all_eq_true.mp before e he)).2
  have after := all_entries_authorized s u v p matched auth
  apply List.all_eq_true.mpr
  intro e he
  refine and_true.mpr ⟨?_,after e he⟩
  obtain ⟨⟨x,q⟩,hq,rfl⟩ := List.mem_map.mp he
  have listed := (and_true.mp (List.all_eq_true.mp before (x,q) hq)).1
  apply List.contains_iff_mem.mpr
  exact DLDS.Compression.ContractionAlgebra.endpoint_member s.graph u v x p left (matched_pair _ _ _ _ matched).1
    (List.contains_iff_mem.mp listed)


theorem deduction_coherent (k : Nat) (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA)
    (h : ProductionsCoherent s.productionList (Γ k)) : ProductionsCoherent (DLDS.Compression.Ancestry.deduction s u v p).productionList (Γ k) := by
  have port (use : Use Vertex) : (transportUse u v p use).port=location u v use.port := by
    simp [transportUse]
  intro e he
  obtain ⟨⟨x,q⟩,ho,rfl⟩ := List.mem_map.mp he
  have prior := h (x,q) ho
  cases q <;> simpa [transportProduction,Computes,port,location_assignment k u v lev form,
    location_formula u v form] using prior


theorem deduction_incidence (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (left : u∈s.graph.NODES) (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p)
    (before : DLDS.Compression.SharingFamily.Preservation.Incidence s) : DLDS.Compression.SharingFamily.Preservation.Incidence (deduction s u v p) :=
  ⟨DLDS.Compression.ContractionAlgebra.rewrite_attached s.graph u v p (matched_boundary _ _ _ _ matched)
      before.attached left (matched_pair _ _ _ _ matched).1,
    _root_.DLDS.Compression.Ancestry.Uniform.mapped_presented s u v p matched before.presented,DLDS.Compression.Ancestry.Uniform.deduction_auth s u v p left matched before.authorized⟩

end DLDS.Compression.Ancestry.Uniform
