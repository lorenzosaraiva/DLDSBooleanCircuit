import DLDS.Compression.Driver.ContractionActions
import DLDS.Compression.Input.Sharing
import DLDS.Compression.Rules.Fan
import DLDS.Compression.SharingFamily.DependencyCoherence

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion
open DLDS.Flow.AuthorizedDependencyCoherence DLDS.Compression.SharingDependencyCoherence
namespace DLDS.Compression.Fan

theorem location_level (u v : Vertex) (same : u.LEVEL=v.LEVEL) (x : Vertex) :
    (location u v x).LEVEL=x.LEVEL := by
  by_cases a : x=u <;> by_cases b : x=v <;>
    simp_all [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,DLDS.Compression.Contraction.replacement]

theorem location_assignment (k : Nat) (u v : Vertex) (lev : u.LEVEL=v.LEVEL)
    (form : u.FORMULA=v.FORMULA) (x : Vertex) : Γ k (location u v x)=Γ k x := by
  simp only [Γ,location_level u v lev,location_formula u v form]

theorem useMap_port (u v : Vertex) (p : Plan) (x : Vertex) (a : Use Vertex) :
    (useMap u v p x a).port=location u v a.port := by
  simp only [useMap]; split <;> rfl

theorem production_coherent (k : Nat) (d : Graph) (u v : Vertex) (p : Plan)
    (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA)
    (e : Vertex × Production) (h : Computes (Γ k) e.1 e.2) :
    Computes (Γ k) (location u v e.1) (production d u v p e) := by
  rcases e with ⟨x,q⟩
  cases q <;> simpa [production,Computes,useMap_port,location_assignment k u v lev form,
    location_formula u v form] using h

theorem applyPlan_coherent (k : Nat) (s : State) (u v : Vertex) (p : Plan)
    (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA)
    (h : ProductionsCoherent s.productionList (Γ k)) : ProductionsCoherent (applyPlan s u v p).productionList (Γ k) := by
  intro e he
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp he
  exact production_coherent k _ u v p lev form prior (h prior ho)


theorem prior_mde_coherent (k : Nat) (d : Graph) (s : State) (u v : Vertex)
    (lev : u.LEVEL=v.LEVEL) (form : u.FORMULA=v.FORMULA)
    (h : ProductionsCoherent s.productionList (Γ k)) : ProductionsCoherent (DLDS.Compression.SharingActions.mdeProductions d u v s.productionList) (Γ k) := by
  let loc := DLDS.Compression.MixedEliminationContraction.replaceEndpoint u v (DLDS.Compression.MixedEliminationContraction.replacement u v)
  have agree (x : Vertex) : Γ k (loc x)=Γ k x := by
    by_cases a : x=u <;> by_cases b : x=v <;>
      simp_all [Γ,loc,DLDS.Compression.MixedEliminationContraction.replaceEndpoint,DLDS.Compression.MixedEliminationContraction.replacement]
  have forms (x : Vertex) : (loc x).FORMULA=x.FORMULA := by
    by_cases a : x=u <;> by_cases b : x=v <;>
      simp_all [loc,DLDS.Compression.MixedEliminationContraction.replaceEndpoint,DLDS.Compression.MixedEliminationContraction.replacement]
  intro e he
  change e ∈ s.productionList.map (fun (x,q) => (loc x,match q.map loc with
    | .hyp _ => .hyp (.plain::addresses d (loc x))
    | .intro a input _ => .intro a input (addresses d (loc x))
    | .elim m n _ => .elim m n (addresses d (loc x)))) at he
  obtain ⟨⟨x,q⟩,ho,rfl⟩ := List.mem_map.mp he
  have prior := h (x,q) ho
  cases q <;> simpa [Computes,Rule.map,Use.map,agree,forms] using prior


theorem plan_pair (s : State) (u v : Vertex) (p : Plan) (chosen : plan s u v=.ok p) :
    u.LEVEL=v.LEVEL ∧ u.FORMULA=v.FORMULA := by
  by_cases guard : (s.graph.NODES.contains u && s.graph.NODES.contains v && u != v &&
      u.COLLAPSED && !v.COLLAPSED && u.LEVEL==v.LEVEL && 0<u.LEVEL && u.FORMULA==v.FORMULA)=true
  · simp only [Bool.and_eq_true,beq_iff_eq] at guard
    tauto
  · have failed := Bool.eq_false_iff.mpr guard
    simp only [plan,failed,Bool.not_false,ite_true] at chosen
    contradiction


end DLDS.Compression.Fan

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion
open DLDS.Flow.AuthorizedDependencyCoherence DLDS.Compression.SharingDependencyCoherence
open DLDS.Compression.HorizontalCompressionInput
open DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding DLDS.Flow.Certificate
namespace DLDS.Compression.Fan


theorem zero_assignment (k : Nat) (v : Vertex) (zero : v.LEVEL=0) : Γ k v=[] := by
  have closed := DLDS.Size.SharingFamily.closed k
  have length := DLDS.Size.SharingFamily.dependency_length k
  unfold Γ
  rw [zero]
  cases hd : (DLDS.Size.SharingFamily.body k).dependencies with
  | nil => simp [hd] at length
  | cons a xs =>
    change _root_.DLDS.Flow.normalizeDep (closeOver (a::xs) (DLDS.Size.SharingFamily.body k)).dependencies=[]
    simpa [DLDS.Size.SharingFamily.tree,closeDependencies,hd] using congrArg _root_.DLDS.Flow.normalizeDep closed


end DLDS.Compression.Fan

end
