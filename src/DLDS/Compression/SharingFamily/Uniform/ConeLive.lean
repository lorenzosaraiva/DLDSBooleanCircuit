import DLDS.Compression.SharingFamily.Uniform.Cone
import DLDS.Compression.SharingFamily.Uniform.Coverage.Covered
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.Labels
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.Seeds

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open DLDS.Compression.SharingDependencyCoherence DLDS.Flow.AuthorizedDependencyCoherence
namespace DLDS.Compression.Ancestry.Uniform

theorem selected_edge {s : State} {x q} (selected : Selected s.productionList s.graph x q)
    (input : Use Vertex) (member : input∈q.inputs) : input.edge id x∈s.graph.EDGES := by
  have auth := selected.2
  simp only [authorizedB,Bool.and_eq_true] at auth
  exact mem_incoming_mem_edges x s.graph (of_decide_eq_true (List.all_eq_true.mp auth.1.2 input member))

theorem cross_assignment {k} {s : State} {x q} (labels : Labels k s.graph) (selected : Selected s.productionList s.graph x q)
    (input : Use Vertex) (member : input∈q.inputs) (zero : input.colour=0) :
    cross input (Γ k input.port,[])=some [] := by
  have label := labels _ (selected_edge selected input member)
  change input.label=[] ∨ input.label=Γ k input.port at label
  rcases label with label|label <;> simp [cross,zero,label,depSetEq_self,consume]

theorem plain_region_live {k s} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (covered : TargetCovered s)
    (plain : HypPlain s.productionList) (addresses : DerivedAddresses s) (labels : Labels k s.graph)
    (xs : List Vertex) (listed : ∀x∈xs,x∈s.graph.NODES)
    (closed : ∀x∈xs,∀q,Selected s.productionList s.graph x q → ∀input∈q.inputs,input.port∈xs)
    (zero : ∀x∈xs,∀q,Selected s.productionList s.graph x q → ∀input∈q.inputs,input.colour=0)
    (absent : ∀x∈xs,∀a∈s.graph.PATHS,a.END≠x) :
    ∀ fuel x,x∈xs → countAbove s.graph x<fuel →
      (Γ k x,[])∈DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel x := by
  intro fuel
  induction fuel with
  | zero => intro x hx bound; omega
  | succ fuel ih =>
    intro x hx bound
    obtain ⟨q,selected⟩ := covered_selected frame covered x (listed x hx)
    have computed := frame.coherent (x,q) selected.1
    have input (u : Use Vertex) (hu : u∈q.inputs) :
        (Γ k u.port,[])∈DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel u.port := by
      have inside := closed x hx q selected u hu
      have smaller := countAbove_lt_of_level_succ s.graph (listed u.port inside) (DLDS.Flow.selected_use_level frame.levels selected u hu)
      exact ih u.port inside (by omega)
    have seeds := addresses (x,q) selected.1
    have noAddress := addresses_nil_of_no_record s.graph x (absent x hx)
    apply (DLDS.Flow.local_iff _ _ _ _ _).mpr
    cases q with
    | hyp ss =>
      have result := DLDS.Flow.Local.hyp (prior:=DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel) selected (plain x ss selected.1)
      change _root_.DLDS.Flow.normalizeDep [x.FORMULA]=Γ k x at computed
      simpa only [Seed.word,computed] using result
    | intro a u ss =>
      have empty : ss=[] := seeds.trans noAddress
      have result := DLDS.Flow.Local.intro selected (input u (by simp [Rule.inputs]))
        (cross_assignment labels selected u (by simp [Rule.inputs]) (zero x hx _ selected u (by simp [Rule.inputs])))
        (show []∈DLDS.Flow.SeedFirstProduction.words true (u.colour==0) [] ss by simp [empty])
      change depRemove (Γ k u.port) a=Γ k x at computed
      simpa only [computed] using result
    | elim m n ss =>
      have empty : ss=[] := seeds.trans noAddress
      have result := DLDS.Flow.Local.elim selected (input m (by simp [Rule.inputs])) (input n (by simp [Rule.inputs]))
        (cross_assignment labels selected m (by simp [Rule.inputs]) (zero x hx _ selected m (by simp [Rule.inputs])))
        (cross_assignment labels selected n (by simp [Rule.inputs]) (zero x hx _ selected n (by simp [Rule.inputs])))
        (show []∈DLDS.Flow.SeedFirstProduction.words true (m.colour==0 && n.colour==0) [] ss by simp [empty])
      change mergeDependencies (Γ k n.port) (Γ k m.port)=Γ k x at computed
      simpa only [computed] using result

end DLDS.Compression.Ancestry.Uniform
