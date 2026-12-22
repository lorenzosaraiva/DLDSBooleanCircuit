import DLDS.Flow.Routes.Route.Algebra

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows
namespace DLDS.Flow.AuthorizedDependencyCoherence

/-- A prescribed assignment, independent of evaluated routes and seed words. -/
def Computes (Γ : Vertex → Dep) (v : Vertex) : Production → Prop
  | .hyp _ => _root_.DLDS.Flow.normalizeDep [v.FORMULA] = Γ v
  | .intro a u _ => depRemove (Γ u.port) a = Γ v
  | .elim m n _ => mergeDependencies (Γ n.port) (Γ m.port) = Γ v

def Coherent (productionList : ProductionEntries) (d : Graph) (Γ : Vertex → Dep) : Prop :=
  ∀ v p, Selected productionList d v p → Computes Γ v p

def ProductionsCoherent (productionList : ProductionEntries) (Γ : Vertex → Dep) : Prop :=
  ∀ e ∈ productionList, Computes Γ e.1 e.2

theorem enabled_of_productionList (h : ProductionsCoherent productionList Γ) : Coherent productionList d Γ :=
  fun v p s => h (v,p) s.1

theorem step_dependencies (h : Coherent productionList d Γ)
    (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (fixed : ∀ v r, r ∈ prior v → r.1=Γ v)
    (v : Vertex) (r : _root_.DLDS.Flow.Routes.Route) (member : r ∈ step productionList d prior v) : r.1=Γ v := by
  cases (mem_step_iff _ _ _ _ _).mp member with
  | hyp s hs => exact h _ _ s
  | intro s hi cross word =>
    change depRemove _ _ = _
    rw [fixed _ _ hi]
    exact h _ _ s
  | elim s hm hn cm cn word =>
    change mergeDependencies _ _ = _
    rw [fixed _ _ hn,fixed _ _ hm]
    exact h _ _ s

theorem evaluate_dependencies (h : Coherent productionList d Γ) :
    ∀ fuel v r, r ∈ evaluate productionList d fuel v → r.1=Γ v := by
  intro fuel
  induction fuel with
  | zero => intro v r hr; contradiction
  | succ fuel ih => exact step_dependencies h _ ih


end DLDS.Flow.AuthorizedDependencyCoherence
