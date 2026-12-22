import DLDS.Compression.Export.CompactSupport
import DLDS.Compression.Export.PastErasureEvaluation
import DLDS.Flow.Receiver.CombinedChecks.Views

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Flow.Compact
open DLDS.Flow.ProductionRows.Export

def graphOf (d : Graph) : Graph := records (DLDS.Flow.PastErasure.graph d)
def exactProductions (productionList : DLDS.Flow.ProductionRows.ProductionEntries) : DLDS.Flow.ProductionRows.ProductionEntries := (DLDS.Flow.PastErasure.productionList productionList).eraseDups
def productionListOf (d : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries) : DLDS.Flow.ProductionRows.ProductionEntries :=
  canonical (graphOf d) (exactProductions productionList)

theorem exact_evaluate (d : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries) : ∀ fuel v r,
    r ∈ DLDS.Flow.ProductionRows.evaluate productionList.eraseDups d fuel v ↔
      r ∈ DLDS.Flow.ProductionRows.evaluate productionList d fuel v := by
  intro fuel
  induction fuel with
  | zero => intro v r; rfl
  | succ n ih =>
    intro v r
    change r ∈ DLDS.Flow.ProductionRows.step productionList.eraseDups d _ v ↔ r ∈ DLDS.Flow.ProductionRows.step productionList d _ v
    rw [productionList_step_setEq d _ _ (fun _ => List.mem_eraseDups)]
    exact step_prior_setEq _ _ _ _ ih _ _

theorem exact_located (d : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries)
    (support : DLDS.Flow.PastErasure.ProductionsSupported d productionList) : Located (graphOf d) (exactProductions productionList) := by
  intro v p hp
  obtain ⟨e,he,eq⟩ := List.mem_map.mp (List.mem_eraseDups.mp hp)
  cases eq
  exact DLDS.Flow.PastErasure.vertex_mem d e.1 (support e he).1

theorem routes (d : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries)
    (unique : DLDS.Flow.PastErasure.NumberUnique d) (support : DLDS.Flow.PastErasure.GraphSupported d)
    (ts : DLDS.Flow.PastErasure.ProductionsSupported d productionList) (fuel : Nat) (v : Vertex) (hv : v ∈ d.NODES)
    (r : _root_.DLDS.Flow.Routes.Route) :
    r ∈ DLDS.Flow.ProductionRows.evaluate (productionListOf d productionList) (graphOf d) fuel (DLDS.Flow.PastErasure.vertex v) ↔
      r ∈ DLDS.Flow.ProductionRows.evaluate productionList d fuel v := by
  rw [productionListOf,canonical_evaluate _ _ (exact_located d productionList ts)]
  rw [exactProductions,exact_evaluate,graphOf,records_evaluate,DLDS.Flow.PastErasure.evaluate d productionList unique support ts fuel v hv]

theorem valid (d : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries)
    (unique : DLDS.Flow.PastErasure.NumberUnique d) (support : DLDS.Flow.PastErasure.GraphSupported d)
    (ts : DLDS.Flow.PastErasure.ProductionsSupported d productionList) (before : DLDS.Flow.ValidWith productionList d) :
    DLDS.Flow.ValidWith (productionListOf d productionList) (graphOf d) := by
  refine ⟨?_,(DLDS.Flow.PastErasure.leveled d).mpr before.2.1,(DLDS.Flow.Kernel.rootsB_iff _ _).mpr ?_⟩
  · change _root_.DLDS.Flow.wellFormedB (DLDS.Flow.PastErasure.graph d) = true
    rw [mixed_domain d unique support]; exact before.1
  · intro x hx terminal
    obtain ⟨v,hv,rfl⟩ := List.mem_map.mp hx
    have out : (Graph.neighborhood.outgoing v d).isEmpty = true := by
      change (Graph.neighborhood.outgoing (DLDS.Flow.PastErasure.vertex v) (DLDS.Flow.PastErasure.graph d)).isEmpty = true at terminal
      rwa [DLDS.Flow.PastErasure.outgoing d unique support v hv,List.isEmpty_map] at terminal
    obtain ⟨live,closed⟩ := (DLDS.Flow.Kernel.rootsB_iff _ _).mp before.2.2 v hv out
    have eqv := routes d productionList unique support ts (stdFuel d) v hv
    have fuel : stdFuel (graphOf d) = stdFuel d := by simp [stdFuel,graphOf,records,DLDS.Flow.PastErasure.graph]
    rw [fuel]
    refine ⟨?_,fun r hr => closed r ((eqv r).mp hr)⟩
    obtain ⟨r,hr⟩ := List.exists_mem_of_ne_nil _ live
    exact List.ne_nil_of_mem ((eqv r).mpr hr)

theorem hasGoal (d : Graph) (unique : DLDS.Flow.PastErasure.NumberUnique d)
    (support : DLDS.Flow.PastErasure.GraphSupported d) (goal : Formula)
    (before : DLDS.hasGoal goal d = true) : DLDS.hasGoal goal (graphOf d) = true := by
  obtain ⟨v,hv,terminal,form⟩ := (DLDS.Flow.Goal.hasRoot_iff _ _).mp before
  apply (DLDS.Flow.Goal.hasRoot_iff _ _).mpr
  refine ⟨DLDS.Flow.PastErasure.vertex v,DLDS.Flow.PastErasure.vertex_mem _ _ hv,?_,form⟩
  change (Graph.neighborhood.outgoing (DLDS.Flow.PastErasure.vertex v) (DLDS.Flow.PastErasure.graph d)).isEmpty = true
  rw [DLDS.Flow.PastErasure.outgoing d unique support v hv,List.isEmpty_map]
  exact terminal

end DLDS.Flow.Compact
