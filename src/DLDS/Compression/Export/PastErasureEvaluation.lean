import DLDS.Compression.Export.PastErasure

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace DLDS.Flow.PastErasure

theorem production_step (d : Graph) (v : Vertex) (p : DLDS.Flow.ProductionRows.Production)
    (supported : ProductionSupported d v p) (left right : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (agree : ∀ u ∈ d.NODES, left (vertex u) = right u) :
    DLDS.Flow.ProductionFlow.step (DLDS.Flow.ProductionRows.spec (p.map vertex)) left (vertex v) =
      DLDS.Flow.ProductionFlow.step (DLDS.Flow.ProductionRows.spec p) right v := by
  cases p with
  | hyp seeds => simp [DLDS.Flow.ProductionFlow.step,DLDS.Flow.ProductionRows.spec,Rule.map,List.map_map]
  | intro a u seeds =>
      have h := agree u.port (supported.2.1 u (by simp [Rule.inputs]))
      simp [DLDS.Flow.ProductionFlow.step,DLDS.Flow.ProductionRows.spec,Rule.map,Use.map,h,cross,continuations,List.map_map,Function.comp_def]
  | elim major minor seeds =>
      have h := agree major.port (supported.2.1 major (by simp [Rule.inputs]))
      have j := agree minor.port (supported.2.1 minor (by simp [Rule.inputs]))
      simp [DLDS.Flow.ProductionFlow.step,DLDS.Flow.ProductionRows.spec,Rule.map,Use.map,h,j,cross,continuations,List.map_map,Function.comp_def]

theorem step (d : Graph) (xs : DLDS.Flow.ProductionRows.ProductionEntries) (unique : NumberUnique d)
    (support : GraphSupported d) (ts : ProductionsSupported d xs)
    (left right : Vertex → List _root_.DLDS.Flow.Routes.Route) (agree : ∀ u ∈ d.NODES, left (vertex u)=right u)
    (v : Vertex) (hv : v ∈ d.NODES) :
    DLDS.Flow.ProductionRows.step (productionList xs) (graph d) left (vertex v) = DLDS.Flow.ProductionRows.step xs d right v := by
  unfold DLDS.Flow.ProductionRows.step productionList
  congr 1
  simp only [List.flatMap_map,Function.comp_def,entry]
  apply List.flatMap_congr
  rintro ⟨w,p⟩ he
  dsimp only
  rw [vertex_beq d unique (ts _ he).1 hv]
  by_cases same : w=v
  · subst w
    simp only [beq_self_eq_true,ite_true,DLDS.Flow.ProductionRows.contribution,guard d unique support v p (ts _ he)]
    rw [production_step d v p (ts _ he) left right agree]
  · simp [same]

theorem evaluate (d : Graph) (xs : DLDS.Flow.ProductionRows.ProductionEntries) (unique : NumberUnique d)
    (support : GraphSupported d) (ts : ProductionsSupported d xs) :
    ∀ fuel v, v ∈ d.NODES → DLDS.Flow.ProductionRows.evaluate (productionList xs) (graph d) fuel (vertex v) =
      DLDS.Flow.ProductionRows.evaluate xs d fuel v := by
  intro fuel
  induction fuel with
  | zero => intros; rfl
  | succ fuel ih =>
      intro v hv
      exact step d xs unique support ts _ _ ih v hv


end DLDS.Flow.PastErasure
