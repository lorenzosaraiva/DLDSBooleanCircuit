import DLDS.Compression.Rules.Fan

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion
namespace DLDS.Compression.Fan


theorem untouched_use (u v : Vertex) (p : Plan) (x : Vertex) (use : Use Vertex)
    (other : use.edge id x≠p.freshUse) : useMap u v p x use=use.map (location u v) := by
  simp [useMap,other]


theorem record_empty_seed (d : Graph) (u v : Vertex) (p : Plan) :
    Seed.addressed (location u v p.freshUse.END) [p.channel] ∈
      addresses (graph d u v p) (location u v v) := by
  apply List.mem_map.mpr
  refine ⟨path (location u v p.freshUse.END) (location u v v) [p.channel],?_,rfl⟩
  apply List.mem_filter.mpr
  constructor
  · simp only [graph,List.mem_eraseDups,List.mem_map]
    exact ⟨path p.freshUse.END v [p.channel],by simp [records],rfl⟩
  · simp


end DLDS.Compression.Fan

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion
namespace DLDS.Compression.Fan


theorem empty_cross_tail (use : Use Vertex) (r : _root_.DLDS.Flow.Routes.Route) (tail : ColourPath)
    (empty : r.2=[]) (crossing : cross use r=some tail) : tail=[] := by
  unfold cross at crossing
  split at crossing
  · simp only [consume,empty] at crossing
    split at crossing
    · exact (Option.some.inj crossing).symm
    · contradiction
  · contradiction


end DLDS.Compression.Fan

end
