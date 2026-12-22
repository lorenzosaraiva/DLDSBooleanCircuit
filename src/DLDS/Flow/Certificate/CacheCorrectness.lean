import DLDS.Flow.Routes.RouteFlow.Model

 

open DLDS.Flow.Routes

set_option maxHeartbeats 0
set_option maxRecDepth 100000

namespace DLDS.Flow.Semantic.CacheCorrectness


lemma flowProductionsLookup?_map_of_mem (keys : List Vertex)
    (routes : Vertex → List _root_.DLDS.Flow.Routes.Route) {vertex : Vertex}
    (hvertex : vertex ∈ keys) :
    _root_.DLDS.Flow.Routes.Rows.lookup? (keys.map fun key => (key, routes key)) vertex =
      some (routes vertex) := by
  induction keys with
  | nil => simp at hvertex
  | cons key keys ih =>
      by_cases hkey : key = vertex
      · subst vertex
        simp [_root_.DLDS.Flow.Routes.Rows.lookup?]
      · have htail : vertex ∈ keys := by
          rcases List.mem_cons.mp hvertex with hhead | htail
          · exact False.elim (hkey hhead.symm)
          · exact htail
        have hbeq : (key == vertex) = false := by simp [hkey]
        simp only [List.map_cons, _root_.DLDS.Flow.Routes.Rows.lookup?, List.find?_cons, hbeq]
        change _root_.DLDS.Flow.Routes.Rows.lookup? (keys.map fun key => (key, routes key)) vertex =
          some (routes vertex)
        exact ih htail


end DLDS.Flow.Semantic.CacheCorrectness
