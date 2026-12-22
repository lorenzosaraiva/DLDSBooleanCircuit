import DLDS.Flow.Grid.RouteCorrespondence

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.RouteIndexedMultiToken DLDS.Flow.FlowBranchingGridBridge

namespace DLDS.Flow.ReadingTrees

/-- A reading: a tree of rule applications inside the graph. -/
abbrev ReadingTree := RouteKey

def vertex : ReadingTree → Vertex
  | .source v _ | .certificate v _ | .slot v _ _ | .repetition v _ _
  | .introduction v _ _ | .mixedIntroduction v _ _ | .elimination v _ _ _ _ _ _
  | .introReseed v _ _ _ | .elimReseed v _ _ _ _ _ _ _ => v


end DLDS.Flow.ReadingTrees

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.RouteIndexedMultiToken

namespace DLDS.Flow.ReadingTrees


end DLDS.Flow.ReadingTrees

end
