import DLDS.Flow.Routes.RouteFlow.Closure

 

open DLDS.Flow.Semantic
open DLDS.Flow.Routes

set_option maxHeartbeats 0
set_option maxRecDepth 100000

namespace DLDS.Flow.Semantic


def structuralValidB (d : Graph) : Bool :=
  (d.EDGES.all fun x => x.START.LEVEL == x.END.LEVEL + 1) &&
  (d.EDGES.all fun x => d.NODES.contains x.START && d.NODES.contains x.END) &&
  (d.NODES.all fun v =>
    if !(Graph.neighborhood.incoming v d).isEmpty && !(Graph.neighborhood.outgoing v d).isEmpty then
      nodeElimShapeWideB d v || nodeIntroShapeB d v
    else true)


end DLDS.Flow.Semantic
