import DLDS.Graph.DLDS

 

section
open DLDS.Flow.Semantic
namespace DLDS.Flow.AuthorizedZone


def locate (d : Graph) (prior : Vertex) : Vertex :=
  (d.NODES.find? fun v => v.NUMBER == prior.NUMBER || v.PAST.contains prior.NUMBER).getD prior


end DLDS.Flow.AuthorizedZone

end
section
open DLDS.Flow.Semantic
namespace DLDS.Flow.AuthorizedRunGeometry


end DLDS.Flow.AuthorizedRunGeometry

end
