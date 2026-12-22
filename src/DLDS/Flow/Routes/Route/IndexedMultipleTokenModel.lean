import DLDS.Graph.DLDS

 


namespace DLDS.Flow.RouteIndexedMultiToken

 

inductive RouteKey where
  | source (vertex : Vertex) (seed : Option Ancestral)
  | certificate (vertex : Vertex) (slot : Nat)
  | slot (vertex : Vertex) (ordinal : Nat) (lineage : RouteKey)
  | repetition (vertex : Vertex) (edge : Deduction) (parent : RouteKey)
  | introduction (vertex : Vertex) (edge : Deduction) (parent : RouteKey)
  | mixedIntroduction (vertex : Vertex) (edge : Deduction) (parent : RouteKey)
  | elimination (vertex major minor : Vertex)
      (minorEdge majorEdge : Deduction) (minorKey majorKey : RouteKey)
  | introReseed (vertex : Vertex) (edge : Deduction)
      (ancestor : Ancestral) (parent : RouteKey)
  | elimReseed (vertex major minor : Vertex)
      (minorEdge majorEdge : Deduction) (ancestor : Ancestral)
      (minorKey majorKey : RouteKey)
  deriving Repr, BEq, DecidableEq


end DLDS.Flow.RouteIndexedMultiToken
