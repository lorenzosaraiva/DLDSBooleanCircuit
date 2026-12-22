import DLDS.Flow.Certificate.Kernel

 

open DLDS.Flow.Semantic DLDS.Flow.Routes
namespace DLDS.Flow.OnGraph

inductive Variant where
  | strict
  | general
  deriving Repr, DecidableEq

def multiIntroShapeB (d : Graph) (v : Vertex) : Bool :=
  !v.HYPOTHESIS && match v.FORMULA with
    | .implication _ beta =>
        (elimPairsAt d v).isEmpty &&
        decide (2 ≤ (Graph.neighborhood.incoming v d).length) &&
        (Graph.neighborhood.incoming v d).all fun e => e.START.FORMULA == beta
    | _ => false


/-- Checks that each deduction drops one level and has listed endpoints. A vertex with both an incoming and an outgoing deduction must satisfy an allowed elimination or introduction shape. -/
def _root_.DLDS.Flow.OnGraph.domainB (d : Graph) : Bool :=
  (d.EDGES.all fun e => e.START.LEVEL == e.END.LEVEL + 1) &&
  (d.EDGES.all fun e => d.NODES.contains e.START && d.NODES.contains e.END) &&
  (d.NODES.all fun v =>
    if !(Graph.neighborhood.incoming v d).isEmpty && !(Graph.neighborhood.outgoing v d).isEmpty then
      nodeElimShapeWideB d v || nodeIntroShapeB d v || multiIntroShapeB d v
    else true)

def Domain (d : Graph) : Prop := _root_.DLDS.Flow.OnGraph.domainB d = true

def ordinaryEdge (d : Graph) (v : Vertex) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (e : Deduction) : List _root_.DLDS.Flow.Routes.Route :=
  match v.FORMULA with
  | .implication alpha beta =>
      if e.START.FORMULA == beta then
        (prior e.START).filterMap fun route =>
          if DLDS.Flow.SingleIntroductionReference.Guarded.guard d route.1 e then
            (consume e route.2).map fun tail => (depRemove route.1 alpha, tail)
          else none
      else []
  | _ => []

def reseedEdge (variant : Variant) (d : Graph) (v : Vertex)
    (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (e : Deduction) : List _root_.DLDS.Flow.Routes.Route :=
  match v.FORMULA with
  | .implication alpha beta =>
      if e.START.FORMULA == beta then
        (prior e.START).flatMap fun route =>
          if DLDS.Flow.SingleIntroductionReference.Guarded.guard d route.1 e &&
              (match variant with
               | .strict => reseedZeroPremiseB route e
               | .general => reseedPremiseAgreesB route e) then
            (eligibleAncestorsAtRoot d v).map fun ancestor =>
              (depRemove route.1 alpha, ancestor.COLOURS)
          else []
      else []
  | _ => []

def step (variant : Variant) (d : Graph) (prior : Vertex → List _root_.DLDS.Flow.Routes.Route)
    (v : Vertex) : List _root_.DLDS.Flow.Routes.Route :=
  if multiIntroShapeB d v then
    ((Graph.neighborhood.incoming v d).flatMap fun e =>
      ordinaryEdge d v prior e ++ reseedEdge variant d v prior e).eraseDups
  else DLDS.Flow.Kernel.tagged.step d prior v

def evaluateAt (variant : Variant) (d : Graph) : Nat → Vertex → List _root_.DLDS.Flow.Routes.Route
  | 0, _ => []
  | fuel+1, v => step variant d (evaluateAt variant d fuel) v

def rootsB (variant : Variant) (d : Graph) : Bool :=
  d.NODES.all fun v => !(Graph.neighborhood.outgoing v d).isEmpty ||
    (let routes := evaluateAt variant d (stdFuel d) v
     !routes.isEmpty && routes.all fun route => route.1.isEmpty && route.2.isEmpty)

/-- Validity computed from the graph alone: the rule applications are recognized from the shape of each vertex. -/
def Valid (variant : Variant) (d : Graph) : Prop :=
  DLDS.Flow.OnGraph.Domain d ∧ _root_.DLDS.Flow.UnitLevels d ∧ rootsB variant d = true


end DLDS.Flow.OnGraph
