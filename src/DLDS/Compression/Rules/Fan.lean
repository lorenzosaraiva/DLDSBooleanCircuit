import DLDS.Compression.Rules.Fusion

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion
namespace DLDS.Compression.Fan

def cone (d : Graph) : Nat → Vertex → List Vertex
  | 0, x => [x]
  | n+1, x => (x :: (Graph.neighborhood.incoming x d).flatMap (fun e => cone d n e.START)).eraseDups

def pureConeB (s : State) (v : Vertex) : Bool :=
  let xs := cone s.graph s.graph.NODES.length v
  xs.all (fun x => (Graph.neighborhood.incoming x s.graph).all (fun e => xs.contains e.START && e.COLOUR==0)) &&
  s.graph.PATHS.all (fun a => a.END==v || !xs.contains a.END)

structure Plan where
  freshUse : Deduction
  priorUses : List Deduction
  channel : Nat
  label : Dep
  common : List Deduction
  deriving Repr

/-- Recognizes a live equal-formula pair with a collapsed left vertex and a fresh right vertex, checking attachment, the predecessor cone and outgoing uses. On success the plan records the fresh use, the left uses, their common deductions, the channel and its label. -/
def plan (s : State) (u v : Vertex) : Except String Plan := do
  if !(s.graph.NODES.contains u && s.graph.NODES.contains v && u != v &&
      u.COLLAPSED && !v.COLLAPSED && u.LEVEL==v.LEVEL && 0<u.LEVEL && u.FORMULA==v.FORMULA) then
    throw "fan requires live equal-formula/level collapsed-left and fresh-right"
  let some _ := DLDS.Compression.Contraction.freshKind s.graph v | throw "fresh incidence is not H/I/E"
  let [freshUse] := DLDS.Compression.MixedEliminationContraction.outgoing s.graph v | throw "fresh side is not singleton outgoing"
  if !DLDS.Compression.Contraction.attachedFresh s.graph v freshUse then throw "fresh use or premises are not ordinary attached incidences"
  let priorUses := DLDS.Compression.MixedEliminationContraction.outgoing s.graph u
  if priorUses.isEmpty then throw "empty prior fan"
  if !(priorUses.all fun e => s.graph.NODES.contains e.END && e.END.LEVEL+1==u.LEVEL) then
    throw "prior consumer not attached at the next level"
  if !decide (priorUses.map Deduction.END).Nodup then throw "prior fan has multiple full uses at one consumer"
  if !pureConeB s v then throw "fresh predecessor cone has transit ancestry or nonzero input use"
  if !((_root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph v).all fun a => a.COLOURS.head?==some 0) then
    throw "fresh arrival is not zero-headed"
  let common := priorUses.filter fun e => e.END==freshUse.END
  let channel := match common with | [] => DLDS.Compression.Contraction.nextColour priorUses | e::_ => e.COLOUR
  let label := match common with | [] => freshUse.DEPENDENCY | e::_ => e.DEPENDENCY
  if !(label.isEmpty || depSetEq freshUse.DEPENDENCY label) then throw "common static label disagrees with fresh use"
  return ⟨freshUse,priorUses,channel,label,common⟩

/-- Only the selected complete fresh deduction changes channel/label. -/
def useMap (u v : Vertex) (p : Plan) (consumer : Vertex) (use : Use Vertex) : Use Vertex :=
  if use.edge id consumer == p.freshUse then ⟨location u v use.port,p.channel,p.label⟩
  else use.map (location u v)

def outgoing (u v : Vertex) (p : Plan) : List Deduction :=
  p.priorUses ++ if p.common.isEmpty then [edge v p.freshUse.END p.channel p.label] else []

/-- The cone guard excludes all other ancestral paths through the changed use. Direct arrivals retain their anchor and complete tail; an explicit one-edge address represents the previously empty successful crossing. -/
def records (d : Graph) (v : Vertex) (p : Plan) : List Ancestral :=
  (d.PATHS.filter fun a => a.END != v) ++
  (_root_.DLDS.Compression.MixedEliminationContraction.arriving d v).map (fun a => path a.START v (p.channel::a.COLOURS.tail)) ++
  [path p.freshUse.END v [p.channel]]

/-- Substitutes the replacement vertex, installs the planned outgoing deductions and maps the ancestral records. It removes duplicate deductions and records. -/
def graph (d : Graph) (u v : Vertex) (p : Plan) : Graph :=
  let fresh := DLDS.Compression.Contraction.replacement u v
  dlds ((d.NODES.filter fun x => x != v).map fun x => if x==u then fresh else x)
    ((((d.EDGES.filter fun e => e.START != u && e.START != v) ++ outgoing u v p).map
      (_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v fresh)).eraseDups)
    (((records d v p).map (DLDS.Compression.Contraction.mapAncestor u v fresh)).eraseDups)

def production (d : Graph) (u v : Vertex) (p : Plan) (e : Vertex × Production) : Production :=
  let seeds := addresses d (location u v e.1)
  match e.2 with
  | .hyp _ => .hyp (.plain::seeds)
  | .intro a input _ => .intro a (useMap u v p e.1 input) seeds
  | .elim major minor _ => .elim (useMap u v p e.1 major) (useMap u v p e.1 minor) seeds

def applyPlan (s : State) (u v : Vertex) (p : Plan) : State :=
  let d := graph s.graph u v p
  ⟨d,s.productionList.map fun e => (location u v e.1,production d u v p e)⟩


end DLDS.Compression.Fan
