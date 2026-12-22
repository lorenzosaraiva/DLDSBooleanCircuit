import DLDS.Graph.DeductionGraph

 

section

namespace DLDS.Compression.MdeTranscription


inductive Rule where
  | vertexHypotheses
  | edgeHypotheses
  | vertexExtendedHypothesis
  | edgeExtendedHypothesis
  | edgeIntroductionElimination
  | edgeExtendedMixedHypothesis
  | edgeEliminations
  | introductionHypothesisSequence
  deriving DecidableEq, Repr


end DLDS.Compression.MdeTranscription

end
section

namespace DLDS.Compression.MixedEliminationContraction

def incoming (d : Graph) (v : Vertex) : List Deduction :=
  d.EDGES.filter fun e => e.END == v

def outgoing (d : Graph) (v : Vertex) : List Deduction :=
  d.EDGES.filter fun e => e.START == v

def arriving (d : Graph) (v : Vertex) : List Ancestral :=
  d.PATHS.filter fun a => a.END == v

def zeroArrivals (d : Graph) (v : Vertex) : Bool :=
  !(arriving d v).isEmpty && (arriving d v).all fun a =>
    a.COLOURS.head? == some 0 && d.NODES.contains a.START && a.START.LEVEL < v.LEVEL

def ordinaryHypothesisEdge (d : Graph) (v : Vertex) (e : Deduction) : Bool :=
  e.COLOUR == 0 && e.DEPENDENCY == [v.FORMULA] &&
    d.NODES.contains e.END && e.END.LEVEL + 1 == v.LEVEL

def ruleFor (u : Vertex) (left right : Deduction) : DLDS.Compression.MdeTranscription.Rule :=
  if left.END == right.END then
    if u.COLLAPSED then .edgeExtendedHypothesis else .edgeHypotheses
  else
    if u.COLLAPSED then .vertexExtendedHypothesis else .vertexHypotheses

def replacement (u v : Vertex) : Vertex :=
  node u.NUMBER u.LEVEL u.FORMULA true true (u.PAST ++ v.NUMBER :: v.PAST)

def replaceEndpoint (u v fresh x : Vertex) : Vertex :=
  if x == u || x == v then fresh else x

def rewriteDeduction (u v fresh : Vertex) (e : Deduction) : Deduction :=
  edge (replaceEndpoint u v fresh e.START) (replaceEndpoint u v fresh e.END)
    e.COLOUR e.DEPENDENCY

def rewriteAncestor (u v fresh : Vertex) (left right : Deduction)
    (a : Ancestral) : Ancestral :=
  if a.END == v then path a.START right.END a.COLOURS.tail
  else if !u.COLLAPSED && a.END == u then path a.START left.END a.COLOURS.tail
  else path (replaceEndpoint u v fresh a.START)
    (replaceEndpoint u v fresh a.END) a.COLOURS

def rewrite (d : Graph) (u v : Vertex) (left right : Deduction) : Graph :=
  let fresh := replacement u v
  dlds ((d.NODES.filter fun x => x != v).map fun x => if x == u then fresh else x)
    ((d.EDGES.map (rewriteDeduction u v fresh)).eraseDups)
    ((d.PATHS.map (rewriteAncestor u v fresh left right)).eraseDups)

def applyPair (d : Graph) (u v : Vertex) : Option (DLDS.Compression.MdeTranscription.Rule × Graph) := do
  if !(u != v && u.FORMULA == v.FORMULA && u.LEVEL == v.LEVEL && 0 < u.LEVEL &&
      u.HYPOTHESIS && v.HYPOTHESIS && !v.COLLAPSED &&
      (incoming d u).isEmpty && (incoming d v).isEmpty) then none else do
    let [left] := outgoing d u | none
    let [right] := outgoing d v | none
    if !(ordinaryHypothesisEdge d u left && ordinaryHypothesisEdge d v right) then none else do
      if d.PATHS.any (fun a => a.START == u || a.START == v) then none else do
        if !zeroArrivals d v then none else do
          if !(if u.COLLAPSED then (arriving d u).isEmpty else zeroArrivals d u) then none else
            some (ruleFor u left right, rewrite d u v left right)


def uniqueNumbers (d : Graph) : Bool :=
  (d.NODES.map Vertex.NUMBER).eraseDups.length == d.NODES.length


end DLDS.Compression.MixedEliminationContraction

end
