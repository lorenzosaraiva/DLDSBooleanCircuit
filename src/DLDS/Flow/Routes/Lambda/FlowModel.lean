import DLDS.Flow.Routes.RouteFlow.Model

 

open DLDS.Flow.Routes

namespace DLDS.Flow.LambdaFlow

abbrev Guard := Dep → Deduction → Bool


def mixedWith (d : Graph) (guard : Guard) (v : Vertex)
    (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) : List _root_.DLDS.Flow.Routes.Route :=
  match v.FORMULA with
  | .implication alpha beta =>
      (predsOf d v).flatMap fun u =>
        if !elimPremiseAtB d v u && u.FORMULA == beta then
          (prior u).flatMap fun route =>
            (edgesBetween d u v).filterMap fun edge =>
              if guard route.1 edge then
                (consume edge route.2).map fun tail => (depRemove route.1 alpha, tail)
              else none
        else []
  | _ => []

/-- Combines major and minor routes whose edges pass the premise and label guards. Each supplied ancestor contributes its colour word with the merged dependencies. -/
def elimReseedWith (d : Graph) (guard : Guard) (v : Vertex)
    (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (ancestors : List Ancestral) : List _root_.DLDS.Flow.Routes.Route :=
  (elimPairsAt d v).flatMap fun (major, minor) =>
    (prior minor).flatMap fun left => (prior major).flatMap fun right =>
      (edgesBetween d minor v).flatMap fun eMinor =>
        (edgesBetween d major v).flatMap fun eMajor =>
          if reseedPremiseAgreesB left eMinor && reseedPremiseAgreesB right eMajor &&
              guard left.1 eMinor && guard right.1 eMajor then
            ancestors.map fun ancestor => (mergeDependencies left.1 right.1, ancestor.COLOURS)
          else []

def introReseedWith (d : Graph) (guard : Guard) (v : Vertex)
    (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (ancestors : List Ancestral) : List _root_.DLDS.Flow.Routes.Route :=
  match predsOf d v, v.FORMULA with
  | [u], .implication alpha beta =>
      if u.FORMULA == beta then
        (prior u).flatMap fun route => (edgesBetween d u v).flatMap fun edge =>
          if reseedZeroPremiseB route edge && guard route.1 edge then
            ancestors.map fun ancestor => (depRemove route.1 alpha, ancestor.COLOURS)
          else []
      else []
  | _, _ => []

def reseedWith (d : Graph) (guard : Guard) (v : Vertex)
    (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) : List _root_.DLDS.Flow.Routes.Route :=
  let ancestors := eligibleAncestorsAtRoot d v
  if ancestors.isEmpty then [] else
    (elimReseedWith d guard v prior ancestors ++
      introReseedWith d guard v prior ancestors).eraseDups

/-- The two specializations share the source, introduction, elimination and reseeding productions. Only their two guard arguments differ. -/

def stepWith (d : Graph) (ordinary reseed : Guard)
    (prior : Vertex → List _root_.DLDS.Flow.Routes.Route) (v : Vertex) : List _root_.DLDS.Flow.Routes.Route :=
  let preds := predsOf d v
  if v.HYPOTHESIS || preds.isEmpty then
    let ancestors := ancestorsInto d v
    if ancestors.isEmpty then [(_root_.DLDS.Flow.normalizeDep [v.FORMULA], [])]
    else ancestors.map fun a => (_root_.DLDS.Flow.normalizeDep [v.FORMULA], a.COLOURS)
  else
    let elimination := (elimPairsAt d v).flatMap fun (major, minor) =>
      (prior minor).flatMap fun left => (prior major).flatMap fun right =>
        (edgesBetween d minor v).flatMap fun eMinor =>
          (edgesBetween d major v).filterMap fun eMajor =>
            if ordinary left.1 eMinor && ordinary right.1 eMajor then
              match consume eMinor left.2, consume eMajor right.2 with
              | some p, some q => if p = q then some (mergeDependencies left.1 right.1, p) else none
              | _, _ => none
            else none
    let introduction := match preds, v.FORMULA with
      | [u], .implication alpha beta =>
          if u.FORMULA = beta then
            (prior u).flatMap fun route => (edgesBetween d u v).filterMap fun edge =>
              if ordinary route.1 edge then
                (consume edge route.2).map fun tail => (depRemove route.1 alpha, tail)
              else none
          else []
      | _, _ => []
    let core := if (elimPairsAt d v).isEmpty then introduction
      else elimination ++ mixedWith d ordinary v prior
    (core ++ reseedWith d reseed v prior).eraseDups


def evaluateAt (d : Graph) (ordinary reseed : Guard) : Nat → Vertex → List _root_.DLDS.Flow.Routes.Route
  | 0, _ => []
  | fuel + 1, v => stepWith d ordinary reseed (evaluateAt d ordinary reseed fuel) v


inductive Label where
  | Bits (dependency : Dep)
  | Lambda
  deriving Repr, DecidableEq

structure LGraph where
  graph : Graph
  label : Deduction → Label

def labelAgreesB (label : Label) (dependency : Dep) : Bool :=
  match label with
  | .Bits stored => depSetEq dependency stored
  | .Lambda => true

def labelGuard (lg : LGraph) : Guard := fun dep edge => labelAgreesB (lg.label edge) dep

abbrev lambdaFlowAt (lg : LGraph) := evaluateAt lg.graph (labelGuard lg) (labelGuard lg)


end DLDS.Flow.LambdaFlow
