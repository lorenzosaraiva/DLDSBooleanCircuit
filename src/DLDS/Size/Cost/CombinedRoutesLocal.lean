import DLDS.Flow.Receiver.CombinedRoutesVerification
import DLDS.Size.Cost.CheckerAuthorization
import DLDS.Size.Cost.CombinedRoutesProduction

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Encoding.BitCost DLDS.Size.VerifyCost DLDS.Flow.Certificate
namespace DLDS.Flow.Costed
open DLDS.Size.CheckerCost

def entryRun (priority : Bool) (p : DLDS.Package) (v : Vertex)
    (e : Vertex × DLDS.Flow.ProductionRows.Production) : List _root_.DLDS.Flow.Routes.Route × Nat :=
  let same := vertexRun e.1 v
  if same.1 then
    let a := authorizationRun p.certificate.graph v e.2
    if a.1 then
      let r := productionRun priority (lookupRun p.certificate.rows) v e.2
      (r.1,16+same.2+a.2+r.2)
    else ([],16+same.2+a.2)
  else ([],8+same.2)

def rawRun (priority : Bool) (p : DLDS.Package) (v : Vertex) := flatMapRun (entryRun priority p v) p.productionList

theorem entry_result (p : DLDS.Package) (v : Vertex)
    (e : Vertex × DLDS.Flow.ProductionRows.Production) :
    (entryRun false p v e).1 = if e.1==v then
      DLDS.Flow.ProductionRows.contribution p.certificate.graph (_root_.DLDS.Flow.Certificate.row p.certificate) v e.2 else [] := by
  simp only [entryRun,vertex_result,authorization_result,production_result,Bool.false_eq_true,if_false,
    DLDS.Compression.Output.production_identity,lookup_result]
  unfold DLDS.Flow.ProductionRows.contribution _root_.DLDS.Flow.Certificate.row
  by_cases h : e.1=v <;> simp [h]
  split <;> rfl


def stepRun (priority : Bool) (p : DLDS.Package) (v : Vertex) : List _root_.DLDS.Flow.Routes.Route × Nat :=
  let r := rawRun priority p v
  let d := dedupRun routeRun r.1
  (d.1,8+r.2+d.2)

theorem step_result (p : DLDS.Package) (v : Vertex) :
    (stepRun false p v).1 = _root_.DLDS.Flow.Certificate.expectedRow (DLDS.Flow.ProductionRows.kernel p.productionList) p.certificate v := by
  simp only [stepRun,dedup_result routeRun route_beq,rawRun,flatMap_result,entry_result]
  rfl

def equationRun (priority : Bool) (p : DLDS.Package) (v : Vertex) : Bool × Nat :=
  let supplied := lookupRun p.certificate.rows v
  let expected := stepRun priority p v
  let eq := routesRun supplied.1 expected.1
  (eq.1,8+supplied.2+expected.2+eq.2)

theorem equation_result (p : DLDS.Package) (v : Vertex) :
    (equationRun false p v).1 = decide (_root_.DLDS.Flow.Certificate.row p.certificate v =
      _root_.DLDS.Flow.Certificate.expectedRow (DLDS.Flow.ProductionRows.kernel p.productionList) p.certificate v) := by
  simp [equationRun,routes_result,lookup_result,step_result,_root_.DLDS.Flow.Certificate.row]

def linesRun (priority : Bool) (p : DLDS.Package) := allRun (equationRun priority p) p.graph.NODES

def linesB (p : DLDS.Package) := p.graph.NODES.all fun v =>
  decide (_root_.DLDS.Flow.Certificate.row p.certificate v = _root_.DLDS.Flow.Certificate.expectedRow (DLDS.Flow.ProductionRows.kernel p.productionList) p.certificate v)

theorem lines_result (p : DLDS.Package) : (linesRun false p).1 = linesB p := by
  simp [linesRun,linesB,all_result,equation_result]

theorem checker_factorization (p : DLDS.Package) :
    DLDS.Flow.check p = (_root_.DLDS.Flow.Certificate.formedB p.graph p.certificate && _root_.DLDS.Flow.wellFormedB p.graph &&
      linesB p && _root_.DLDS.Flow.Certificate.rootsClosedB p.graph p.certificate) := rfl

end DLDS.Flow.Costed
