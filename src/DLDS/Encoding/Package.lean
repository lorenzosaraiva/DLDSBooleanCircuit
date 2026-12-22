import DLDS.Encoding.Formula
import DLDS.Flow.Routes.ProductionRows

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow
namespace AuthorizedPackage

/-- A graph paired with its production list and its complete route certificate. -/
structure _root_.DLDS.Package where
  graph : Graph
  productionList : DLDS.Flow.ProductionRows.ProductionEntries
  certificate : _root_.DLDS.Flow.Certificate


end AuthorizedPackage
namespace DLDS.Encoding.BitCost

/-- Encodes the vertex number, level, formula, hypothesis flag, collapsed flag and history as a nested pair and reconstructs the vertex from those fields. -/
def vertex : Codec Vertex := mapCodec
  (pair natural (pair natural (pair formula (pair boolean (pair boolean (list natural))))))
  (fun v => (v.NUMBER,v.LEVEL,v.FORMULA,v.HYPOTHESIS,v.COLLAPSED,v.PAST))
  (fun (n,l,f,h,c,p) => some ⟨n,l,f,h,c,p⟩) (by intro v; cases v; rfl)

/-- Encodes a deduction as its start vertex, end vertex, colour and list of dependency formulas. -/
def deduction : Codec Deduction := mapCodec
  (pair vertex (pair vertex (pair natural (list formula))))
  (fun e => (e.START,e.END,e.COLOUR,e.DEPENDENCY))
  (fun (s,t,c,d) => some ⟨s,t,c,d⟩) (by intro e; cases e; rfl)

/-- Encodes an ancestral record as its two endpoint vertices and its list of colours. -/
def ancestor : Codec Ancestral := mapCodec (pair vertex (pair vertex (list natural)))
  (fun a => (a.START,a.END,a.COLOURS))
  (fun (s,t,w) => some ⟨s,t,w⟩) (by intro a; cases a; rfl)

/-- Encodes a graph as its three lists of vertices, deduction edges and ancestral records. -/
def graph : Codec Graph := mapCodec (pair (list vertex) (pair (list deduction) (list ancestor)))
  (fun d => (d.NODES,d.EDGES,d.PATHS))
  (fun (ns,es,as') => some ⟨ns,es,as'⟩) (by intro d; cases d; rfl)

/-- Encodes a use as its vertex, colour and label. -/
def use : Codec (Use Vertex) := mapCodec (pair vertex (pair natural (list formula)))
  (fun u => (u.port,u.colour,u.label))
  (fun (p,c,l) => some ⟨p,c,l⟩) (by intro u; cases u; rfl)

/-- Encodes a plain seed as the unit branch of a sum, and an addressed seed as a vertex paired with a list of colours. -/
def seed : Codec (Seed Vertex) := mapCodec (sum unit (pair vertex (list natural)))
  (fun s => match s with | .plain => .inl () | .addressed v w => .inr (v,w))
  (fun s => match s with | .inl _ => some .plain | .inr (v,w) => some (.addressed v w))
  (by intro s; cases s <;> rfl)

def rule : Codec DLDS.Flow.ProductionRows.Production := mapCodec
  (sum (list seed) (sum (pair formula (pair use (list seed))) (pair use (pair use (list seed)))))
  (fun p => match p with
    | .hyp ss => .inl ss
    | .intro a u ss => .inr (.inl (a,u,ss))
    | .elim ma mi ss => .inr (.inr (ma,mi,ss)))
  (fun p => match p with
    | .inl ss => some (.hyp ss)
    | .inr (.inl (a,u,ss)) => some (.intro a u ss)
    | .inr (.inr (ma,mi,ss)) => some (.elim ma mi ss))
  (by intro p; cases p <;> rfl)

def entry := pair vertex rule
def productionList := list entry
def route := pair (list formula) (list natural)
def row := pair vertex (list route)
/-- Encodes a certificate as its graph followed by its list of rows. -/
def certificate : Codec _root_.DLDS.Flow.Certificate := mapCodec (pair graph (list row))
  (fun c => (c.graph,c.rows))
  (fun (d,rs) => some ⟨d,rs⟩) (by intro c; cases c; rfl)

/-- Encodes a package as its graph, production list and certificate in that order. -/
def package : Codec DLDS.Package := mapCodec (pair graph (pair productionList certificate))
  (fun p => (p.graph,p.productionList,p.certificate))
  (fun (d,xs,c) => some ⟨d,xs,c⟩) (by intro p; cases p; rfl)

theorem package_roundtrip (p : DLDS.Package) : package.decode (package.encode p) = some p :=
  package.roundtrip p


end DLDS.Encoding.BitCost
