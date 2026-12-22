import Measurements.GraphInputs
 

namespace Measurements.GraphCompression
open Lean DLDS.Compression DLDS.Flow DLDS.Flow.Routes DLDS.Flow.ProductionRows DLDS.Flow.ProductionFlow
open Measurements.GraphInputs
def required (x : Option α) (message : String) : Except String α :=
  match x with | some a => .ok a | none => .error message

/-- Read one small tree from an explicit constructor description using a fixed formula dictionary. -/
def readTerm (fs : Array Formula) : Nat → Json → Except String Tree
  | 0, _ => throw "tree too deep"
  | n+1,j => do
    let xs ← j.getArr?
    let num (i : Nat) : Except String Nat := do (← required xs[i]? "missing field").getNat?
    let formula (i : Nat) : Except String Formula := do required fs[← num i]? "formula index"
    match ← num 0 with
    | 0 => return .hyp (← formula 1)
    | 1 => return .intro (← formula 1) (← formula 2) (← readTerm fs n (← required xs[3]? "introduction"))
    | 2 => return .elim (← formula 1) (← formula 2) (← readTerm fs n (← required xs[3]? "major"))
               (← readTerm fs n (← required xs[4]? "minor"))
    | _ => throw "tree tag"

def atoms := [Formula.atom "A",Formula.atom "B"]
def products (xs ys : List Formula) := xs.flatMap fun a => ys.map fun b => Formula.implication a b
def formulas := (atoms ++ products atoms atoms ++ products (products atoms atoms) atoms ++ products atoms (products atoms atoms)).toArray

def smallSource (path : System.FilePath) (size : Nat) : IO (List Tree) := do
  let rows ← IO.FS.lines (path / s!"terms-{size}.jsonl")
  rows.toList.mapM fun line => do return ← IO.ofExcept ((Json.parse line).bind (readTerm formulas 40))

def formulaJson : Formula → Json
  | .atom s => .str s
  | .implication a b => .arr #[formulaJson a,formulaJson b]

def graphJson (g : Graph) : Json :=
  Json.mkObj [("vertices", toJson (g.NODES.map fun v => Json.arr #[toJson v.NUMBER,toJson v.LEVEL,
    formulaJson v.FORMULA,toJson v.HYPOTHESIS,toJson v.COLLAPSED,toJson v.PAST])),
    ("deductions",toJson (g.EDGES.map fun e => Json.arr #[toJson e.START.NUMBER,toJson e.END.NUMBER,
      toJson e.COLOUR,toJson (e.DEPENDENCY.map formulaJson)])),
    ("ancestry",toJson (g.PATHS.map fun p => Json.arr #[toJson p.START.NUMBER,toJson p.END.NUMBER,toJson p.COLOURS]))]


def routeJson (r : Route) : Json := .arr #[toJson (r.1.map formulaJson),toJson r.2]


end Measurements.GraphCompression

namespace Measurements.EndpointData
open Lean Measurements.GraphCompression

def vertexData (v : Vertex) : Json :=
  .arr #[toJson v.NUMBER,toJson v.LEVEL,formulaJson v.FORMULA,toJson v.HYPOTHESIS,toJson v.COLLAPSED,toJson v.PAST]

def encodeGraph (g : Graph) : Json :=
  let listed (a b : Vertex) := g.NODES.contains a && g.NODES.contains b
  if decide ((g.NODES.map Vertex.NUMBER).Nodup) && g.EDGES.all (fun e => listed e.START e.END) &&
      g.PATHS.all (fun a => listed a.START a.END) then graphJson g
  else Json.mkObj [("vertices",toJson (g.NODES.map vertexData)),
    ("deductions_with_endpoints",toJson (g.EDGES.map fun e =>
      Json.arr #[vertexData e.START,vertexData e.END,toJson e.COLOUR,toJson (e.DEPENDENCY.map formulaJson)])),
    ("ancestry_with_endpoints",toJson (g.PATHS.map fun a => Json.arr #[vertexData a.START,vertexData a.END,toJson a.COLOURS]))]

end Measurements.EndpointData
