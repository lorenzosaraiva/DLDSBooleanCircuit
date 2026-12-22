import DLDS.Search.SelectorOracle
import Measurements.RegisteredInputs.Inputs
import DLDS.Flow.Certificate.Package.CompactPackage
import DLDS.Search.RouteTests

 

namespace Measurements.RegisteredInputs

def formulas (graph : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries) : List Formula :=
  graph.NODES.map Vertex.FORMULA ++ productionList.map (fun e => e.1.FORMULA)

def formulaBasis (graph : Graph) (productionList : DLDS.Flow.ProductionRows.ProductionEntries) : Fin (formulas graph productionList).length → Formula :=
  (formulas graph productionList).get

end Measurements.RegisteredInputs

namespace Measurements
open DLDS.Search.Circuit DLDS.Search.Circuit.Permitted

def layout (p : DLDS.Package) : Layout (RegisteredInputs.formulas p.graph p.productionList).length where
  shapes := [⟨p.graph,p.graph.NODES⟩]
  rows := p.graph.NODES.length
  slots := (p.certificate.rows.map (fun row => row.2.length)).foldl max 0
  wordBits := widthFor ([] :: graphWords p.graph).length
  indexBits := Nat.clog 2 (DLDS.Flow.Positions.positions p.graph).length
  shapeBits := 1
  basis := RegisteredInputs.formulaBasis p.graph p.productionList
  rowCapacity := by intro s mem; simp only [List.mem_singleton] at mem; subst s; exact Nat.le_refl _

def loadBits (file : System.FilePath) : IO DLDS.Package := do
  let bytes ← IO.FS.readBinFile file
  unless bytes.data.all (· ≤ 1) do throw (IO.userError s!"non-binary data in {file}")
  let some q := DLDS.Encoding.decode (bytes.data.toList.map (· == 1))
    | throw (IO.userError s!"package decode failed in {file}")
  return q

def compact (p : DLDS.Package) : DLDS.Package :=
  let x := DLDS.Compression.Output.exportState ⟨p.graph,p.productionList⟩
  DLDS.Size.CompactProof.compactPackage ⟨x.graph,x.productionList,⟨.dlds [] [] [],[]⟩⟩

def longestRow (c : DLDS.Flow.Certificate) : Nat :=
  (c.rows.map fun row => row.2.length).foldl max 0

/-- The right-hand side of the route-test length theorem. -/
def routeTestCount (d : Graph) (productionList : _root_.DLDS.Flow.ProductionList) (c : DLDS.Flow.Certificate) : Nat :=
  3 + (d.NODES.map fun v => (DLDS.Flow.Certificate.row c v).length).sum +
    (d.NODES.map fun v => (DLDS.Search.RouteTests.origins productionList c v).length).sum +
    (d.NODES.filter fun v => (Graph.neighborhood.outgoing v d).isEmpty).length


def callsAt (numerator positions : Nat) : Nat :=
  Nat.sqrt (numerator ^ 2 * positions) / 400000000

def emit (group row : String) (values : List (String × Nat)) : IO Unit := do
  for (column, value) in values do IO.println s!"{group}\t{row}\t{column}\t{value}"

def instanceKeys : List (String × String × String) := [
  ("E3","E3","E3"), ("K2_K1","K2_K1","K2+K1"), ("P3","P3","P3"), ("E4","E4","E4"),
  ("K2_2K1","K2_2K1","K2+2K1"), ("TwoK2","2K2","2K2"), ("P3_K1","P3_K1","P3+K1"),
  ("P4","P4","P4"), ("Star","K1_3","K1,3"), ("K3_K1","K3_K1","K3+K1"), ("Paw","paw","paw")]

def instanceInput (data : System.FilePath) (key : String) : IO (DLDS.NaturalDeduction.Tree × DLDS.Package) := do
  let some (_,stem,name) := instanceKeys.find? (fun r => r.1 == key) | throw (IO.userError key)
  let some (_,_,t) := RegisteredInputs.registered.find? (fun r => r.1 == name) | throw (IO.userError name)
  return (t, ← loadBits (data / "states" / s!"registered-{stem}.bits"))

def instanceRows (data : System.FilePath) (key mode : String) : IO Unit := do
  let (t,p) ← instanceInput data key
  let q := compact p
  if mode == "ordering" then
    emit "instances" key [("nodes",t.nodeCount),("bits",(DLDS.Encoding.encode q).length)]
    return
  if mode == "oracle" then
    let circuit := DLDS.Flow.Circuit.program (layout q) q.graph q.productionList
    emit "instances" key [("gates",circuit.oracle.length),("wires",circuit.wires)]
    return
  let pos := (DLDS.Flow.Positions.positions q.graph).length
  let calls := callsAt 314159265 pos
  unless calls == callsAt 314159266 pos do throw (IO.userError s!"{key}: ambiguous floor")
  emit "instances" key [("nodes",t.nodeCount),("vertices",q.graph.NODES.length),
    ("edges",q.graph.EDGES.length),("ancestors",q.graph.PATHS.length),("table",q.productionList.length),
    ("routes",DLDS.Size.routeCount q.certificate),("longest",longestRow q.certificate),
    ("bits",(DLDS.Encoding.encode q).length),("positions",pos),("index_bits",DLDS.Search.BinarySelector.selectorWidth q.graph),
    ("calls",calls),("steps",(DLDS.Flow.Costed.checkerRun false q).2),
    ("route_tests",routeTestCount q.graph q.productionList q.certificate)]
end Measurements
