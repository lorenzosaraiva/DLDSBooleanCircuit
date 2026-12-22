import Measurements.Objects
import DLDS.ProofSearch.GridSearch.BinaryCircuit

namespace Measurements.OracleLayers
open Lean DLDS.Search.Circuit

/-- Place each gate immediately after the latest gate using any of its wires. -/
def layerCounts (gates : Circuit) (wireCount : Nat) : Json := Id.run do
  let mut levels := Array.replicate wireCount 0
  let mut depth := 0
  let mut counts := #[0,0,0,0]
  for gate in gates do
    let support := gate.support
    let mut last := 0
    for wire in support do last := max last levels[wire]!
    let next := last+1
    for wire in support do levels := levels.set! wire next
    depth := max depth next
    let kind := min 3 gate.controls.length
    counts := counts.modify kind (·+1)
  return Json.mkObj [("gates",toJson gates.length),("wires",toJson wireCount),("depth",toJson depth),
    ("X",toJson counts[0]!),("CNOT",toJson counts[1]!),("Toffoli",toJson counts[2]!),("moreControls",toJson counts[3]!)]

def run (name : String) : IO Unit := do
  if name=="grid" then
    let a := Formula.atom "A"
    let goal := Formula.implication a a
    let p := DLDS.ProofSearch.GridSearch.binaryPrefixProgram [a,goal] goal 1 2
    IO.println (layerCounts p.oracle p.wires).compress
  else
    let (_,stored) ← instanceInput "inputs" name
    let q := compact stored
    let l := layout q
    let positions := (DLDS.Flow.Positions.positions q.graph).length
    IO.println (Json.mkObj [("positions",toJson positions),("indexBits",toJson l.indexBits)]).compress
    (← IO.getStdout).flush
    let p := DLDS.Flow.Circuit.program l q.graph q.productionList
    IO.println (layerCounts p.oracle p.wires).compress
end Measurements.OracleLayers
